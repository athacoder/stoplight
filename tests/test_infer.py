import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from stoplight.infer import _tune, anytime, anytime_t, cuped, fixed, split_evidence

LOOKS = 28
SLACK = 3 * (0.05 * 0.95 / 2000) ** 0.5


def ever_wrong(low, high, truth=0.0):
    return float(((low > truth) | (high < truth)).any(1).mean())


def prefixes(x, ends):
    n = np.array(ends)
    m = np.cumsum(x, 1)[:, n - 1] / n
    v = np.cumsum(x * x, 1)[:, n - 1] / n - m**2
    return m, v, n


@pytest.mark.parametrize("p", [0.5, 0.05])
def test_daily_looks_break_the_textbook_interval_and_not_the_anytime_one(p):
    x = (np.random.default_rng(0).random((2000, 28 * 200)) < p) - p
    m, v, n = prefixes(x, range(200, 28 * 200 + 1, 200))
    assert ever_wrong(*fixed(m, np.sqrt(v / n))) > 0.2
    assert ever_wrong(*anytime(m, v, n, plan=5600)) <= 0.05 + SLACK


@pytest.mark.parametrize("sigma", [0.01, 40])
def test_few_noisy_numbers_checked_after_every_one(sigma):
    x = 3 + sigma * np.random.default_rng(1).normal(size=(2000, 60))
    low, high = anytime_t(x, plan=56)
    assert ever_wrong(low, high, 3) <= 0.05 + SLACK
    assert np.isfinite(high[:, -1] - low[:, -1]).all()


def test_t_interval_edge_is_where_the_mixture_reaches_its_limit():
    """Check the closed form against numerical integration over effect and noise size."""
    x = np.random.default_rng(2).normal(0.4, 1.3, 12)
    alpha, plan = 0.05, 20
    low, _ = anytime_t(x, plan, alpha)
    z, n, c = x - low[-1], len(x), plan / _tune(alpha)

    def over_noise(effect):
        def f(logs):
            s = np.exp(logs)
            return np.exp(norm.logpdf(z / s, effect).sum() - n * logs + 20)

        return quad(f, -4, 5, limit=200)[0]

    mixed = quad(lambda e: norm.pdf(e, 0, c**-0.5) * over_noise(e), -6, 6, limit=200)[0]
    assert mixed / over_noise(0) == pytest.approx(1 / alpha, rel=1e-3)


def test_more_data_gives_tighter_intervals():
    x = np.random.default_rng(3).normal(size=400)
    low, high = anytime_t(x, 100)
    assert (high - low)[399] < (high - low)[99] < (high - low)[9]


def test_split_check_is_quiet_when_right_and_loud_when_wrong():
    rng = np.random.default_rng(4)
    n = np.arange(1, 5001)
    fair = split_evidence(np.cumsum(rng.random((1000, 5000)) < 0.5, 1), n)
    assert (fair.max(1) >= 20).mean() <= 0.05 + SLACK * 2
    lost = split_evidence(np.cumsum(rng.random((200, 20000)) < 0.47, 1), np.arange(1, 20001))
    assert (lost[:, -1] >= 1000).mean() > 0.95


def test_cuped_removes_what_the_past_explains():
    rng = np.random.default_rng(5)
    past = rng.normal(size=20000)
    y = past + rng.normal(size=20000)
    assert cuped(y, past).var() / y.var() == pytest.approx(0.5, abs=0.02)
    assert cuped(y, past).mean() == pytest.approx(y.mean())
    assert (cuped(y, np.ones(20000)) == y).all()
