from dataclasses import replace

import numpy as np
import pytest

from stoplight.designs import Blocks, block_means, trial
from stoplight.market import HOURS, City, Log, arrivals, run, truth, without_effect

TIGHT = City(drivers=20)


def test_riders_come_as_often_as_asked_and_more_in_the_evening():
    h = arrivals(City(), 10)
    assert len(h) == pytest.approx(24000, rel=0.01) and (np.diff(h) > 0).all()
    clock = h % HOURS
    assert (np.abs(clock - 19) < 1).sum() > 2 * (np.abs(clock - 7) < 1).sum()


def test_booking_rate_matches_the_formula_when_drivers_never_run_out():
    city = City(drivers=100_000, lift=0.5)
    gain, base = truth(city, 5, 20)
    assert base == pytest.approx(0.5, abs=0.005) and gain == pytest.approx(0.1, abs=0.007)


def test_no_more_rides_than_drivers_can_give():
    log = run(TIGHT, 10, lambda h: 1.0, 30, np.random.default_rng(0))
    a_day = log.booked.sum(1) / 10
    assert (a_day < 20 * HOURS / 0.5).all() and log.free.min() == 0


def test_when_drivers_run_short_the_usual_test_overstates():
    real, _ = truth(TIGHT, 20, 60)
    got = trial(TIGHT, "riders", 14, 60, 1)["effect"].estimate[:, -1].mean()
    assert got > 1.8 * real


@pytest.mark.parametrize("drivers", [150, 20])
def test_switchback_finds_the_truth_and_the_shortage(drivers):
    city = City(drivers=drivers)
    real, _ = truth(city, 20, 100)
    got = trial(city, "switchback", 28, 100, 2)
    e = got["effect"]
    assert e.estimate[:, -1].mean() == pytest.approx(real, abs=0.0025)
    assert ((e.low <= real) & (real <= e.high)).all(1).mean() > 0.93
    assert (got["supply"].high[:, -1] < 0).mean() > 0.9


def test_long_blocks_give_the_same_answer():
    """Day and night differ, and only weighting by traffic makes 12 hour blocks agree."""
    real, _ = truth(TIGHT, 20, 100)
    got = trial(TIGHT, "switchback", 28, 150, 4, hours=12)["effect"].estimate[:, -1].mean()
    assert got == pytest.approx(real, abs=0.0015)


def test_with_no_effect_nothing_rings():
    got = trial(without_effect(TIGHT), "switchback", 28, 300, 3)
    for path in got.values():
        assert ((path.low > 0) | (path.high < 0)).any(1).mean() < 0.09


def test_block_means_leave_out_the_start_of_each_block():
    hour = np.arange(0, 24, 0.5) + 0.25
    blocks = Blocks(1, 6, 1, np.random.default_rng(0))
    x = np.where(hour % 6 < 1.5, 100.0, hour // 6)[None]
    log = Log(hour, x, x, x)
    assert block_means(log, x, blocks, 1.5).tolist() == [[0, 1, 2, 3]]


def test_each_pair_holds_one_block_of_each_kind():
    b = Blocks(28, 6, 50, np.random.default_rng(0))
    assert (b.on.reshape(50, -1, 2).sum(-1) == 1).all()
    assert replace(TIGHT, lift=0) == without_effect(TIGHT)
