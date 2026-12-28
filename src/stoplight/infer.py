"""Intervals that stay valid when you look at them every day, and the usual one that does not."""

from __future__ import annotations

import numpy as np
from scipy.special import betaln
from scipy.stats import norm


def fixed(mean, se, alpha: float = 0.05):
    """The textbook interval. Right for one look, at a sample size chosen beforehand."""
    half = norm.ppf(1 - alpha / 2) * se
    return mean - half, mean + half


def anytime(mean, var, n, plan: float, alpha: float = 0.05):
    """For averages over many units (Waudby-Smith et al. 2024, normal mixture).

    Holds at every n at once, once n is large enough for the usual normal approximation. It is
    tightest near n = plan."""
    k = _tune(alpha) / plan
    n = np.asarray(n, float)
    half = np.sqrt(var * (n * k + 1) / (n * n * k) * np.log((n * k + 1) / alpha**2))
    return mean - half, mean + half


def _tune(alpha: float) -> float:
    a = -2 * np.log(alpha)
    return a + np.log(a + 1)


def anytime_t(x, plan: int, alpha: float = 0.05):
    """For few, noisy numbers such as differences between neighbouring time blocks.

    A Gaussian mixture on the effect in standard deviations (Lai 1976; Wang and Ramdas 2025).
    Exact for normal data at every n. x is (..., n); returns bounds for each prefix of x."""
    x = np.asarray(x, float)
    n = np.arange(1, x.shape[-1] + 1)
    c = plan / _tune(alpha)
    total = np.cumsum(x, -1)
    mean = total / n
    ss = np.maximum(np.cumsum(x * x, -1) - n * mean**2, 0)
    k = (alpha**2 * c / (n + c)) ** (1 / n)
    room = n * n - (1 - k) * n * (n + c)
    half = np.full(x.shape, np.inf)
    ok = room > 0
    half[..., ok] = np.sqrt((1 - k[ok]) * (n[ok] + c) * ss[..., ok] / room[ok])
    return mean - half, mean + half


def split_evidence(treated, total, share: float = 0.5):
    """Evidence that the split is not what was planned. Above 1/alpha at any time means it is not.

    Beta mixture centred on the planned share (Lindon and Malek 2022)."""
    a, b = 200 * share, 200 * (1 - share)
    treated, total = np.asarray(treated, float), np.asarray(total, float)
    control = total - treated
    return np.exp(
        betaln(a + treated, b + control)
        - betaln(a, b)
        - treated * np.log(share)
        - control * np.log(1 - share)
    )


def cuped(y, before):
    """Remove the part of y that a measure from before the test already explains."""
    y, before = np.asarray(y, float), np.asarray(before, float)
    spread = before.var()
    if spread == 0:
        return y
    return y - np.cov(y, before, ddof=0)[0, 1] / spread * (before - before.mean())
