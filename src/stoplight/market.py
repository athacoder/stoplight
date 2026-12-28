"""A ride service in one city, where serving one rider leaves fewer drivers for the next.

Riders open the app, see how many drivers are free, and book or leave. The change under test makes
booking more appealing. Every design below runs in the same city, and the true effect is known:
it is the booking rate with the change on for everyone, minus the rate with it off for everyone."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

HOURS = 24


@dataclass(frozen=True)
class City:
    drivers: int = 50
    riders_per_hour: float = 100.0
    ride_hours: float = 0.5
    appeal: float = 1.0  # odds of booking when every driver is free
    lift: float = 0.25  # the change multiplies the odds by 1 + lift

    @property
    def pressure(self) -> float:
        """Drivers needed if every rider booked, for each driver there is."""
        return self.riders_per_hour * self.ride_hours / self.drivers


@dataclass(frozen=True)
class Log:
    """One row per replicate, one column per rider."""

    hour: np.ndarray  # when each rider came, the same for all replicates
    treated: np.ndarray
    booked: np.ndarray
    free: np.ndarray  # share of drivers free when the rider looked


def arrivals(city: City, days: int) -> np.ndarray:
    """Rider times, busier in the evening."""
    grid = np.linspace(0, days * HOURS, days * HOURS * 12 + 1)
    rate = city.riders_per_hour * (1 + 0.6 * np.sin(2 * np.pi * (grid - 13) / HOURS))
    area = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(grid))])
    return np.interp(np.arange(0.5, area[-1]), area, grid)


def run(city: City, days: int, share, runs: int, rng: np.random.Generator) -> Log:
    """share(hour) gives, for each replicate, the chance that a rider gets the change."""
    hours = arrivals(city, days)
    busy = rng.binomial(city.drivers, 0.3, runs)
    treated = np.empty((len(hours), runs), bool)
    booked = np.empty((len(hours), runs), bool)
    free = np.empty((len(hours), runs), np.float32)
    last = 0.0
    odds = np.array([city.appeal, city.appeal * (1 + city.lift)]) / city.drivers
    for i, h in enumerate(hours):
        busy = busy - rng.binomial(busy, 1 - np.exp((last - h) / city.ride_hours))
        last = h
        t = rng.random(runs) < share(h)
        free[i] = city.drivers - busy
        v = odds[t.astype(int)] * free[i]
        b = rng.random(runs) < v / (1 + v)
        busy = busy + b
        treated[i], booked[i] = t, b
    return Log(hours, treated.T, booked.T, free.T / city.drivers)


def truth(city: City, days: int = 40, runs: int = 200, seed: int = 0) -> tuple[float, float]:
    """The real effect on the booking rate, and the rate without the change."""
    rates = []
    for on in (1.0, 0.0):
        log = run(city, days, lambda h, on=on: on, runs, np.random.default_rng(seed))
        rates.append(log.booked[:, log.hour > HOURS].mean())
    return float(rates[0] - rates[1]), float(rates[1])


def without_effect(city: City) -> City:
    return replace(city, lift=0.0)
