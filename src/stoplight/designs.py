"""Two ways to run the test, each giving an estimate and a daily interval per replicate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .infer import anytime, anytime_t, fixed
from .market import HOURS, City, Log, run


@dataclass(frozen=True)
class Path:
    """Daily estimates and intervals, one row per replicate."""

    estimate: np.ndarray
    low: np.ndarray
    high: np.ndarray


class Blocks:
    """Time cut into blocks, two neighbours to a pair, order drawn by chance within each pair."""

    def __init__(self, days: int, hours: float, runs: int, rng):
        self.hours, self.pairs = hours, int(days * HOURS / (2 * hours))
        first = rng.random((runs, self.pairs)) < 0.5
        self.on = np.stack([first, ~first], -1).reshape(runs, -1)

    def share(self, hour: float) -> np.ndarray:
        return self.on[:, min(int(hour / self.hours), self.on.shape[1] - 1)]


def block_means(log: Log, x: np.ndarray, blocks: Blocks, skip: float) -> np.ndarray:
    """Average of x over the riders of each block, leaving out the block's first hours, when the
    streets still look the way the last block left them."""
    use = log.hour % blocks.hours >= skip
    edges = np.searchsorted(log.hour, np.arange(2 * blocks.pairs) * blocks.hours)
    return np.add.reduceat(x * use, edges, axis=1) / np.add.reduceat(use, edges)


def paired(log: Log, x: np.ndarray, blocks: Blocks, skip: float, usual) -> np.ndarray:
    """on minus off for each pair of blocks.

    Blocks count by their traffic. Counting quiet nights as much as evenings would answer a
    different question, because a shortage of drivers is worst when it is busy.

    usual is the average for each block of the day, measured before the test. Taking it away
    removes the difference between, say, noon and evening from the noise."""
    means = block_means(log, x, blocks, skip)
    moved = means - np.resize(usual, means.shape[1])
    riders = np.diff(np.searchsorted(log.hour, np.arange(2 * blocks.pairs + 1) * blocks.hours))
    signed = np.where(blocks.on, moved, -moved) * riders / riders.mean()
    return signed.reshape(len(x), -1, 2).sum(-1)


def follow(diffs: np.ndarray, days: int) -> Path:
    """The interval as it stood at the end of each day."""
    low, high = anytime_t(diffs, plan=diffs.shape[1])
    mean = np.cumsum(diffs, 1) / np.arange(1, diffs.shape[1] + 1)
    ends = [int((d + 1) * diffs.shape[1] / days) - 1 for d in range(days)]
    return Path(mean[:, ends], low[:, ends], high[:, ends])


def by_rider(log: Log, days: int, peek_proof: bool = True) -> Path:
    """Compare riders who got the change with riders who did not. The usual A/B test."""
    ends = [np.searchsorted(log.hour, (d + 1) * HOURS) - 1 for d in range(days)]
    n = np.arange(1, len(log.hour) + 1)[ends]
    t = np.cumsum(log.treated, 1)[:, ends]
    yt = np.cumsum(log.treated & log.booked, 1)[:, ends]
    yc = np.cumsum(~log.treated & log.booked, 1)[:, ends]
    pt, pc = yt / t, yc / (n - t)
    var = n * (pt * (1 - pt) / t + pc * (1 - pc) / (n - t))
    if peek_proof:
        low, high = anytime(pt - pc, var, n, plan=len(log.hour))
    else:
        low, high = fixed(pt - pc, np.sqrt(var / n))
    return Path(pt - pc, low, high)


def before(city: City, hours: float, skip: float, rng, days: int = 14) -> list[np.ndarray]:
    """What two weeks without the change look like, for each block of the day."""
    log = run(city, days, lambda h: 0.0, 1, rng)
    blocks = Blocks(days, hours, 1, rng)
    return [
        block_means(log, x, blocks, skip).reshape(days, -1).mean(0) for x in (log.booked, log.free)
    ]


def trial(city: City, design: str, days: int, runs: int, seed: int, hours: float = 6.0,
          skip: float = 1.5) -> dict[str, Path]:  # fmt: skip
    """Run one design and analyse it every day.

    riders: "effect" and "textbook" (the same estimate, with the interval most tools show).
    switchback: "effect", and "supply", the change in free drivers. A change in supply means
    riders affect each other, which a test that splits riders has no way to notice."""
    rng = np.random.default_rng(seed)
    if design == "riders":
        log = run(city, days, lambda h: 0.5, runs, rng)
        return {"effect": by_rider(log, days), "textbook": by_rider(log, days, peek_proof=False)}
    usual_booked, usual_free = before(city, hours, skip, rng)
    blocks = Blocks(days, hours, runs, rng)
    log = run(city, days, blocks.share, runs, rng)
    return {
        "effect": follow(paired(log, log.booked, blocks, skip, usual_booked), days),
        "supply": follow(paired(log, log.free, blocks, skip, usual_free), days),
    }
