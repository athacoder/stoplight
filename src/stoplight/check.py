"""Read a log of a real test and say what may be done now: ship, stop, or keep going."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np

from .infer import anytime, anytime_t, cuped, split_evidence


@dataclass
class Report:
    light: str  # green, amber or red
    verdict: str
    estimate: float | None = None
    low: float | None = None
    high: float | None = None
    days: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def read(path: Path) -> dict[str, np.ndarray]:
    """Columns: time, treated (0 or 1), outcome, and if there are any: unit, before, supply."""
    con = duckdb.connect()
    reader = "read_csv_auto" if path.suffix == ".csv" else "read_parquet"
    con.execute(f"CREATE TEMP TABLE log AS SELECT * FROM {reader}(?)", [str(path)])
    have = {r[0] for r in con.execute("DESCRIBE log").fetchall()}
    missing = {"time", "treated", "outcome"} - have
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    extra = [c for c in ("before", "supply") if c in have]
    if con.execute(
        "SELECT count(*) FROM log WHERE treated IS NULL OR treated::INT NOT IN (0, 1) "
        "OR outcome IS NULL OR time IS NULL"
    ).fetchone()[0]:
        raise ValueError("time, treated and outcome must be filled in, and treated must be 0 or 1")
    if "unit" in have:
        twice = con.execute(
            "SELECT count(*) FROM (SELECT unit FROM log GROUP BY unit HAVING count(*) > 1)"
        ).fetchone()[0]
        if twice:
            raise ValueError(
                f"{twice} units have more than one row. Rows of one unit are not independent: "
                "add them up to one row per unit first"
            )
    cols = ", ".join(f"{c}::DOUBLE AS {c}" for c in ("outcome", *extra))
    got = con.execute(
        f"SELECT epoch(time::TIMESTAMP) / 3600 AS hour, treated::INT AS treated, {cols} "
        "FROM log ORDER BY time"
    ).fetchnumpy()
    return {k: np.asarray(v, float) for k, v in got.items()}


def decide(estimate: float, low: float, high: float, matters: float) -> tuple[str, str]:
    if low > 0:
        return "green", "Ship it. The change helps, and looking early did not cause this result."
    if high < 0:
        return "red", "Stop. The change does harm."
    if matters and -matters < low and high < matters:
        return "red", "Stop. If there is an effect, it is too small to matter."
    return "amber", "Keep going. The answer is still open."


def riders(log: dict, planned: int, share: float = 0.5, matters: float = 0.0,
           alpha: float = 0.05) -> Report:  # fmt: skip
    """Each unit was assigned on its own."""
    y, t = log["outcome"], log["treated"] > 0
    start = np.floor(log["hour"][0] / 24)
    day = (np.floor(log["hour"] / 24) - start).astype(int)
    ends = [int(e) for e in np.flatnonzero(np.diff(day, append=day[-1] + 1)) + 1]
    out = Report("amber", "")
    broken = split_evidence(np.cumsum(t), np.arange(1, len(t) + 1), share) >= 1000
    for n in ends:
        x = cuped(y[:n], log["before"][:n]) if "before" in log else y[:n]
        a, b = x[t[:n]], x[~t[:n]]
        if min(len(a), len(b)) < 30:
            continue
        gap = a.mean() - b.mean()
        var = n * (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        low, high = anytime(gap, var, n, planned, alpha)
        out.days.append({"day": int(day[n - 1]) + 1, "n": n, "estimate": gap,
                         "low": float(low), "high": float(high)})  # fmt: skip
    if "before" in log:
        saved = 1 - cuped(y, log["before"]).var() / y.var()
        out.notes.append(f"Past behaviour explains {saved:.0%} of the noise.")
    out.notes.append(
        "This test cannot see whether units affect each other. If they share stock, drivers or "
        "budget, run a switchback."
    )
    return _finish(out, matters, broken)


def switchback(log: dict, block_hours: float, skip_hours: float, planned_pairs: int,
               matters: float = 0.0, alpha: float = 0.05) -> Report:  # fmt: skip
    """The change was on for everyone or off for everyone, in blocks of time."""
    hour = log["hour"] - log["hour"][0] // 24 * 24
    block = (hour // block_hours).astype(int)
    out = Report("amber", "")
    if any(len(set(log["treated"][block == b])) > 1 for b in np.unique(block)):
        return Report("red", "Stop. The change was both on and off within one block of time.")
    use = hour % block_hours >= skip_hours
    names = [n for n in ("outcome", "supply") if n in log]
    found: dict[str, list[float]] = {n: [] for n in names}
    off: dict[str, list[float]] = {n: [] for n in names}  # mean, riders, mean, riders, ...
    days, sizes = [], []
    for p in range(int(block[-1] + 1) // 2):
        cells = [use & (block == 2 * p + k) for k in (0, 1)]
        if not all(c.any() for c in cells):
            continue
        on = [log["treated"][c][0] for c in cells]
        if on[0] == on[1]:
            return Report("red", "Stop. Both blocks of a pair had the same setting.")
        riders = [int((block == 2 * p + k).sum()) for k in (0, 1)]
        sizes += riders
        days.append(int((2 * p + 2) * block_hours // 24.0001) + 1)
        for n in names:
            means = [log[n][c].mean() for c in cells]
            # Blocks count by traffic. Taking away the level seen so far keeps that from adding
            # noise, and since it comes from earlier blocks only, it cannot bias the result.
            level = np.average(off[n][::2], weights=off[n][1::2]) if off[n] else np.mean(means)
            found[n].append(sum((1 if o else -1) * (m - level) * r
                                for o, m, r in zip(on, means, riders, strict=True)))  # fmt: skip
            k = on.index(0)
            off[n] += [means[k], riders[k]]
    if len(days) < 3:
        return Report("amber", "Keep going. Fewer than three pairs of blocks are finished.")
    x = np.array(found["outcome"]) / np.mean(sizes)
    low, high = anytime_t(x, planned_pairs, alpha)
    for i, (a, b) in enumerate(zip(low, high, strict=True)):
        if i == len(x) - 1 or days[i + 1] > days[i]:
            out.days.append({"day": days[i], "n": i + 1, "estimate": float(x[: i + 1].mean()),
                             "low": float(a), "high": float(b)})  # fmt: skip
    if "supply" in found:
        moved = np.array(found["supply"]) / np.mean(sizes)
        lo, hi = (v[-1] for v in anytime_t(moved, planned_pairs, alpha))
        if lo > 0 or hi < 0:
            out.notes.append(
                "The change moved the shared supply, so units do affect each other. A test that "
                "splits units would give a wrong effect here."
            )
        else:
            out.notes.append("No sign so far that the change moves the shared supply.")
    return _finish(out, matters)


def _finish(out: Report, matters: float, broken: np.ndarray | None = None) -> Report:
    if out.days:
        last = out.days[-1]
        out.estimate, out.low, out.high = last["estimate"], last["low"], last["high"]
        out.light, out.verdict = decide(out.estimate, out.low, out.high, matters)
    else:
        out.verdict = "Keep going. There are too few units to say anything."
    if broken is not None and broken.any():
        out.light = "red"
        out.verdict = (
            "Stop. The groups are not the size they should be, so the result cannot be trusted. "
            f"This was already clear after {int(broken.argmax()) + 1} units."
        )
    return out
