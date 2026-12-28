"""Run every experiment on simulated cities and on one real trial, and save the results."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np

from .designs import trial
from .infer import anytime, cuped, fixed
from .market import City, truth, without_effect

DAYS = 28
DRIVERS = (150, 80, 50, 30, 20)
LIFTS = (0.1, 0.25, 0.5)
PART = 100  # replicates simulated at a time


def _r(x, digits: int = 4):
    """Rounded, with None where an interval has no limit yet."""
    return [round(v, digits) if np.isfinite(v) else None for v in map(float, x)]


def _wins(path) -> np.ndarray:
    """First day each replicate would be called a win or a loss, or 0 if it never is."""
    called = (path.low > 0) | (path.high < 0)
    return np.where(called.any(1), called.argmax(1) + 1, 0)


def _quiet(seed: int) -> dict:
    return {k: _wins(p).tolist() for k, p in
            trial(without_effect(City()), "riders", DAYS, PART, seed).items()}  # fmt: skip


def _city(job) -> dict:
    drivers, runs = job
    city = City(drivers=drivers)
    real, base = truth(city)
    out = {"drivers": drivers, "pressure": city.pressure, "truth": round(real, 4),
           "base": round(base, 4), "designs": {}}  # fmt: skip
    for design, key in (("riders", "textbook"), ("riders", "effect"), ("switchback", "effect")):
        got = trial(city, design, DAYS, runs, 1)
        p = got[key]
        name = "usual test" if key == "textbook" else design
        out["designs"][name] = {
            "estimate": round(float(p.estimate[:, -1].mean()), 4),
            "covers": round(float(((p.low <= real) & (real <= p.high)).all(1).mean()), 3),
            "example": [_r(x[0]) for x in (p.estimate, p.low, p.high)],
        }
        if "supply" in got:
            out["supply"] = {"change": round(float(got["supply"].estimate[:, -1].mean()), 4),
                             "seen": float((got["supply"].high[:, -1] < 0).mean())}  # fmt: skip
    return out


def _block(job) -> dict:
    hours, skip, runs = job
    city = City(drivers=20)
    p = trial(city, "switchback", DAYS, runs, 2, hours, skip)["effect"]
    return {"hours": hours, "skip": skip, "estimate": round(float(p.estimate[:, -1].mean()), 4),
            "width": round(float((p.high - p.low)[:, -1].mean()), 4)}  # fmt: skip


def _speed(job) -> dict:
    lift, design, runs = job
    p = trial(replace(City(), lift=lift), design, DAYS, runs, 3)["effect"]
    first = np.where((p.low > 0).any(1), (p.low > 0).argmax(1) + 1, DAYS + 1)
    middle = float(np.median(first))
    return {"lift": lift, "design": design, "found": float((first <= DAYS).mean()),
            "days": middle if middle <= DAYS else None}  # fmt: skip


def email(path: Path, runs: int = 2000, looks: int = 14) -> dict:
    """The 2008 MineThatData trial: 64,000 customers, a third sent no email."""
    rows = duckdb.execute(
        "SELECT segment, visit, spend, history FROM read_csv_auto(?)", [str(path)]
    ).fetchnumpy()
    none = rows["segment"] == "No E-Mail"
    men = rows["segment"] == "Mens E-Mail"
    out = {"customers": len(none), "arms": {"none": int(none.sum()), "men": int(men.sum())}}
    rng = np.random.default_rng(0)
    # Nobody in this arm got anything, so any "effect" between two halves of it is false.
    for name in ("visit", "spend"):
        y = rows[name][none].astype(float)
        ends = np.linspace(len(y) / looks, len(y), looks).astype(int)
        false = {"textbook": 0, "one look": 0, "anytime": 0}
        for _ in range(runs):
            x = rng.permutation(y)
            t = rng.random(len(x)) < 0.5
            n = np.cumsum(t)[ends - 1], np.cumsum(~t)[ends - 1]
            m = [np.cumsum(x * a)[ends - 1] / k for a, k in zip((t, ~t), n, strict=True)]
            v = [np.cumsum(x * x * a)[ends - 1] / k - q**2
                 for a, k, q in zip((t, ~t), n, m, strict=True)]  # fmt: skip
            var = ends * (v[0] / n[0] + v[1] / n[1])
            low, high = fixed(m[0] - m[1], np.sqrt(var / ends))
            called = (low > 0) | (high < 0)
            false["textbook"] += called.any()
            false["one look"] += called[-1]
            low, high = anytime(m[0] - m[1], var, ends, len(y))
            false["anytime"] += ((low > 0) | (high < 0)).any()
        out[name] = {k: round(int(c) / runs, 4) for k, c in false.items()}
    y, past = rows["spend"].astype(float), rows["history"].astype(float)
    out["noise_removed"] = round(float(1 - cuped(y, past).var() / y.var()), 5)
    a, b = rows["visit"][men].astype(float), rows["visit"][none].astype(float)
    n = len(a) + len(b)
    gap, var = a.mean() - b.mean(), n * (a.var() / len(a) + b.var() / len(b))
    low, high = anytime(gap, var, n, n)
    out["effect"] = {"none": round(float(b.mean()), 4), "men": round(float(a.mean()), 4),
                     "gap": _r([gap, low, high])}  # fmt: skip
    return out


def run(data: Path, out: Path, runs: int = 400, workers: int = 7) -> dict:
    began = time.time()
    with ProcessPoolExecutor(workers) as pool:
        quiet = pool.map(_quiet, range(100, 100 + runs // 25))
        cities = pool.map(_city, [(d, runs) for d in DRIVERS])
        blocks = pool.map(_block, [(h, s, runs) for h in (1, 2, 3, 6, 12) for s in (0, 0.5, 1.5)
                                   if s < h])  # fmt: skip
        speed = pool.map(_speed, [(x, d, runs) for x in LIFTS for d in ("riders", "switchback")])
        real = pool.submit(email, data) if data.exists() else None
        parts = list(quiet)
        first = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        result = {
            "days": DAYS,
            "runs": runs,
            "quiet": {
                "runs": len(first["textbook"]),
                "by_day": {k: [round(float(((v > 0) & (v <= d)).mean()), 4)
                               for d in range(1, DAYS + 1)] for k, v in first.items()},
                "first_hundred": {k: v[:100].tolist() for k, v in first.items()},
            },
            "cities": list(cities),
            "blocks": list(blocks),
            "speed": list(speed),
            "email": real.result() if real else None,
        }  # fmt: skip
    result["seconds"] = round(time.time() - began)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return result
