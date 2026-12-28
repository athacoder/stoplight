import duckdb
import numpy as np
import pytest

from stoplight.check import decide, read, riders, switchback
from stoplight.designs import Blocks
from stoplight.market import City, run


def rows(n=8000, lift=0.1, share=0.5, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.random(n) < share
    past = rng.normal(size=n)
    y = lift * t + past + rng.normal(size=n)
    return {"hour": np.sort(rng.random(n) * 24 * 14), "treated": t * 1.0, "outcome": y,
            "before": past}  # fmt: skip


def test_green_only_with_a_real_effect():
    assert riders(rows(), 8000).light == "green"
    assert riders(rows(lift=0), 8000).light == "amber"
    assert riders(rows(lift=-0.1), 8000).light == "red"
    assert "too small" in riders(rows(lift=0), 8000, matters=0.1).verdict


def test_a_past_measure_narrows_the_interval():
    log = rows()
    a = riders(log, 8000)
    log.pop("before")
    b = riders(log, 8000)
    assert (a.high - a.low) < 0.78 * (b.high - b.low)


def test_lost_rows_turn_a_winning_test_red():
    log = rows(20000, lift=0.5)
    gone = (log["treated"] > 0) & (np.random.default_rng(1).random(20000) < 0.12)
    r = riders({k: v[~gone] for k, v in log.items()}, 20000)
    assert r.light == "red" and "not the size" in r.verdict


def simulated(tmp_path, drivers=20):
    rng = np.random.default_rng(3)
    blocks = Blocks(28, 6, 1, rng)
    log = run(City(drivers=drivers, lift=0.6), 28, blocks.share, 1, rng)
    path = tmp_path / "log.parquet"
    con = duckdb.connect()
    con.register("x", {"h": log.hour, "treated": log.treated[0].astype(int),
                       "outcome": log.booked[0].astype(int), "supply": log.free[0]})  # fmt: skip
    con.execute(
        "COPY (SELECT TIMESTAMP '2026-03-02' + to_microseconds((h * 3.6e9)::BIGINT) AS time, "
        f"treated, outcome, supply FROM x) TO '{path.as_posix()}' (FORMAT parquet)"
    )
    return path


def test_switchback_log_from_file(tmp_path):
    r = switchback(read(simulated(tmp_path)), 6, 1.5, 56)
    assert r.light == "green" and 0.005 < r.estimate < 0.07 and len(r.days) == 28
    assert any("shared supply" in n and "do affect" in n for n in r.notes)


def test_switchback_refuses_a_log_that_is_not_one(tmp_path):
    log = read(simulated(tmp_path))
    log["treated"][5] = 1 - log["treated"][5]
    assert "within one block" in switchback(log, 6, 1.5, 56).verdict


@pytest.mark.parametrize(
    "text, message",
    [
        ("time,treated\n2026-01-01,1\n", "missing columns: outcome"),
        ("time,treated,outcome\n2026-01-01,2,1\n2026-01-02,0,1\n", "must be 0 or 1"),
        ("time,treated,outcome,unit\n2026-01-01,1,1,a\n2026-01-02,1,0,a\n", "more than one row"),
    ],
)
def test_bad_files_are_refused(tmp_path, text, message):
    p = tmp_path / "x.csv"
    p.write_text(text)
    with pytest.raises(ValueError, match=message):
        read(p)


def test_decide_covers_every_case():
    assert [decide(0, a, b, 0.2)[0] for a, b in [(0.1, 1), (-1, -0.1), (-0.1, 0.1), (-1, 1)]] == [
        "green", "red", "red", "amber",
    ]  # fmt: skip
