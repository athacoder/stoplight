"""Commands: check, study, serve."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def check(
    log: Path,
    planned: Annotated[int, typer.Option(help="Units, or pairs of blocks, you expect in all.")],
    block_hours: Annotated[
        float, typer.Option(help="Length of a block, if the change was switched on and off.")
    ] = 0,
    skip_hours: Annotated[float, typer.Option(help="Hours to leave out after a switch.")] = 0,
    share: Annotated[float, typer.Option(help="Planned share of units with the change.")] = 0.5,
    matters: Annotated[float, typer.Option(help="Smallest effect worth having.")] = 0,
) -> None:
    """Read a test's log and say: ship, stop or keep going. Exits 0, 1 or 2 for those."""
    from .check import read, riders, switchback

    try:
        rows = read(log)
        if block_hours:
            r = switchback(rows, block_hours, skip_hours, planned, matters)
        else:
            r = riders(rows, planned, share, matters)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(3) from e
    typer.echo(f"{r.light.upper()}  {r.verdict}")
    if r.estimate is not None:
        typer.echo(f"effect {r.estimate:+.4g}, somewhere from {r.low:+.4g} to {r.high:+.4g}")
    for n in r.notes:
        typer.echo(n)
    raise typer.Exit({"green": 0, "red": 1, "amber": 2}[r.light])


@app.command()
def study(
    data: Path = Path("data/hillstrom.csv"),
    out: Path = Path("web/public/study.json"),
    runs: Annotated[int, typer.Option(help="Simulated tests behind each number.")] = 400,
    workers: int = 7,
) -> None:
    """Run every experiment: peeking, shortage, block length, speed, and one real trial."""
    from .study import run

    r = run(data, out, runs, workers)
    q = r["quiet"]["by_day"]
    typer.echo(f"no effect, {r['quiet']['runs']} tests, daily looks: false calls "
               f"textbook {q['textbook'][-1]:.1%}, anytime {q['effect'][-1]:.1%}")  # fmt: skip
    for c in r["cities"]:
        d = " ".join(f"| {k} {v['estimate']:.4f} covers {v['covers']:.0%}"
                     for k, v in c["designs"].items())  # fmt: skip
        typer.echo(f"{c['drivers']:>4} drivers  truth {c['truth']:.4f} {d} | {c['supply']}")
    for b in r["blocks"] + r["speed"] + [r["email"]]:
        typer.echo(str(b))
    typer.echo(f"{r['seconds']} s, wrote {out}")


@app.command()
def serve(port: int = 8805, folder: Path = Path("web/dist")) -> None:
    """Open the built website on this computer only."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    if not (folder / "index.html").exists():
        typer.echo(f"error: {folder} is not built. Run: npm --prefix web run build", err=True)
        raise typer.Exit(1)
    typer.echo(f"http://127.0.0.1:{port}")
    handler = partial(SimpleHTTPRequestHandler, directory=folder)
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


if __name__ == "__main__":
    app()
