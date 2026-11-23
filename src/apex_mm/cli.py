"""Backend commands. Additional milestone commands are added only when implemented."""

import json
from datetime import date
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)
portfolio = typer.Typer(no_args_is_help=True)
app.add_typer(portfolio, name="portfolio")


@app.callback()
def main():
    """APEX reproducible backend research."""


@app.command("bench-exchange")
def bench_exchange(
    orders: int = typer.Option(50000, min=1),
    output: Path = Path("artifacts/bench/exchange.json"),
):
    """Measure the integer exchange with labeled synthetic flow."""
    from apex_mm.analytics.exchange_benchmark import benchmark

    typer.echo(json.dumps(benchmark(orders, output), indent=2))


@portfolio.command("import")
def portfolio_import(
    holdings: Path,
    prices: Path,
    fx: Path,
    as_of: str,
    base_currency: str = "CAD",
    mapping: Path | None = None,
    db: Path = Path("artifacts/apex.sqlite"),
    artifacts: Path = Path("artifacts/runs"),
):
    """Import a holdings snapshot and value it using point-in-time CSV inputs."""
    from apex_mm.core.config import load_config
    from apex_mm.core.registry import import_portfolio

    try:
        result = import_portfolio(
            db,
            artifacts,
            holdings,
            prices,
            fx,
            date.fromisoformat(as_of),
            base_currency,
            load_config(mapping),
        )
    except (ValueError, TypeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


@app.command("reproduce")
def reproduce_run(run_id: str, db: Path = Path("artifacts/apex.sqlite")):
    """Verify a supported saved run using its hashed input snapshots."""
    from apex_mm.core.registry import reproduce

    try:
        result = reproduce(db, run_id)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
