"""Backend commands. Additional milestone commands are added only when implemented."""

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)
portfolio = typer.Typer(no_args_is_help=True)
app.add_typer(portfolio, name="portfolio")
sec = typer.Typer(no_args_is_help=True, help="SEC EDGAR access checks.")
app.add_typer(sec, name="sec")
ingest = typer.Typer(no_args_is_help=True, help="Load research data into the SQLite store.")
app.add_typer(ingest, name="ingest")
signals = typer.Typer(no_args_is_help=True, help="Insider-transaction research signals.")
app.add_typer(signals, name="signals")
DEFAULT_DB = Path("artifacts/apex.sqlite")
DEFAULT_CACHE = Path("data/edgar-cache")


def _sec_client(cache_dir: Path, max_rps: float):
    from apex_mm.data.providers.edgar import SECClient, SECConfigError

    try:
        return SECClient(cache_dir=cache_dir, max_rps=max_rps)
    except SECConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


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


@sec.command("probe")
def sec_probe():
    """Send exactly one request to a documented SEC endpoint and print the HTTP status."""
    from apex_mm.data.providers.edgar import probe

    typer.echo(json.dumps(probe(_sec_client(DEFAULT_CACHE, 5.0)), indent=2))


@ingest.command("edgar")
def ingest_edgar(
    since: str = typer.Option(..., help="Earliest filing date (YYYY-MM-DD)."),
    live: bool = typer.Option(False, "--live", help="Poll the EDGAR current-filings feed."),
    from_dataset: Annotated[Path | None, typer.Option(help="Quarterly data set folder or zip.")] = None,
    from_dir: Annotated[Path | None, typer.Option(help="Folder of .txt submissions.")] = None,
    db: Path = DEFAULT_DB,
    cache_dir: Path = DEFAULT_CACHE,
    max_rps: float = typer.Option(5.0, max=10.0),
    max_pages: int = typer.Option(4, min=1),
):
    """Ingest Form 4 / 4/A filings idempotently; malformed filings are quarantined."""
    from apex_mm.data.providers.edgar import (
        DatasetSource,
        DirectorySource,
        LiveFeedSource,
        SECAccessError,
    )
    from apex_mm.signals.pipeline import run_ingest

    chosen = [live, from_dataset is not None, from_dir is not None]
    if sum(chosen) != 1:
        raise typer.BadParameter("choose exactly one of --live, --from-dataset, --from-dir")
    if live:
        source = LiveFeedSource(_sec_client(cache_dir, max_rps), max_pages=max_pages)
        description = {"source": "live", "max_pages": max_pages}
    elif from_dataset is not None:
        source = DatasetSource(from_dataset)
        description = {"source": "dataset", "path": from_dataset.as_posix()}
    else:
        source = DirectorySource(from_dir)
        description = {"source": "directory", "path": from_dir.as_posix()}
    try:
        result = run_ingest(db, source, date.fromisoformat(since), description)
    except SECAccessError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


@ingest.command("tickers")
def ingest_tickers(
    live: bool = typer.Option(False, "--live"),
    from_file: Annotated[Path | None, typer.Option(help="Saved company_tickers.json.")] = None,
    db: Path = DEFAULT_DB,
    cache_dir: Path = DEFAULT_CACHE,
):
    """Load the SEC CIK-to-ticker map."""
    from apex_mm.data.insider_store import store_ticker_map
    from apex_mm.data.providers.edgar import TICKERS_URL, parse_ticker_map

    if live == (from_file is not None):
        raise typer.BadParameter("choose exactly one of --live or --from-file")
    if live:
        content = _sec_client(cache_dir, 5.0).get(TICKERS_URL, max_age=86400)
        source = TICKERS_URL
    else:
        content = from_file.read_bytes()
        source = from_file.name
    rows = parse_ticker_map(content)
    typer.echo(json.dumps({"rows": len(rows), "changed": store_ticker_map(db, rows, source)}))


@signals.command("transactions")
def signals_transactions(ticker: str = typer.Option(...), db: Path = DEFAULT_DB):
    """List every stored transaction for a ticker, including non-qualifying rows."""
    from apex_mm.signals.pipeline import transactions

    typer.echo(json.dumps(transactions(db, ticker), indent=2))


@signals.command("clusters")
def signals_clusters(
    as_of: str = typer.Option(..., help="YYYY-MM-DD (end of day, New York) or ISO datetime."),
    window: Annotated[int | None, typer.Option(min=1, help="Window in days.")] = None,
    min_insiders: Annotated[int | None, typer.Option(min=1)] = None,
    min_value: Annotated[float | None, typer.Option(min=0)] = None,
    config: Path = Path("configs/signals.yaml"),
    liquidity: Annotated[Path | None, typer.Option(help="CSV date,ticker,adv_usd.")] = None,
    db: Path = DEFAULT_DB,
):
    """Detect and score insider purchase clusters visible at --as-of; records a run."""
    from apex_mm.signals.pipeline import load_settings, run_clusters

    try:
        settings = load_settings(config)
        overrides = {"window_days": window, "min_insiders": min_insiders, "min_value": min_value}
        settings["clusters"].update({k: v for k, v in overrides.items() if v is not None})
        result = run_clusters(db, settings, as_of, liquidity)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
