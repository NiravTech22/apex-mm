"""Backend commands. Additional milestone commands are added only when implemented."""

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from apex_mm.kalshi.cli import app as kalshi

app = typer.Typer(no_args_is_help=True)
portfolio = typer.Typer(no_args_is_help=True)
app.add_typer(portfolio, name="portfolio")
sec = typer.Typer(no_args_is_help=True, help="SEC EDGAR access checks.")
app.add_typer(sec, name="sec")
ingest = typer.Typer(no_args_is_help=True, help="Load research data into the SQLite store.")
app.add_typer(ingest, name="ingest")
signals = typer.Typer(no_args_is_help=True, help="Insider-transaction research signals.")
app.add_typer(signals, name="signals")
alerts = typer.Typer(no_args_is_help=True, help="Insider alerts (research output only).")
app.add_typer(alerts, name="alerts")
app.add_typer(kalshi, name="kalshi")
stocks = typer.Typer(no_args_is_help=True, help="Daily stock price outlook (no orders).")
app.add_typer(stocks, name="stocks")
mm = typer.Typer(no_args_is_help=True, help="Market-making simulation and replay (no real orders).")
app.add_typer(mm, name="mm")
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


@portfolio.command("snapshot")
def portfolio_snapshot(
    csv_path: Annotated[Path | None, typer.Option("--csv", help="Holdings CSV.")] = None,
    snaptrade: bool = typer.Option(False, "--snaptrade", help="Pull positions (read-only)."),
    as_of: Annotated[str | None, typer.Option(help="YYYY-MM-DD; default today.")] = None,
    base_currency: str = "CAD",
    mapping: Path | None = None,
    db: Path = DEFAULT_DB,
):
    """Record a holdings snapshot from CSV or the read-only SnapTrade positions endpoint."""
    import os

    from apex_mm.core.config import load_config
    from apex_mm.portfolio.snapshot import record_snapshot, snapshot_from_snaptrade

    day = date.fromisoformat(as_of) if as_of else date.today()
    if snaptrade == (csv_path is not None):
        raise typer.BadParameter("choose exactly one of --csv or --snaptrade")
    try:
        if csv_path is not None:
            result = record_snapshot(db, csv_path, day, base_currency,
                                     {"kind": "csv", "file": csv_path.name}, load_config(mapping))
        else:
            from apex_mm.accounts.providers import ProviderError, accounts, personal_client

            client_id = os.environ.get("APEX_SNAPTRADE_CLIENT_ID")
            consumer_key = os.environ.get("APEX_SNAPTRADE_CONSUMER_KEY")
            if not client_id or not consumer_key:
                raise ValueError("set APEX_SNAPTRADE_CLIENT_ID and APEX_SNAPTRADE_CONSUMER_KEY")
            client = personal_client(client_id, consumer_key)
            try:
                result = snapshot_from_snaptrade(db, client, accounts(client), day, base_currency,
                                                 Path(db).parent / "snaptrade")
            except ProviderError as exc:
                raise ValueError(str(exc)) from exc
    except (ValueError, TypeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


def _analysis(kind, snapshot, config, bars, securities, as_of, db):
    from apex_mm.core.config import load_config
    from apex_mm.portfolio.analytics_run import run_analysis

    try:
        result = run_analysis(db, kind, snapshot, load_config(config), bars, securities, as_of)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({k: v for k, v in result.items() if k != "result"}
                          | {"result": result["result"]}, indent=2, default=float))


PORTFOLIO_CONFIG = Path("configs/portfolio.yaml")


@portfolio.command("risk")
def portfolio_risk(snapshot: str = typer.Option(...), config: Path = PORTFOLIO_CONFIG,
                   bars: Path = Path("data/prices/daily"),
                   securities: Path = Path("data/reference/securities.csv"),
                   as_of: str | None = None, db: Path = DEFAULT_DB):
    """Volatility, beta, VaR/CVaR, risk contributions, concentration, sectors, drawdowns."""
    _analysis("portfolio.risk", snapshot, config, bars, securities, as_of, db)


@portfolio.command("optimize")
def portfolio_optimize(snapshot: str = typer.Option(...), config: Path = PORTFOLIO_CONFIG,
                       bars: Path = Path("data/prices/daily"),
                       securities: Path = Path("data/reference/securities.csv"),
                       as_of: str | None = None, db: Path = DEFAULT_DB):
    """Long-only illustrative allocations with turnover and cost; never orders."""
    _analysis("portfolio.optimize", snapshot, config, bars, securities, as_of, db)


@portfolio.command("backtest")
def portfolio_backtest(snapshot: str = typer.Option(...), config: Path = PORTFOLIO_CONFIG,
                       bars: Path = Path("data/prices/daily"),
                       securities: Path = Path("data/reference/securities.csv"),
                       as_of: str | None = None, db: Path = DEFAULT_DB):
    """Walk-forward comparison of the optimizers with equal weight and the benchmark."""
    _analysis("portfolio.backtest", snapshot, config, bars, securities, as_of, db)


@portfolio.command("compare")
def portfolio_compare(
    synthetic_universe: Annotated[int | None, typer.Option(
        help="Seed of a labeled SYNTHETIC universe (real holdings are pending).")] = None,
    world_param: Annotated[list[str] | None, typer.Option(
        help="Universe parameter key=value (repeatable).")] = None,
    config: Path = Path("configs/challenge.yaml"),
    db: Path = DEFAULT_DB,
):
    """W2 walk-forward comparison: HRP, shrinkage/denoised min-variance, risk parity, 1/N."""
    from apex_mm.core.config import load_config
    from apex_mm.portfolio.compare_run import run_compare

    try:
        if synthetic_universe is None:
            raise ValueError("real-data comparison blocked: no holdings snapshot with daily bars "
                             "(SnapTrade/CSV holdings and Alpaca bars are not configured); use "
                             "--synthetic-universe")
        settings = load_config(config)
        section = settings.get("portfolio", {})
        universe = {**section.get("universe", {}), **_world_params(world_param),
                    "seed": synthetic_universe}
        for key in ("assets", "sectors", "days", "df"):
            if key in universe:
                universe[key] = int(universe[key])
        result = run_compare(db, universe, section.get("compare", {}), settings.get("rule"))
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    r = result["result"]
    typer.echo(json.dumps({"run_id": result["run_id"], "artifact": result["artifact"],
                           "synthetic": True, "start": r["start"], "end": r["end"],
                           "strategies": r["strategies"], "paired": r["paired"],
                           "perturbation": r["perturbation"], "true_risk": r["true_risk"]},
                          indent=2, default=float))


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


@signals.command("backtest")
def signals_backtest(
    config: Path = Path("configs/backtest.yaml"),
    holdout: bool = typer.Option(
        False, "--holdout", help="Also evaluate the holdout (allowed once per frozen config)."),
    synthetic_world: Annotated[int | None, typer.Option(
        help="Seed: run on a labeled SYNTHETIC price world instead of real data.")] = None,
    effect: float = typer.Option(0.0, help="Synthetic only: planted log drift after events."),
    trade_lag_days: int = typer.Option(0, min=0, help="Synthetic only: trade-to-filing lag."),
    pre_filing_move: float = typer.Option(0.0, help="Synthetic only: log move before filing."),
    diagnostic_trade_date: bool = typer.Option(
        False, "--diagnostic-trade-date", help="Date events by trade date (look-ahead check)."),
    db: Path = DEFAULT_DB,
    report: Annotated[Path | None, typer.Option(help="Write the markdown report here.")] = None,
):
    """Event-study backtest of insider clusters; records a run and its holdout use."""
    from apex_mm.core.config import load_config
    from apex_mm.core.registry import load_run
    from apex_mm.signals.backtest_report import render
    from apex_mm.signals.backtest_run import run_backtest

    try:
        settings = load_config(config)
        overrides = dict(settings.get("backtest", {}))
        overrides["include_holdout"] = holdout
        if diagnostic_trade_date:
            overrides["date_by"] = "trade_date"
        if synthetic_world is not None:
            world = {k: v for k, v in settings.get("synthetic", {}).items()
                     if k != "holdout_start"}
            world.update(seed=synthetic_world, effect=effect, trade_lag_days=trade_lag_days,
                         pre_filing_move=pre_filing_move)
            if "holdout_start" in settings.get("synthetic", {}):
                overrides["holdout_start"] = settings["synthetic"]["holdout_start"]
            source = {"kind": "synthetic", "world": world}
        else:
            if effect or trade_lag_days or pre_filing_move:
                raise ValueError("--effect/--trade-lag-days/--pre-filing-move need --synthetic-world")
            source = {"kind": "store", **settings["data"]}
        result = run_backtest(db, overrides, source)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if report is not None:
        run = load_run(db, result["run_id"])
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render(result["run_id"], run["created_at"], result["result"],
                                 run["metrics"]), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "result"}
    typer.echo(json.dumps(summary, indent=2))


@signals.command("backtest-report")
def signals_backtest_report(
    run_id: str,
    db: Path = DEFAULT_DB,
    output: Path = Path("docs/SIGNAL_BACKTEST.md"),
):
    """Regenerate the markdown report from a stored backtest run (no hand-entered numbers)."""
    from apex_mm.core.registry import load_run, resolve
    from apex_mm.signals.backtest_report import render

    try:
        run = load_run(db, run_id)
        if run["kind"] != "signals.backtest" or run["status"] != "complete":
            raise ValueError(f"run {run_id} is not a complete signals.backtest run")
        result = json.loads(resolve(db, run["artifacts"][0]).read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(run_id, run["created_at"], result, run["metrics"]), encoding="utf-8")
    typer.echo(json.dumps({"run_id": run_id, "report": output.as_posix()}))


@app.command("recommend")
def recommend_command(
    as_of: str = typer.Option(..., help="YYYY-MM-DD (end of day, New York)."),
    top: int = typer.Option(10, min=1),
    config: Path = Path("configs/recommend.yaml"),
    snapshot: Annotated[str | None, typer.Option(help="Holdings snapshot for portfolio fit.")] = None,
    bars: Path = Path("data/prices/daily"),
    securities: Path = Path("data/reference/securities.csv"),
    shares: Annotated[Path | None, typer.Option()] = Path("data/reference/shares.csv"),
    db: Path = DEFAULT_DB,
    text: bool = typer.Option(True, "--text/--json", help="Readable text (default) or JSON."),
):
    """Research candidates from insider clusters with evidence labels. Not advice; no orders."""
    from apex_mm.core.config import load_config
    from apex_mm.signals.recommend import render_text, run_recommend

    try:
        overrides = load_config(config) if config.exists() else {}
        overrides["top"] = top
        result = run_recommend(db, date.fromisoformat(as_of), overrides, bars, securities,
                               shares, snapshot)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if text:
        typer.echo(render_text(result["result"]) + f"run {result['run_id']}")
    else:
        typer.echo(json.dumps(result, indent=2, default=float))


def _world_params(items: list[str] | None) -> dict:
    params = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"world parameter must be key=value: {item!r}")
        try:
            params[key.strip()] = float(value)
        except ValueError:
            params[key.strip()] = value.strip()
    return params


@signals.command("walkforward")
def signals_walkforward(
    config: Path = Path("configs/backtest.yaml"),
    layers: Path = Path("configs/layers.yaml"),
    synthetic_world: Annotated[int | None, typer.Option(
        help="Seed of a labeled SYNTHETIC insider world instead of the store.")] = None,
    world_param: Annotated[list[str] | None, typer.Option(
        help="Synthetic world parameter key=value (repeatable).")] = None,
    db: Path = DEFAULT_DB,
):
    """Pre-holdout purged walk-forward comparison of layers L0/L1 (diagnostic; no holdout)."""
    from apex_mm.core.config import load_config
    from apex_mm.signals.layer_study import run_study

    try:
        options = {"synthetic_world": synthetic_world, "world_params": _world_params(world_param)}
        result = run_study(db, load_config(config), str(layers), options)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({k: result[k] for k in ("run_id", "artifact")} | {
        k: result["result"][k] for k in ("events_pre_holdout", "folds", "means", "comparisons",
                                         "chosen_l0", "better_of_l0_l1", "synthetic", "note")},
        indent=2, default=float))


def _l2_options(synthetic_world, world_param):
    return {"synthetic_world": synthetic_world, "world_params": _world_params(world_param)}


@signals.command("train")
def signals_train(
    config: Path = Path("configs/backtest.yaml"),
    layers: Path = Path("configs/layers.yaml"),
    horizon: int = typer.Option(63, help="Trading days (21 or 63)."),
    synthetic_world: Annotated[int | None, typer.Option(
        help="Seed of a labeled SYNTHETIC insider world instead of the store.")] = None,
    world_param: Annotated[list[str] | None, typer.Option(
        help="Synthetic world parameter key=value (repeatable).")] = None,
    model_card: Annotated[Path | None, typer.Option(
        help="Write the generated model card here (e.g. docs/SIGNAL_MODEL_CARD.md).")] = None,
    db: Path = DEFAULT_DB,
):
    """Train and register L2 on pre-holdout events (purged walk-forward, calibrated)."""
    from apex_mm.core.config import load_config
    from apex_mm.core.registry import load_run
    from apex_mm.signals.l2_run import render_card, train_run

    try:
        result = train_run(db, load_config(config), str(layers),
                           _l2_options(synthetic_world, world_param), horizon)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if model_card is not None:
        run = load_run(db, result["run_id"])
        model_card.parent.mkdir(parents=True, exist_ok=True)
        model_card.write_text(render_card(result["run_id"], run, result["result"], None, None),
                              encoding="utf-8")
    typer.echo(json.dumps({k: result[k] for k in ("run_id", "model", "report", "plot",
                                                  "metrics")}, indent=2, default=float))


@signals.command("score")
def signals_score(model: str = typer.Option(..., help="signals.l2 run id."),
                  top: int = typer.Option(20, min=1), db: Path = DEFAULT_DB):
    """Calibrated L2 probabilities for the model source's holdout events (no labels)."""
    from apex_mm.signals.l2_run import score_run

    try:
        typer.echo(json.dumps(score_run(db, model, top), indent=2, default=float))
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@signals.command("evaluate")
def signals_evaluate(
    model: str = typer.Option(..., help="signals.l2 run id."),
    model_card: Annotated[Path | None, typer.Option(help="Regenerate the model card.")] = None,
    plot_link: Annotated[str | None, typer.Option(help="Image path to embed in the card.")] = None,
    db: Path = DEFAULT_DB,
):
    """Holdout calibration of a frozen L2 model (once per model); optionally the model card."""
    from apex_mm.core.registry import load_run, resolve
    from apex_mm.signals.l2_run import evaluate_run, render_card

    try:
        holdout = evaluate_run(db, model)
        run = load_run(db, model)
        report = json.loads(resolve(db, run["artifacts"][1]).read_text(encoding="utf-8"))
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if model_card is not None:
        model_card.parent.mkdir(parents=True, exist_ok=True)
        model_card.write_text(render_card(model, run, report, holdout, plot_link),
                              encoding="utf-8")
    typer.echo(json.dumps(holdout, indent=2, default=float))


@app.command("challenge")
def challenge_command(
    domain: str = typer.Option(..., help="signals | portfolio | mm"),
    challenger: Annotated[str | None, typer.Option(help="Registered challenger name.")] = None,
    list_challengers: bool = typer.Option(False, "--list", help="List champion/challengers."),
    config: Path = Path("configs/challenge.yaml"),
    synthetic_world: Annotated[int | None, typer.Option(
        help="Signals only: seed of a labeled SYNTHETIC world (decision stays pending).")] = None,
    effect: float = typer.Option(0.0, help="Synthetic only: planted log drift after events."),
    world: str = typer.Option("clusters", help="Synthetic world: clusters | insider."),
    world_param: Annotated[list[str] | None, typer.Option(
        help="Synthetic world parameter key=value (repeatable).")] = None,
    against: Annotated[str | None, typer.Option(
        help="Compare with this registered baseline instead of the champion.")] = None,
    decisions_file: Path = Path("docs/DECISIONS.md"),
    db: Path = DEFAULT_DB,
):
    """Frozen-holdout paired comparison of a challenger against the domain champion."""
    from apex_mm.challenge.harness import load_domain, run_challenge
    from apex_mm.core.config import load_config

    try:
        settings = load_config(config)
        adapter = load_domain(domain)
        if list_challengers:
            typer.echo(json.dumps({
                "domain": domain, "champion": settings.get(domain, {}).get("champion"),
                "champions": {k: v.description for k, v in adapter.champions.items()},
                "challengers": {k: v.description for k, v in adapter.challengers.items()}},
                indent=2))
            return
        if challenger is None:
            raise ValueError("--challenger is required (or use --list)")
        if synthetic_world is None and effect:
            raise ValueError("--effect needs --synthetic-world")
        params = _world_params(world_param)
        if synthetic_world is None and params:
            raise ValueError("--world-param needs --synthetic-world")
        options = {"synthetic_world": synthetic_world, "effect": effect, "world": world,
                   "world_params": params}
        result = run_challenge(db, settings, domain, challenger, options, decisions_file,
                               against)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    record = result["record"]
    typer.echo(json.dumps({"run_id": result["run_id"], "decision": record["decision"],
                           "evidence": record["evidence"], "stats": record["stats"],
                           "tried": record["tried"], "breakdown": result["breakdown"]},
                          indent=2, default=float))


prices = typer.Typer(no_args_is_help=True, help="Daily bar cache (market data, read-only).")
app.add_typer(prices, name="prices")


@prices.command("fetch")
def prices_fetch(
    symbols: str = typer.Option(..., help="Comma-separated tickers."),
    start: str = typer.Option(...),
    end: str = typer.Option(...),
    bars: Path = Path("data/prices/daily"),
    feed: str = typer.Option("iex", help="Alpaca feed: iex or sip."),
):
    """Fetch raw and adjusted daily bars from Alpaca into the local CSV cache."""
    from apex_mm.data.providers.bars import AlpacaDailyBars, BarsError, CSVBarStore

    fetcher = AlpacaDailyBars(CSVBarStore(bars), feed=feed)
    written, failed = [], {}
    for symbol in filter(None, (s.strip().upper() for s in symbols.split(","))):
        try:
            written.append(fetcher.fetch(symbol, date.fromisoformat(start),
                                         date.fromisoformat(end)).as_posix())
        except BarsError as exc:
            failed[symbol] = str(exc)
            if "APCA_API_KEY_ID" in str(exc):
                raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({"written": written, "failed": failed}, indent=2))


def _alert_setup(config, dry_run, live, from_dir, from_dataset, cache_dir):
    from apex_mm.alerts.channels import ChannelError, build_channels
    from apex_mm.alerts.runner import load_alert_config
    from apex_mm.data.providers.edgar import DatasetSource, DirectorySource, LiveFeedSource

    try:
        settings = load_alert_config(config)
        channels = build_channels(settings, typer.echo)
        if not dry_run:  # fail fast on missing secrets; dry runs never contact channels
            for channel in channels.values():
                channel.check()
    except (ValueError, TypeError, OSError, ChannelError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if sum([live, from_dir is not None, from_dataset is not None]) > 1:
        raise typer.BadParameter("choose at most one of --live, --from-dir, --from-dataset")
    source = None
    if live:
        source = LiveFeedSource(_sec_client(cache_dir, 5.0))
    elif from_dir is not None:
        source = DirectorySource(from_dir)
    elif from_dataset is not None:
        source = DatasetSource(from_dataset)
    return settings, channels, source


ALERT_CONFIG = Path("configs/alerts.yaml")


@alerts.command("run")
def alerts_run(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print only; send nothing."),
    as_of: Annotated[str | None, typer.Option(help="Default: now (UTC).")] = None,
    config: Path = ALERT_CONFIG,
    live: bool = typer.Option(False, "--live", help="Ingest the EDGAR feed first."),
    from_dir: Annotated[Path | None, typer.Option(help="Ingest .txt submissions first.")] = None,
    from_dataset: Annotated[Path | None, typer.Option(help="Ingest a data set first.")] = None,
    holdings: Annotated[Path | None, typer.Option(help="Holdings CSV for selling rule.")] = None,
    db: Path = DEFAULT_DB,
    cache_dir: Path = DEFAULT_CACHE,
):
    """One pass: ingest (optional), detect, fire alerts on state changes."""
    from apex_mm.alerts.runner import alerts_pass
    from apex_mm.data.providers.edgar import SECAccessError
    from apex_mm.signals.clusters import parse_as_of

    settings, channels, source = _alert_setup(config, dry_run, live, from_dir, from_dataset,
                                              cache_dir)
    try:
        result = alerts_pass(db, settings, parse_as_of(as_of) if as_of else None,
                             dry_run=dry_run, channels=channels, source=source,
                             holdings=holdings)
    except (ValueError, OSError, SECAccessError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    summary = {k: result[k] for k in ("run_id", "mode", "as_of", "deliveries")}
    typer.echo(json.dumps({**summary, "fired": len(result["fired"])}), err=True)


@alerts.command("daemon")
def alerts_daemon(
    interval: float = typer.Option(900, min=60, help="Seconds between passes."),
    dry_run: bool = typer.Option(False, "--dry-run"),
    config: Path = ALERT_CONFIG,
    live: bool = typer.Option(False, "--live"),
    from_dir: Annotated[Path | None, typer.Option()] = None,
    holdings: Annotated[Path | None, typer.Option()] = None,
    max_passes: Annotated[int | None, typer.Option(min=1)] = None,
    db: Path = DEFAULT_DB,
    cache_dir: Path = DEFAULT_CACHE,
):
    """Poll loop with a heartbeat log line per pass and exponential backoff on errors."""
    import logging

    from apex_mm.alerts.engine import daemon
    from apex_mm.alerts.runner import alerts_pass

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings, channels, source = _alert_setup(config, dry_run, live, from_dir, None, cache_dir)
    daemon(lambda: alerts_pass(db, settings, None, dry_run=dry_run, channels=channels,
                               source=source, holdings=holdings),
           interval, max_passes=max_passes)


@mm.command("sim-study")
def mm_sim_study(
    first_seed: int = 70000,
    count: int = typer.Option(200, min=2),
    workers: int = typer.Option(8, min=1),
    db: Path = DEFAULT_DB,
):
    """Old versus corrected simulator rules for every baseline, on identical SYNTHETIC tapes."""
    from apex_mm.training.sim_study import run

    typer.echo(json.dumps(run(db, first_seed, count, workers), indent=1))


PRIVATE_DB = Path("private/decisions.sqlite")
DECISION_CONFIG = Path("configs/decision.yaml")


@app.command("decide")
def decide_command(
    symbol: str = typer.Option(...),
    as_of: Annotated[str | None, typer.Option(help="ISO time with offset. Default: now.")] = None,
    quotes: Annotated[Path | None, typer.Option(
        help="Quote CSV: symbol,listing,currency,quoted_at,bid,ask,feed.")] = None,
    bid: Annotated[float | None, typer.Option()] = None,
    ask: Annotated[float | None, typer.Option()] = None,
    quoted_at: Annotated[str | None, typer.Option(help="ISO time of --bid/--ask.")] = None,
    account: Annotated[Path | None, typer.Option(help="e.g. private/account.yaml")] = None,
    bars: Path = Path("data/prices/daily"),
    config: Path = DECISION_CONFIG,
    evidence_db: Annotated[Path, typer.Option(help="Registry holding backtest runs.")] = DEFAULT_DB,
    synthetic: bool = typer.Option(False, help="Label the inputs as synthetic."),
    db: Path = PRIVATE_DB,
):
    """Buy now, sell now, rest a limit, or wait? Writes a ticket; never places an order."""
    from datetime import UTC, datetime

    from apex_mm.core.config import load_config
    from apex_mm.decision.decide import decide, gather, utc_time
    from apex_mm.decision.quotes import latest_quote

    try:
        moment = utc_time(as_of) if as_of else datetime.now(UTC)
        quote = None
        if quotes is not None:
            quote = latest_quote(quotes, symbol, moment)
        elif bid is not None and ask is not None and quoted_at:
            quote = {"bid": bid, "ask": ask, "quoted_at": utc_time(quoted_at).isoformat(),
                     "currency": "USD", "feed": "manual"}
        elif any(v is not None for v in (bid, ask, quoted_at)):
            raise ValueError("--bid, --ask and --quoted-at go together")
        inputs = gather(symbol, moment, load_config(config), quote, bars, account, evidence_db,
                        synthetic)
        result = decide(db, inputs)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(result["text"])
    typer.echo(f"run {result['run_id']}; {', '.join(result['artifacts'])}")


WATCHLIST = Path("configs/watchlist.txt")
OUTLOOK_DB = Path("artifacts/outlook.sqlite")


@stocks.command("update")
def stocks_update(
    watchlist: Annotated[Path, typer.Option(help="Ticker list or iShares CSV.")] = WATCHLIST,
    years: int = typer.Option(5, min=2, max=20),
    bars: Path = Path("data/prices/daily"),
    feed: str = typer.Option("iex", help="Alpaca feed: iex or sip."),
):
    """Download daily prices for the watchlist (needs free Alpaca data keys)."""
    import time
    from datetime import timedelta

    from requests import RequestException

    from apex_mm.data.providers.bars import AlpacaDailyBars, BarsError, CSVBarStore
    from apex_mm.decision.outlook import now, read_watchlist

    fetcher, failed, written = AlpacaDailyBars(CSVBarStore(bars), feed=feed), {}, 0
    end = now().date()
    try:
        symbols = read_watchlist(watchlist)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for symbol in symbols:
        try:
            fetcher.fetch(symbol, end - timedelta(days=365 * years), end)
            written += 1
            time.sleep(0.7)  # two calls per symbol; the free plan allows 200 a minute
        except (BarsError, RequestException) as exc:
            failed[symbol] = str(exc)
            if "APCA_API_KEY_ID" in str(exc):
                raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({"written": written, "failed": failed}, indent=2))


@stocks.command("outlook")
def stocks_outlook(
    watchlist: Annotated[Path, typer.Option(help="Ticker list or iShares CSV.")] = WATCHLIST,
    send: bool = typer.Option(False, "--send", help="Also send to enabled alert channels."),
    channels_config: Path = Path("configs/alerts.yaml"),
    bars: Path = Path("data/prices/daily"),
    config: Path = DECISION_CONFIG,
    evidence_db: Path = DEFAULT_DB,
    db: Path = OUTLOOK_DB,
):
    """Forecast 1, 5 and 21-day price ranges, save them for scoring, and print a summary."""
    from apex_mm.alerts.channels import ChannelError, build_channels
    from apex_mm.core.config import load_config
    from apex_mm.decision.outlook import message, now, outlook, read_watchlist, save

    try:
        result = outlook(read_watchlist(watchlist), bars, now(), load_config(config), evidence_db)
        if not result["forecasts"]:
            raise ValueError(f"no usable prices in {bars.as_posix()}; run apex-mm stocks update")
        save(db, result)
        text = message(result)
        typer.echo(text)
        if send:
            for name, channel in build_channels(load_config(channels_config), typer.echo).items():
                if name != "stdout":
                    channel.send("Stock outlook", text)
    except (ValueError, OSError, KeyError, ChannelError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@stocks.command("plan")
def stocks_plan(
    holdings: Annotated[Path, typer.Option(
        help="CSV: symbol,shares,price,currency,account,kind,sector,proxy")] = Path(
        "data/private/holdings.csv"),
    usdcad: float = typer.Option(..., min=0.1, help="Canadian dollars per US dollar."),
    new_money: float = typer.Option(0, min=0, help="Extra CAD to invest."),
    account: str = typer.Option("", help="Account the new money is in, such as TFSA."),
    rules: Path = Path("configs/plan.yaml"),
    download: bool = typer.Option(False, "--download", help="Fetch missing price history first."),
    bars: Path = Path("data/prices/daily"),
    config: Path = DECISION_CONFIG,
    evidence_db: Path = DEFAULT_DB,
    as_json: bool = typer.Option(False, "--json"),
):
    """List the trades that would bring your holdings back inside your own rules."""
    from datetime import timedelta

    from apex_mm.core.config import load_config
    from apex_mm.data.providers.bars import AlpacaDailyBars, BarsError, CSVBarStore
    from apex_mm.decision.outlook import _drift, now
    from apex_mm.portfolio.plan import make_plan, message, read_holdings, rules_from

    try:
        settings, decision = load_config(rules), load_config(config)
        rows, options = read_holdings(holdings), settings.get("candidates") or []
        moment = now()
        if download:
            wanted = {r["proxy"] or r["symbol"] for r in rows if r["kind"] != "cash"}
            wanted |= {(c.get("proxy") or c["symbol"]).upper() for c in options}
            fetcher = AlpacaDailyBars(CSVBarStore(bars), feed="iex")
            for symbol in sorted(wanted):
                fetcher.fetch(symbol, moment.date() - timedelta(days=1200), moment.date())

        def yearly_drift(symbol):
            return (_drift(symbol, moment, decision, bars, evidence_db)
                    * 252 / decision["horizon_days"])

        plan = make_plan(rows, options, rules_from(settings), bars, moment, usdcad=usdcad,
                         new_money=new_money, new_money_account=account, drift_of=yearly_drift)
    except (ValueError, OSError, KeyError, BarsError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(plan, indent=2) if as_json else message(plan))


@stocks.command("score")
def stocks_score(bars: Path = Path("data/prices/daily"), db: Path = OUTLOOK_DB):
    """Grade saved forecasts: about 80% of prices should land inside the 80% range."""
    from apex_mm.decision.outlook import score

    typer.echo(json.dumps(score(db, bars), indent=2))


@app.command("simulate-goal")
def simulate_goal_command(
    start: float = typer.Option(..., min=0.01),
    target: float = typer.Option(..., min=0.01),
    months: int = typer.Option(..., min=1),
    sharpe: float = typer.Option(0.0, help="Leave at 0 unless a validated strategy supplies one."),
    vol: float = typer.Option(0.4, min=0.0001),
    contribution: float = typer.Option(0.0, min=0, help="Paid at each month end but the last."),
    drawdown: float = typer.Option(0.25, help="Report the chance of losing this share from a peak."),
    seed: int = 20261222,
    db: Path = PRIVATE_DB,
):
    """Odds of reaching a target, and of a large loss. Reports risk; never suggests more."""
    from apex_mm.decision.decide import record_goal

    try:
        result = record_goal(db, {"start": start, "target": target, "months": months,
                                  "sharpe": sharpe, "vol": vol, "monthly_contribution": contribution,
                                  "drawdown": drawdown, "seed": seed})
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


market = typer.Typer(no_args_is_help=True, help="Public order-book recording (read-only).")
app.add_typer(market, name="market")
MARKET_ROOT = Path("data/market")


@market.command("record")
def market_record(
    pair: str = typer.Option("BTC/USD"),
    hours: float = typer.Option(24, min=0.001),
    root: Path = MARKET_ROOT,
):
    """Record Kraken's public book and trades to Parquet. No account, no key, no orders."""
    import asyncio

    from apex_mm.market.kraken import record

    try:
        result = asyncio.run(record(root, pair.upper(), hours * 3600,
                                    log=lambda text: typer.echo(text, err=True)))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


def _echo_run(function, *args, **kwargs):
    try:
        typer.echo(json.dumps(function(*args, **kwargs), indent=1))
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@market.command("synthetic")
def market_synthetic(
    root: Annotated[Path, typer.Option(help="Output root; keep it apart from data/market.")],
    seconds: int = typer.Option(600, min=10),
    seed: int = 1,
):
    """Write a labelled SYNTHETIC recording for offline use."""
    from apex_mm.market.synthetic import write_synthetic

    typer.echo(json.dumps(write_synthetic(root, seed, seconds).counts))


@market.command("verify")
def market_verify(
    date_: Annotated[str, typer.Option("--date", help="UTC date, YYYY-MM-DD.")],
    pair: str = "BTC/USD",
    root: Path = MARKET_ROOT,
    db: Path = DEFAULT_DB,
):
    """Re-verify every checksum and list gaps for one recorded day."""
    from apex_mm.market.study import run_verify

    _echo_run(run_verify, db, root, pair.upper(), date_, date_)


@market.command("calibrate")
def market_calibrate(
    start: Annotated[str, typer.Option("--from", help="UTC date.")],
    end: Annotated[str, typer.Option("--to", help="UTC date.")],
    pair: str = "BTC/USD",
    window_seconds: float = typer.Option(300, min=30),
    train_share: float = typer.Option(0.6, min=0.1, max=0.9),
    root: Path = MARKET_ROOT,
    db: Path = DEFAULT_DB,
):
    """Fit volatility, fill intensity, order flow and fair value; diagnose out of sample."""
    from apex_mm.market.study import run_calibrate

    _echo_run(run_calibrate, db, root, pair.upper(), start, end, window_seconds, train_share)


@mm.command("stress")
def mm_stress(
    compare: str = typer.Option(..., help="mm.compare run id (supplies frozen strategies)."),
    windows: int = typer.Option(24, min=2),
    seed: int = 1,
    db: Path = DEFAULT_DB,
):
    """SYNTHETIC stress: clustered flow, jumps, wide spreads, doubled costs, added latency."""
    from apex_mm.market.stress import run_stress

    _echo_run(run_stress, db, compare, windows, seed=seed)


@mm.command("ppo-study")
def mm_ppo_study(
    calibration: str = typer.Option(..., help="market.calibrate run id."),
    steps: int = typer.Option(100_000, min=1024, help="Training steps per policy."),
    workers: int = typer.Option(7, min=1),
    db: Path = DEFAULT_DB,
):
    """Retrain PPO on the calibrated simulator and compare it with tuned classical quoting."""
    from apex_mm.training.ppo_study import run

    _echo_run(run, db, calibration, steps, workers=workers)


CALIBRATION = typer.Option(..., help="market.calibrate run id (fixes data and split).")


@mm.command("replay")
def mm_replay(
    strategy: str = typer.Option(...),
    calibration: str = CALIBRATION,
    queue: str = "conservative",
    latency_ms: float = typer.Option(250, min=0),
    schedule: Annotated[str | None, typer.Option(help="Fee schedule in configs/costs.yaml.")] = None,
    db: Path = DEFAULT_DB,
):
    """Replay one strategy over recorded TRAINING windows. No order leaves the process."""
    from apex_mm.market.study import run_replay

    _echo_run(run_replay, db, calibration, strategy, queue, latency_ms, schedule)


@mm.command("compare")
def mm_compare(
    calibration: str = CALIBRATION,
    strategies: str = "fixed,skew,as,as-fee",
    latency_ms: str = typer.Option("250,1000", help="Comma-separated; the first is used to tune."),
    schedule: Annotated[str | None, typer.Option(help="Fee schedule in configs/costs.yaml.")] = None,
    db: Path = DEFAULT_DB,
):
    """Tune on training windows, freeze, then replay the held-out windows once."""
    from apex_mm.market.study import run_compare

    _echo_run(run_compare, db, calibration, strategies.split(","),
              latencies=[float(x) for x in latency_ms.split(",")], schedule=schedule)


paper = typer.Typer(no_args_is_help=True, help="Paper trading and calibration. No orders.")
app.add_typer(paper, name="paper")


@paper.command("run")
def paper_run(
    compare: Annotated[str | None, typer.Option(
        help="Live book session with the frozen strategies of this `mm compare` run.")] = None,
    minutes: float = typer.Option(60, min=1, help="Length of the live book session."),
    symbols: Annotated[str | None, typer.Option(
        help="Comma-separated stocks: one ticket each, with alerts for new non-WAIT ones.")] = None,
    quotes: Annotated[Path | None, typer.Option(
        help="Quote CSV. Default: Alpaca when APCA_API_KEY_ID is set, else no quote.")] = None,
    account: Annotated[Path | None, typer.Option(help="e.g. private/account.yaml")] = None,
    bars: Path = Path("data/prices/daily"),
    alerts_config: Path = Path("configs/alerts.yaml"),
    config: Path = DECISION_CONFIG,
    root: Path = MARKET_ROOT,
    evidence_db: Annotated[Path, typer.Option(help="Registry holding study runs.")] = DEFAULT_DB,
    db: Path = PRIVATE_DB,
):
    """Predict live, log before the outcome, settle later. Safe to stop and restart."""
    import os

    if (compare is None) == (symbols is None):
        raise typer.BadParameter("give either --compare (live book) or --symbols (tickets)")
    try:
        if compare:
            from apex_mm.market.paper import run_live, settings_from

            result = run_live(db, settings_from(evidence_db, compare), root, minutes * 60,
                              log=lambda line: typer.echo(line, err=True))
        else:
            from apex_mm.accounts.providers import alpaca_quotes
            from apex_mm.alerts.channels import build_channels
            from apex_mm.alerts.runner import load_alert_config
            from apex_mm.core.config import load_config
            from apex_mm.decision.paper import run_pass
            from apex_mm.decision.quotes import latest_quote

            settings_, rules = load_config(config), load_alert_config(alerts_config)
            key, secret = (os.environ.get(n) for n in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"))

            def quote_of(symbol, moment):
                if quotes is not None:
                    return latest_quote(quotes, symbol, moment)
                if not (key and secret):
                    return None
                row = {"symbol": symbol, "listing": "XNYS", "currency": "USD",
                       "executed_at": moment.isoformat()}
                found = alpaca_quotes([row], key, secret, "iex",
                                      int(1000 * settings_["max_quote_age_seconds"]))
                return found[0] if found else None

            result = run_pass(db, [s.strip().upper() for s in symbols.split(",")], settings_,
                              quote_of, bars, account, evidence_db,
                              build_channels(rules, typer.echo), rules)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=1))


@paper.command("reconcile")
def paper_reconcile(
    fills: Annotated[Path, typer.Option(
        help="CSV: id,symbol,listing,currency,side,quantity,price,executed_at.")],
    quotes: Annotated[Path | None, typer.Option(
        help="Quote CSV. Default: the quote on each ticket.")] = None,
    max_age_seconds: float = typer.Option(60, min=0.001),
    db: Path = PRIVATE_DB,
):
    """Compare fills you entered by hand with the tickets and the midpoint."""
    from apex_mm.decision.paper import reconcile

    _echo_run(reconcile, db, fills, quotes, int(max_age_seconds * 1000))


@app.command("backtest")
def signal_backtest(
    signal: str = typer.Option(..., help="insider-cluster or momentum-12-1."),
    config: Path = DECISION_CONFIG,
    open_holdout: bool = typer.Option(
        False, help="Also evaluate the frozen choice on the holdout. This can be done once."),
    synthetic: str = typer.Option("", help="SYNTHETIC world instead of real data: null or effect."),
    seed: int = 1,
    db: Path = DEFAULT_DB,
):
    """Walk-forward selection, freeze, and (with --open-holdout) the single holdout test."""
    from apex_mm.decision import backtest as bt

    if signal not in bt.SIGNALS or synthetic not in ("", "null", "effect"):
        raise typer.BadParameter(f"signals: {', '.join(bt.SIGNALS)}; synthetic: null or effect")
    try:
        settings_ = bt.load_config(config)
        if synthetic:
            source = bt.synthetic_source(signal, seed, synthetic == "effect")
            settings_["holdout_start"] = "2018-01-01"
        else:
            source = {"kind": "store", **{k: str(settings_[k]) for k in
                                          ("bars", "benchmark", "start", "end", "signals_config")}}
            if problems := bt.preflight(db, signal, source):
                typer.echo(json.dumps({"status": "pending", "signal": signal,
                                       "missing": problems}, indent=1))
                raise typer.Exit(2)
        chosen = bt.run_select(db, signal, settings_, source)
        out = {"label": "SYNTHETIC" if synthetic else "real data", "selection": chosen}
        if open_holdout:
            out["holdout"] = bt.run_holdout(db, chosen["run_id"])
            out = {"verdict": out["holdout"]["verdict"], **out}
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(out, indent=1))


if __name__ == "__main__":
    app()
