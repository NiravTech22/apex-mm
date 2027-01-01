"""`apex-mm kalshi ...` commands."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, help="Kalshi mispricing and arbitrage (read-only).")
CONFIG = Path("configs/kalshi.yaml")
DB = Path("artifacts/apex.sqlite")
CAPTURES = Path("data/kalshi/captures")
DEMO = Path("tests/fixtures/synthetic/kalshi")


def _show(value) -> None:
    typer.echo(json.dumps(value, indent=2))


def _fail(exc: Exception):
    raise typer.BadParameter(f"{type(exc).__name__}: {exc}") from exc


def _settings(path: Path) -> dict:
    from apex_mm.kalshi.scan import load_settings

    try:
        return load_settings(path)
    except (ValueError, TypeError, OSError) as exc:
        _fail(exc)


def _client():
    from apex_mm.kalshi.client import KalshiClient

    return KalshiClient()


@app.command()
def probe():
    """Fetch one open event and one order book, and check both parse."""
    from apex_mm.kalshi.client import KalshiError
    from apex_mm.kalshi.types import Book, Event

    client = _client()
    try:
        raw = client.get("/events", status="open", limit=1, with_nested_markets="true")
        event = Event.from_api(raw["events"][0])
        book = Book.from_api(client.book(event.markets[0].ticker))
    except (KalshiError, KeyError, IndexError, ValueError, ArithmeticError) as exc:
        _fail(exc)
    _show({"ok": True, "event": event.ticker, "markets": len(event.markets),
           "yes_offers": len(book.yes), "no_offers": len(book.no)})


@app.command()
def scan(
    series: Annotated[list[str] | None, typer.Option(help="Limit to these series.")] = None,
    interval: Annotated[float | None, typer.Option(min=30, help="Repeat every N s.")] = None,
    capture: Annotated[list[Path] | None, typer.Option(help="Use saved captures.")] = None,
    config: Path = CONFIG,
    db: Path = DB,
):
    """Search open events for baskets that profit in every outcome, after fees."""
    from apex_mm.alerts.channels import ChannelError, build_channels
    from apex_mm.alerts.engine import daemon
    from apex_mm.kalshi.client import KalshiError, in_maintenance
    from apex_mm.kalshi.scan import read_capture, run_scan, send_alerts

    settings = _settings(config)
    if capture and (interval or series or len(capture) > 2):
        raise typer.BadParameter("--capture takes one or two files and no other source options")
    try:
        channels = build_channels(settings, typer.echo)
        for channel in channels.values():
            channel.check()
    except (ValueError, ChannelError) as exc:
        _fail(exc)
    client = None if capture else _client()

    def once():
        if interval and in_maintenance(datetime.now(UTC)):
            typer.echo("Kalshi weekly maintenance (Thursday 3 to 5 AM Eastern): scan skipped")
            return {"fired": [], "deliveries": []}
        saved = [read_capture(p) for p in capture] if capture else None
        result = run_scan(db, settings, client, captures=saved, series=series)
        sent = [] if capture else send_alerts(db, result["confirmed"], channels,
                                              settings.get("alert_cooldown_hours", 6))
        _show(result)
        return {"fired": result["confirmed"], "deliveries": sent}

    if interval:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        daemon(once, interval)
        return
    try:
        once()
    except (KalshiError, ValueError, OSError) as exc:
        _fail(exc)


@app.command()
def demo(db: Path = Path("artifacts/kalshi-demo/apex.sqlite")):
    """Run the scanner offline on made-up markets with known answers."""
    from apex_mm.kalshi.scan import read_capture, run_scan

    try:
        saved = [read_capture(p) for p in sorted((DEMO / "captures").glob("*.json"))[:2]]
        _show({"data": "SYNTHETIC", **run_scan(db, _settings(CONFIG), captures=saved)})
    except (ValueError, OSError) as exc:
        _fail(exc)


@app.command()
def record(
    series: Annotated[list[str], typer.Option(help="Series to save full books for.")],
    interval: float = typer.Option(60, min=5),
    count: int = typer.Option(1, min=1),
    output: Path = CAPTURES,
    config: Path = CONFIG,
):
    """Save order books over time so `replay` can test whether trades would have filled."""
    import time

    from apex_mm.kalshi.client import KalshiError, in_maintenance
    from apex_mm.kalshi.scan import take_capture, write_capture

    settings, client = _settings(config), _client()
    for number in range(count):
        if number:
            time.sleep(interval)
        if in_maintenance(datetime.now(UTC)):
            typer.echo("Kalshi weekly maintenance: nothing recorded", err=True)
            continue
        try:
            capture, stats = take_capture(client, settings, series=series, every_book=True)
        except KalshiError as exc:  # one bad poll must not end a long recording
            typer.echo(json.dumps({"error": str(exc)}), err=True)
            if count == 1:
                raise typer.Exit(1) from exc
            continue
        typer.echo(json.dumps({"saved": str(write_capture(capture, output)), **stats}))


@app.command()
def replay(
    captures: Path = CAPTURES,
    latency: float = typer.Option(5, min=0, help="Seconds between seeing and trading."),
    results: bool = typer.Option(False, "--results", help="Look up real outcomes online."),
    config: Path = CONFIG,
):
    """Paper-trade detected baskets against later recorded books."""
    from apex_mm.kalshi.client import KalshiError
    from apex_mm.kalshi.replay import load_captures
    from apex_mm.kalshi.replay import replay as run

    try:
        saved, settings = load_captures(captures), _settings(config)
        report, outcomes = run(saved, settings, latency=latency), {}
        if results and report["trades"]:
            tickers = sorted({t for c in saved for t in c["books"]})
            # A result can still be disputed and changed until the market is finalized.
            outcomes = {m["ticker"]: m.get("result") or "" for m in _client().markets(tickers)
                        if m.get("status") == "finalized"}
            report = run(saved, settings, latency=latency, results=outcomes)
    except (ValueError, OSError, KalshiError) as exc:
        _fail(exc)
    _show(report)


@app.command()
def mispricing(
    event: Annotated[str | None, typer.Option(help="Event ticker, fetched live.")] = None,
    capture: Annotated[Path | None, typer.Option(help="Use a saved capture.")] = None,
    forecasts: Annotated[Path | None, typer.Option(
        help="CSV: ticker,probability,stderr,as_of,source")] = None,
    spot: Annotated[float | None, typer.Option(min=0, help="Current underlying price.")] = None,
    vol: Annotated[float | None, typer.Option(min=0, help="Annual volatility, 0.5 = 50%.")] = None,
    vol_error: float = typer.Option(0.15, min=0.001, help="Relative uncertainty in vol."),
    venue: str = "canada",
    bankroll: float = typer.Option(1000, min=1),
    z: float = typer.Option(1.64, min=0, help="Standard errors of doubt to subtract."),
    kelly: float = typer.Option(0.25, min=0, max=1),
    max_age_hours: float = typer.Option(24, min=0),
    config: Path = CONFIG,
):
    """Compare prices with their siblings, a volatility model, or your own forecasts."""
    from apex_mm.kalshi.client import KalshiError
    from apex_mm.kalshi.fair import (
        Forecast,
        coherent,
        digital,
        digital_stderr,
        read_forecasts,
        signal,
    )
    from apex_mm.kalshi.scan import groups, read_capture
    from apex_mm.kalshi.simulate import group_for, resize, risk_settings, together
    from apex_mm.kalshi.states import has_strikes
    from apex_mm.kalshi.types import Book

    settings = _settings(config)
    if venue not in settings["venues"]:
        raise typer.BadParameter(f"venue must be one of {sorted(settings['venues'])}")
    if (event is None) == (capture is None):
        raise typer.BadParameter("choose exactly one of --event or --capture")
    if (spot is None) != (vol is None):
        raise typer.BadParameter("--spot and --vol go together")
    if spot is not None and event is None:
        raise typer.BadParameter("--spot describes one underlying, so it needs --event")
    try:
        risk, bets = risk_settings(settings), []
        if capture:
            data = read_capture(capture)
        else:
            client = _client()
            raw = client.get(f"/events/{event}", with_nested_markets="true")["event"]
            active = [m["ticker"] for m in raw["markets"] if m.get("status") == "active"]
            data = {"series": client.series(), "events": [raw],
                    "books": client.books(active),
                    "taken_at": datetime.now(UTC).isoformat()}
        now = datetime.fromisoformat(data["taken_at"])
        views = read_forecasts(forecasts, now, max_age_hours) if forecasts else []
        consistency, signals = {}, []
        owner = {m["ticker"]: e["series_ticker"] for e in data["events"] for m in e["markets"]}
        for _, space, markets, fee in groups({**data, "relation_markets": []},
                                             {**settings, "relations": []}, venue):
            books = {t: Book.from_api(data["books"][t]) for t in markets if t in data["books"]}
            consistency |= coherent(space, books)
            local = [f for f in views if f.ticker in books]
            for ticker, market in markets.items():
                if spot is None or ticker not in books or not has_strikes(market):
                    continue
                years = (market.close_time - now).total_seconds() / (365 * 86400)
                if years <= 0:
                    continue
                local.append(Forecast(
                    ticker, digital(market, spot, vol, years),
                    max(digital_stderr(market, spot, vol, years, vol_error), 0.01), now,
                    f"lognormal spot={spot} vol={vol}"))
            found = [signal(f, books[f.ticker], fee, bankroll=Decimal(str(bankroll)), z=z,
                            kelly=kelly, max_fraction=0.05, min_edge=Decimal("0.01"))
                     for f in local]
            found = [x for x in found if x]
            signals += found
            if found:
                mids = {t: float(b.yes_ask + b.yes_bid) / 2 for t, b in books.items()
                        if b.yes and b.no}
                bets.append(group_for(space, owner[found[0]["ticker"]], found, mids))
        portfolio = together(bets, bankroll, risk) if bets else None
        if portfolio:
            resize(signals, portfolio["scale"])
    except (KalshiError, ValueError, OSError, KeyError) as exc:
        _fail(exc)
    _show({"venue": venue, "signals": sorted(signals, key=lambda s: -float(s["haircut_ev"])),
           "all_bets_together": portfolio, "consistency": consistency,
           "note": "Signals can lose money and are only as good as the forecast behind them."})


@app.command()
def touch(
    spot: float = typer.Option(..., min=0, help="Price now."),
    barrier: float = typer.Option(..., min=0, help="Price it has to reach."),
    vol: float = typer.Option(..., min=0, help="Annual volatility, 0.5 = 50%."),
    days: float = typer.Option(..., min=0, help="Calendar days left."),
    tail: float = typer.Option(4.0, help="Fat tails: lower is fatter. 0 for a bell curve."),
    closes_only: bool = typer.Option(False, "--closes-only", help="Count daily closes only."),
):
    """Simulate the chance a price touches a level at any time before the deadline."""
    from apex_mm.kalshi.simulate import touch as run

    try:
        _show(run(spot, barrier, vol, days, tail=tail or None,
                  watch="close" if closes_only else "always"))
    except ValueError as exc:
        _fail(exc)


@app.command()
def average(
    level: float = typer.Option(..., help="The contract's strike."),
    days_left: int = typer.Option(..., min=0, help="Days still to come."),
    mean: float = typer.Option(..., help="Expected value for those days."),
    spread: float = typer.Option(..., min=0, help="Usual day-to-day standard deviation."),
    observed: str = typer.Option("", help="Days so far, separated by commas."),
    persistence: float = typer.Option(0.7, min=0, max=0.99, help="Carry-over between days."),
    mean_error: float = typer.Option(0.0, min=0, help="Standard error of --mean."),
    decimals: Annotated[int | None, typer.Option(help="Decimals in the official figure.")] = None,
):
    """Simulate the chance a period average (such as monthly temperature) beats a level."""
    from apex_mm.kalshi.simulate import average_above

    try:
        days = [float(x) for x in observed.split(",") if x.strip()]
        _show(average_above(days, days_left, mean, spread, level, persistence=persistence,
                            mean_error=mean_error, decimals=decimals))
    except ValueError as exc:
        _fail(exc)


@app.command()
def history(
    series: str = typer.Option(...),
    horizon_hours: float = typer.Option(24, min=1),
    limit: int = typer.Option(2000, min=1),
    output: Annotated[Path | None, typer.Option()] = None,
):
    """Save quotes from a fixed time before close for a series' settled markets."""
    from apex_mm.kalshi.calibrate import collect, write_rows
    from apex_mm.kalshi.client import KalshiError

    target = output or Path(f"data/kalshi/history/{series}-{horizon_hours:g}h.csv")
    try:
        rows, skipped = collect(_client(), series, horizon_hours, limit)
        write_rows(rows, target)
    except (KalshiError, OSError, KeyError, ValueError) as exc:
        _fail(exc)
    _show({"rows": len(rows), "skipped": skipped, "output": str(target)})


@app.command()
def calibrate(
    files: Annotated[list[Path], typer.Argument(help="CSV files written by `history`.")],
    venue: str = "canada",
    fee_multiplier: float = typer.Option(1.0, min=0, help="Series multiplier, venue kalshi."),
    config: Path = CONFIG,
):
    """Look for prices that are wrong on average, and re-test them on later events."""
    from apex_mm.kalshi.calibrate import calibrate as run
    from apex_mm.kalshi.calibrate import read_rows
    from apex_mm.kalshi.fees import fee_model

    settings = _settings(config)
    if venue not in settings["venues"]:
        raise typer.BadParameter(f"venue must be one of {sorted(settings['venues'])}")
    try:
        fee = fee_model(venue, settings["venues"][venue], "quadratic", fee_multiplier)
        _show(run(read_rows(files), fee))
    except (ValueError, OSError, KeyError) as exc:
        _fail(exc)
