"""Capture market data, then detect arbitrage as a pure function of that capture.

Because `detect` never touches the network, any saved run can be recomputed exactly.
"""

import hashlib
import json
import time
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from apex_mm.core import registry
from apex_mm.core.config import load_config
from apex_mm.core.db import connect
from apex_mm.kalshi.arbitrage import screen, solve
from apex_mm.kalshi.fees import FeeModel, UnknownFee, fee_model
from apex_mm.kalshi.states import StateSpace, event_spaces, relation_space
from apex_mm.kalshi.types import Book, Event, Market

REQUIRED = ("capital", "min_profit", "hurdle_rate", "confirm_seconds", "max_skew_seconds",
            "venues")


def load_settings(path: Path) -> dict:
    config = load_config(path)
    missing = [k for k in REQUIRED if k not in config]
    if missing or not config["venues"]:
        raise ValueError(f"{path}: missing or empty settings: {missing or ['venues']}")
    return config


def eligible(market: Market, venue: dict, category: str | None) -> bool:
    if venue.get("categories") and category not in venue["categories"]:
        return False
    days = venue.get("min_listed_days")
    if days:
        if not market.open_time or not market.close_time:
            return False
        return market.close_time - market.open_time >= timedelta(days=days)
    return True


def _fee(name: str, venue: dict, series: dict, event: Event | None = None) -> FeeModel:
    kind, multiplier = series.get("fee_type"), series.get("fee_multiplier")
    if event and event.fee_type_override:
        kind = event.fee_type_override
    if event and event.fee_multiplier_override is not None:
        multiplier = event.fee_multiplier_override
    return fee_model(name, venue, kind, multiplier)


def groups(capture: dict, config: dict, venue_name: str):
    """Yield (title, space, tradable markets, fee) for one venue."""
    venue, series = config["venues"][venue_name], capture["series"]
    everything: dict[str, tuple[Market, dict, Event | None]] = {}
    for raw in capture["events"]:
        event = Event.from_api(raw)
        info = series.get(event.series, {})
        everything.update({m.ticker: (m, info, event) for m in event.markets})
        markets = {m.ticker: m for m in event.markets if eligible(m, venue, info.get("category"))}
        if not markets:
            continue
        try:
            fee = _fee(venue_name, venue, info, event)
        except UnknownFee:
            continue
        for space in event_spaces(event, config.get("settlement_grid")):
            yield event.title, space, {t: markets[t] for t in space.markets if t in markets}, fee
    for raw in capture.get("relation_markets", []):
        market = Market.from_api(raw)
        name = market.event_ticker.split("-")[0]  # event tickers start with their series
        everything.setdefault(market.ticker, (market, series.get(name, {}), None))
    for relation in config.get("relations") or []:
        members = [everything.get(t) for t in relation["markets"]]
        if any(m is None or not m[0].usable for m in members):
            continue
        try:
            # A relation can span series: charge every leg the highest of their fees.
            fee = max((_fee(venue_name, venue, m[1], m[2]) for m in members),
                      key=lambda f: (f.coefficient, f.flat))
        except UnknownFee:
            continue
        space = relation_space(relation["name"], relation["markets"], relation["rules"])
        yield relation["name"], space, {m[0].ticker: m[0] for m in members
                                        if eligible(m[0], venue, m[1].get("category"))}, fee


def _describe(found, title: str, space: StateSpace, markets, venue: str, ages, days) -> dict:
    roi = found.worst_profit / found.cost
    return {
        "id": found.key, "venue": venue, "group": space.name, "title": title,
        "basis": space.basis, "states_checked": len(space.payoff),
        "legs": [{"ticker": x.ticker, "side": x.side, "contracts": str(x.quantity),
                  "limit": str(x.limit), "cash": str(x.cash), "label": markets[x.ticker].label,
                  "rules": markets[x.ticker].rules} for x in found.legs],
        "cost": str(found.cost), "guaranteed_profit": str(found.worst_profit),
        "best_profit": str(found.best_profit), "worst_state": found.worst_state,
        "roi": round(float(roi), 6), "days": round(days, 2),
        "annualised": round(float(roi) * 365 / max(days, 1.0), 4),
        "book_skew_seconds": round(ages, 3),
    }


def detect(capture: dict, config: dict) -> list[dict]:
    now = datetime.fromisoformat(capture["taken_at"])
    results = []
    for venue in config["venues"]:
        for title, space, markets, fee in groups(capture, config, venue):
            held = {t: capture["books"][t] for t in markets if t in capture["books"]}
            if not held:
                continue
            books = {t: Book.from_api(b) for t, b in held.items()}
            payouts = [markets[t].payout_time for t in held if markets[t].payout_time]
            days = max([(p - now).total_seconds() / 86400 for p in payouts] + [0.0])
            found = solve(space, books, fee, capital=Decimal(str(config["capital"])),
                          hurdle=float(config["hurdle_rate"]) * days / 365,
                          min_profit=Decimal(str(config["min_profit"])))
            if found is None:
                continue
            stamps = [datetime.fromisoformat(held[x.ticker]["at"]) for x in found.legs]
            skew = (max(stamps) - min(stamps)).total_seconds()
            if skew <= config["max_skew_seconds"]:
                results.append(_describe(found, title, space, markets, venue, skew, days))
    return sorted(results, key=lambda r: (-Decimal(r["guaranteed_profit"]), r["venue"], r["id"]))


def _flagged(capture: dict, config: dict) -> set[str]:
    """Tickers in any group whose displayed top-of-book prices admit an arbitrage."""
    wanted = set()
    for venue in config["venues"]:
        for _, space, markets, fee in groups(capture, config, venue):
            if set(markets) <= wanted:
                continue
            if screen(space, {t: m.top for t, m in markets.items()}, fee):
                wanted |= set(markets)
    return wanted


def take_capture(client, config: dict, *, series: list[str] | None = None,
                 every_book: bool = False) -> tuple[dict, dict]:
    """Fetch the universe, then full depth for flagged groups (or every market)."""
    info = client.series()
    events = [e for s in (series or [None]) for e in client.open_events(s)]
    related = sorted({t for r in config.get("relations") or [] for t in r["markets"]})
    capture = {"version": 1, "taken_at": datetime.now(UTC).isoformat(), "series": info,
               "events": events, "books": {},
               "relation_markets": client.markets(related) if related else []}
    usable = {m["ticker"] for e in events for m in e.get("markets") or ()
              if m.get("status") == "active"}
    wanted = (usable if every_book else _flagged(capture, config)) | set(related)
    stats = {"events": len(events), "markets": len(usable), "books_fetched": len(wanted)}
    keep = [e for e in events if any(m["ticker"] in wanted for m in e.get("markets") or ())]
    names = {e["series_ticker"] for e in keep} | {t.split("-")[0] for t in related}
    capture["events"], capture["series"] = keep, {k: v for k, v in info.items() if k in names}
    # Group order keeps the legs of one opportunity close together in time.
    order = [m["ticker"] for e in keep for m in e["markets"] if m["ticker"] in wanted]
    capture["books"] = {t: client.book(t) for t in dict.fromkeys([*order, *related])}
    capture["taken_at"] = datetime.now(UTC).isoformat()
    return capture, stats


def refresh(client, capture: dict) -> dict:
    books = {t: client.book(t) for t in capture["books"]}
    return {**capture, "books": books, "taken_at": datetime.now(UTC).isoformat()}


def confirmed(first: list[dict], second: list[dict]) -> list[dict]:
    """Only groups that showed a profit in both captures; report the later numbers."""
    seen = {(x["venue"], x["group"]) for x in first}
    return [x for x in second if (x["venue"], x["group"]) in seen]


def write_capture(capture: dict, directory: Path) -> Path:
    stamp = datetime.fromisoformat(capture["taken_at"]).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(directory) / f"{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(capture, sort_keys=True), encoding="utf-8")
    return path


def read_capture(path: Path) -> dict:
    capture = json.loads(Path(path).read_text(encoding="utf-8"))
    if capture.get("version") != 1:
        raise ValueError(f"{path} is not a version 1 Kalshi capture")
    return capture


def run_scan(db: Path, config: dict, client=None, *, captures: list[dict] | None = None,
             series: list[str] | None = None, sleep=time.sleep) -> dict:
    """One recorded scan. `captures` replays saved data instead of using the network."""
    stats = {}
    if captures is None:
        capture, stats = take_capture(client, config, series=series)
        captures = [capture]
        if detect(capture, config):
            sleep(config["confirm_seconds"])
            captures.append(refresh(client, capture))
    folder = Path(db).parent / "kalshi" / "snapshots"
    run_id, snapshots = uuid.uuid4().hex, {}
    for number, capture in enumerate(captures):
        path = write_capture(capture, folder / "incoming")
        snapshots[f"capture{number}"] = registry.snapshot(path, folder, db)
        path.unlink()
    registry.start_run(db, "kalshi.scan", config, snapshots, (), run_id)
    try:
        found = _evaluate(captures, config)
        registry.finish_run(db, run_id, {"stats": stats, **found})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "stats": stats, **found}


def _evaluate(captures: list[dict], config: dict) -> dict:
    first = detect(captures[0], config)
    if len(captures) == 1:
        return {"confirmed": [], "unconfirmed": first}
    again = confirmed(first, detect(captures[1], config))
    kept = {(x["venue"], x["group"]) for x in again}
    return {"confirmed": again,
            "unconfirmed": [x for x in first if (x["venue"], x["group"]) not in kept]}


@registry.reproducer("kalshi.scan")
def _reproduce(db: Path, run: dict) -> dict:
    captures = []
    for name, item in sorted(run["snapshots"].items()):
        path = registry.resolve(db, item["path"])
        if not path.exists():
            raise ValueError(f"snapshot missing: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"snapshot integrity failure: {name}")
        captures.append(read_capture(path))
    found = _evaluate(captures, run["config"])
    if any(found[k] != run["metrics"][k] for k in found):
        raise ValueError("reproduction differs from the saved run")
    return {"confirmed": len(found["confirmed"]), "unconfirmed": len(found["unconfirmed"])}


ALERT_SCHEMA = """CREATE TABLE IF NOT EXISTS kalshi_alerts (
 id TEXT NOT NULL, venue TEXT NOT NULL, channel TEXT NOT NULL, sent_at TEXT NOT NULL,
 PRIMARY KEY (id, venue, channel))"""


def alert_text(item: dict) -> str:
    lines = [(f"[APEX Kalshi] {item['venue']}: ${item['guaranteed_profit']} locked on "
             f"${item['cost']} ({item['roi']:.2%} over {item['days']:.0f} days)"),
             f"{item['title']} | {item['basis']}"]
    lines += [f" - buy {x['contracts']} {x['side'].upper()} {x['ticker']} at {x['limit']} or less"
              for x in item["legs"]]
    return "\n".join([*lines, ("Research signal. No order is placed. The profit is locked only if "
                      "every leg fills; read each contract's rules first.")])


def send_alerts(db: Path, items: list[dict], channels: dict, cooldown_hours: float,
                now: datetime | None = None) -> list[dict]:
    """Deliver each opportunity once per cooldown. A failed channel is retried next pass."""
    from apex_mm.alerts.channels import ChannelError

    now, log = now or datetime.now(UTC), []
    for item in items:
        for name, channel in channels.items():
            key = (item["id"], item["venue"], name)
            with connect(db) as connection:
                connection.execute(ALERT_SCHEMA)
                row = connection.execute(
                    "SELECT sent_at FROM kalshi_alerts WHERE id=? AND venue=? AND channel=?",
                    key).fetchone()
            if row and now - datetime.fromisoformat(row[0]) < timedelta(hours=cooldown_hours):
                continue
            try:
                channel.send(f"Kalshi arbitrage: {item['group']}", alert_text(item))
            except ChannelError as exc:
                log.append({"id": item["id"], "channel": name, "status": f"failed: {exc}"})
                continue
            with connect(db) as connection:
                connection.execute("INSERT OR REPLACE INTO kalshi_alerts VALUES (?,?,?,?)",
                                   (*key, now.isoformat()))
            log.append({"id": item["id"], "channel": name, "status": "sent"})
    return log
