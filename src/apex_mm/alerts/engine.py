"""Alert rules, persisted state and delivery.

An alert fires once per cluster *state change*: the first time a cluster
qualifies, or when a new member joins or a new threshold is crossed. An
unchanged (or shrinking) cluster never fires again. State lives in SQLite,
so restarts are safe: alerts are recorded with pending deliveries in one
transaction, and any pending, deferred or failed delivery is retried on the
next pass. Dry-run state is kept separately from live state and dry runs never
contact a push channel.
"""

import json
import logging
import time as clock
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from apex_mm.data import insider_store
from apex_mm.signals.classify import visible_filter
from apex_mm.signals.clusters import detect_clusters, filing_link
from apex_mm.signals.form4_parser import utc_text

log = logging.getLogger("apex_mm.alerts")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
 id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT NOT NULL CHECK (mode IN ('live','dry_run')),
 rule TEXT NOT NULL, issuer_cik TEXT NOT NULL, kind TEXT NOT NULL, state TEXT NOT NULL,
 payload TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alerts_key ON alerts(mode, rule, issuer_cik, id);
CREATE TABLE IF NOT EXISTS alert_deliveries (
 alert_id INTEGER NOT NULL REFERENCES alerts(id), channel TEXT NOT NULL,
 status TEXT NOT NULL CHECK (status IN
   ('pending','sent','failed','deferred','dry_run','abandoned')),
 attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, updated_at TEXT NOT NULL,
 PRIMARY KEY (alert_id, channel)
);
"""
RETRYABLE = ("pending", "failed", "deferred")


def ensure_schema(connection) -> None:
    connection.executescript(SCHEMA)


def money(value) -> str:
    return f"${Decimal(value):,.2f}"


# --- rule evaluation ---------------------------------------------------------------------

def evaluate_cluster_rule(connection, rule: dict, signal_settings: dict, as_of: datetime,
                          liquidity=None) -> list[dict]:
    settings = {k: dict(v) if isinstance(v, dict) else v for k, v in signal_settings.items()}
    settings["clusters"] = {
        "window_days": rule.get("window_days", 30),
        "min_insiders": 1 if rule.get("opportunistic_only") else rule.get("min_insiders", 3),
        "min_value": 0 if rule.get("opportunistic_only") else rule.get("min_value", 0),
    }
    watchlist = {t.upper() for t in rule.get("watchlist") or []}
    candidates = []
    for cluster in detect_clusters(connection, as_of, settings, liquidity):
        if watchlist and (cluster["ticker"] or "") not in watchlist:
            continue
        counted = cluster["members"]
        if rule.get("opportunistic_only"):
            counted = [m for m in counted if m["classification"]["status"] == "opportunistic"]
            value = sum((Decimal(m["value"]) for m in counted), Decimal(0))
            if len(counted) < rule.get("min_insiders", 3) or value < Decimal(
                    str(rule.get("min_value", 0))):
                continue
        senior = any({"ceo", "cfo"} & set(m["roles"]) for m in cluster["members"])
        if rule.get("require_ceo_cfo") and not senior:
            continue
        crossed = [f"value>={tier}" for tier in rule.get("value_tiers") or []
                   if Decimal(cluster["total_value"]) >= Decimal(str(tier))]
        if senior:
            crossed.append("ceo_or_cfo")
        candidates.append({
            "issuer_cik": cluster["issuer_cik"],
            "members": sorted(m["owner_cik"] for m in counted),
            "crossed": crossed,
            "cluster": cluster,
        })
    return candidates


def evaluate_selling_rule(connection, rule: dict, held: set[str], as_of: datetime) -> list[dict]:
    """Informational: open-market insider sales of held tickers inside the window."""
    if not held:
        return []
    as_of_text = utc_text(as_of)
    start = utc_text(as_of - timedelta(days=rule.get("window_days", 30)))
    rows = connection.execute(
        f"""SELECT f.accession, f.issuer_cik, f.issuer_ticker, f.issuer_name, f.accepted_at,
               f.aff10b5one, t.seq, t.transaction_date, t.shares, t.price, t.footnote_10b5_1,
               o.owner_cik, o.owner_name, o.officer_title
            FROM insider_transactions t JOIN filings f USING (accession)
            JOIN filing_owners o ON o.accession = f.accession AND o.position = 0
            WHERE t.table_kind = 'non_derivative' AND t.code = 'S'
              AND t.acquired_disposed = 'D' AND t.shares IS NOT NULL AND t.price IS NOT NULL
              AND f.accepted_at > :start AND {visible_filter()}
            ORDER BY f.issuer_cik, f.accepted_at, f.accession, t.seq""",
        {"start": start, "as_of": as_of_text},
    ).fetchall()
    by_issuer: dict[str, list] = {}
    for row in rows:
        if (row["issuer_ticker"] or "").upper() in held:
            by_issuer.setdefault(row["issuer_cik"], []).append(dict(row))
    candidates = []
    for issuer_cik, sales in by_issuer.items():
        total = sum((Decimal(s["shares"]) * Decimal(s["price"]) for s in sales), Decimal(0))
        if total < Decimal(str(rule.get("min_value", 0))):
            continue
        latest = sales[-1]
        candidates.append({
            "issuer_cik": issuer_cik,
            "members": sorted(f"{s['accession']}:{s['seq']}" for s in sales),
            "crossed": [],
            "selling": {
                "ticker": latest["issuer_ticker"], "issuer_name": latest["issuer_name"],
                "as_of": as_of_text, "window_days": rule.get("window_days", 30),
                "total_value": str(total),
                "sales": [{
                    "seller": s["owner_name"], "officer_title": s["officer_title"],
                    "transaction_date": s["transaction_date"], "accepted_at": s["accepted_at"],
                    "shares": s["shares"], "price": s["price"],
                    "value": str(Decimal(s["shares"]) * Decimal(s["price"])),
                    "pre_arranged_10b5_1": bool(s["aff10b5one"] or s["footnote_10b5_1"]),
                    "link": filing_link(s["issuer_cik"], s["accession"]),
                } for s in sales],
            },
        })
    return candidates


# --- state changes -----------------------------------------------------------------------

def decide(connection, mode: str, rule: str, candidate: dict) -> dict | None:
    """Return the alert to fire for a candidate, or None when its state is unchanged."""
    last = connection.execute(
        "SELECT state FROM alerts WHERE mode=? AND rule=? AND issuer_cik=? "
        "ORDER BY id DESC LIMIT 1",
        (mode, rule, candidate["issuer_cik"]),
    ).fetchone()
    members, crossed = set(candidate["members"]), set(candidate["crossed"])
    if last is not None:
        previous = json.loads(last["state"])
        old_members, old_crossed = set(previous["members"]), set(previous["crossed"])
        if old_members & members:  # same episode: fire only on growth
            new_members, new_crossed = members - old_members, crossed - old_crossed
            if not new_members and not new_crossed:
                return None
            return {"kind": "escalation", "new_members": sorted(new_members),
                    "new_thresholds": sorted(new_crossed)}
    return {"kind": "new", "new_members": sorted(members), "new_thresholds": sorted(crossed)}


# --- rendering ---------------------------------------------------------------------------

DISCLAIMER = "Research signal only. Not investment advice; no order is placed."


def render(rule: dict, decision: dict, candidate: dict) -> tuple[str, str]:
    if "selling" in candidate:
        s = candidate["selling"]
        subject = (f"[APEX informational] {decision['kind'].upper()} insider selling of held "
                   f"name {s['ticker']}")
        lines = [subject, (f"{s['issuer_name']} (CIK {candidate['issuer_cik']}) | rule "
                 f"{rule['name']} | as of {s['as_of']} | window {s['window_days']} days"),
                 "INFORMATIONAL: insider sales are weak and often pre-planned signals. "
                 + DISCLAIMER,
                 f"Total sold: {money(s['total_value'])}", "Sales:"]
        for sale in s["sales"]:
            plan = " (10b5-1 plan)" if sale["pre_arranged_10b5_1"] else ""
            lines += [(f" - {sale['seller']}{', ' + sale['officer_title'] if sale['officer_title'] else ''}"
                      f"{plan}: trade {sale['transaction_date']}, accepted {sale['accepted_at']}, "
                      f"{sale['shares']} @ {sale['price']} = {money(sale['value'])}"),
                      f"   {sale['link']}"]
        return subject, "\n".join(lines) + "\n"
    c = candidate["cluster"]
    subject = (f"[APEX insider alert] {decision['kind'].upper()} cluster buy {c['ticker']}: "
               f"{c['insiders']} insiders, {money(c['total_value'])}")
    score = c["score"]
    terms = " + ".join(f"{k} {v}" for k, v in score["terms"].items())
    lines = [
        subject,
        (f"{c['issuer_name']} (CIK {c['issuer_cik']}) | rule {rule['name']} | as of {c['as_of']}"
        f" | window {c['window_days']} days"),
        DISCLAIMER,
        f"Filings accepted {c['first_filing_at']} to {c['last_filing_at']}",
        f"Score {score['total']} = {terms}",
    ]
    if score["flags"]:
        lines.append("Flags: " + "; ".join(score["flags"]))
    if decision["kind"] == "escalation":
        joined = [m["name"] for m in c["members"] if m["owner_cik"] in decision["new_members"]]
        lines.append("Escalation: new members " + (", ".join(joined) or "none")
                     + "; new thresholds " + (", ".join(decision["new_thresholds"]) or "none"))
    lines.append("Buyers:")
    for m in c["members"]:
        cls = m["classification"]
        history = ", insufficient history" if cls["insufficient_history"] else ""
        title = f"; {m['officer_title']}" if m["officer_title"] else ""
        co = f"; with {m['co_reporters']}" if m["co_reporters"] else ""
        lines.append(f" - {m['name']} ({', '.join(m['roles'])}{title}{co}), {cls['status']}"
                     f"{history}: {money(m['value'])}")
        for p in m["purchases"]:
            lines += [(f"   trade {p['transaction_date']}, accepted {p['accepted_at']}: "
                      f"{p['shares']} @ {p['price']} = {money(p['value'])}"), f"   {p['link']}"]
    return subject, "\n".join(lines) + "\n"


# --- delivery ----------------------------------------------------------------------------

def in_quiet_hours(quiet: dict | None, now: datetime) -> bool:
    if not quiet:
        return False
    local = now.astimezone(ZoneInfo(quiet.get("timezone", "UTC"))).time()
    start, end = time.fromisoformat(quiet["start"]), time.fromisoformat(quiet["end"])
    return start <= local < end if start <= end else (local >= start or local < end)


def deliver(connection, channels: dict, config: dict, mode: str, now: datetime,
            sleep: Callable[[float], None] = clock.sleep) -> dict:
    retry = config.get("retry") or {}
    attempts = int(retry.get("attempts", 3))
    backoff = float(retry.get("backoff_seconds", 2))
    max_total = int(retry.get("max_total_attempts", 12))
    quiet = in_quiet_hours(config.get("quiet_hours"), now)
    summary = {"sent": 0, "failed": 0, "deferred": 0, "dry_run": 0, "abandoned": 0}
    marks = ",".join("?" * len(RETRYABLE))
    rows = connection.execute(
        f"SELECT d.alert_id, d.channel, d.attempts, a.payload FROM alert_deliveries d "
        f"JOIN alerts a ON a.id = d.alert_id WHERE a.mode = ? AND d.status IN ({marks}) "
        f"ORDER BY d.alert_id, d.channel",
        (mode, *RETRYABLE),
    ).fetchall()
    for row in rows:
        payload = json.loads(row["payload"])
        channel = channels.get(row["channel"])
        status, error, used = None, None, 0
        if mode == "dry_run":
            if channel is not None and not channel.push:
                channel.send(payload["subject"], payload["text"])
            status = "dry_run"
        elif channel is None:
            status, error = "failed", f"channel {row['channel']} is not enabled in this run"
        elif quiet and channel.push:
            status = "deferred"
        else:
            for attempt in range(attempts):
                used += 1
                try:
                    channel.send(payload["subject"], payload["text"])
                    status, error = "sent", None
                    break
                except Exception as exc:  # noqa: BLE001 - any channel failure must not lose the alert
                    status, error = "failed", str(exc)
                    log.warning("alert %s via %s failed (attempt %s): %s", row["alert_id"],
                                row["channel"], attempt + 1, exc)
                    if attempt + 1 < attempts:
                        sleep(backoff * 2**attempt)
            if status == "failed" and row["attempts"] + used >= max_total:
                status = "abandoned"
        with connection:
            connection.execute(
                "UPDATE alert_deliveries SET status=?, attempts=attempts+?, last_error=?, "
                "updated_at=? WHERE alert_id=? AND channel=?",
                (status, used, error, now.isoformat(), row["alert_id"], row["channel"]),
            )
        summary[status] += 1
    return summary


# --- one pass ----------------------------------------------------------------------------

def held_tickers(path: Path | None) -> set[str]:
    if path is None:
        return set()
    from apex_mm.portfolio.holdings import read_holdings

    return {row["symbol"].upper() for row in read_holdings(Path(path), {})}


def run_pass(db: Path, config: dict, signal_settings: dict, as_of: datetime, *, dry_run: bool,
             channels: dict, holdings: Path | None = None, now: datetime | None = None,
             sleep: Callable[[float], None] = clock.sleep) -> dict:
    mode = "dry_run" if dry_run else "live"
    now = now or datetime.now(UTC)
    held = held_tickers(holdings)
    fired = []
    with insider_store.open_store(db) as connection:
        ensure_schema(connection)
        for rule in config.get("rules") or []:
            if not rule.get("enabled", True):
                continue
            if rule["type"] == "cluster_buy":
                candidates = evaluate_cluster_rule(connection, rule, signal_settings, as_of)
            elif rule["type"] == "holdings_selling":
                candidates = evaluate_selling_rule(connection, rule, held, as_of)
            else:
                raise ValueError(f"unknown alert rule type: {rule['type']}")
            for candidate in candidates:
                decision = decide(connection, mode, rule["name"], candidate)
                if decision is None:
                    continue
                subject, text = render(rule, decision, candidate)
                payload = {"subject": subject, "text": text, "rule": rule["name"],
                           "type": rule["type"], **decision,
                           "detail": candidate.get("cluster") or candidate.get("selling")}
                with connection:  # alert and its pending deliveries commit together
                    cursor = connection.execute(
                        "INSERT INTO alerts (mode, rule, issuer_cik, kind, state, payload, "
                        "created_at) VALUES (?,?,?,?,?,?,?)",
                        (mode, rule["name"], candidate["issuer_cik"], decision["kind"],
                         json.dumps({"members": candidate["members"],
                                     "crossed": candidate["crossed"]}),
                         json.dumps(payload, sort_keys=True), now.isoformat()),
                    )
                    connection.executemany(
                        "INSERT INTO alert_deliveries (alert_id, channel, status, updated_at) "
                        "VALUES (?,?,'pending',?)",
                        [(cursor.lastrowid, name, now.isoformat()) for name in sorted(channels)],
                    )
                fired.append({"id": cursor.lastrowid, "rule": rule["name"],
                              "kind": decision["kind"], "issuer_cik": candidate["issuer_cik"],
                              "subject": subject})
        deliveries = deliver(connection, channels, config, mode, now, sleep)
    return {"mode": mode, "as_of": utc_text(as_of), "fired": fired, "deliveries": deliveries}


def daemon(pass_once: Callable[[], dict], interval: float, *, max_passes: int | None = None,
           max_backoff: float = 3600, sleep: Callable[[float], None] = clock.sleep) -> int:
    """Poll forever (or `max_passes` times) with a heartbeat log and exponential backoff."""
    passes, failures = 0, 0
    while max_passes is None or passes < max_passes:
        passes += 1
        try:
            result = pass_once()
            failures = 0
            log.info("heartbeat pass=%s status=ok fired=%s deliveries=%s", passes,
                     len(result["fired"]), result["deliveries"])
            delay = interval
        except Exception as exc:  # noqa: BLE001 - the daemon logs, backs off and keeps polling
            failures += 1
            delay = min(interval * 2**failures, max_backoff)
            log.error("heartbeat pass=%s status=error backoff=%.0fs: %s: %s", passes, delay,
                      type(exc).__name__, exc)
        if max_passes is None or passes < max_passes:
            sleep(delay)
    return passes
