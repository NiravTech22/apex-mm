"""Paper decisions for daily signals, ticket alerts, and comparison with hand-entered fills.

`run_pass` writes one ticket per symbol, logs a price prediction for the decision horizon,
settles older predictions whose horizon has passed, and alerts on new non-WAIT tickets.
Everything here can be personal, so it lives in the private registry.
"""

import json
import math
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from apex_mm.accounts.files import read_csv
from apex_mm.accounts.midpoint import analyze, totals
from apex_mm.alerts.engine import deliver, ensure_schema
from apex_mm.analytics.evidence import interval_coverage
from apex_mm.core.db import connect
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision.decide import close_time, decide, gather, utc_time
from apex_mm.signals.form4_parser import EASTERN

RULE = "decision-ticket"
SCHEMA = """
CREATE TABLE IF NOT EXISTS ticket_predictions (
 symbol TEXT NOT NULL, day TEXT NOT NULL, run_id TEXT NOT NULL, as_of TEXT NOT NULL,
 logged_at TEXT NOT NULL, horizon_days INTEGER NOT NULL, prediction TEXT NOT NULL,
 synthetic INTEGER NOT NULL, outcome REAL, outcome_day TEXT, settled_at TEXT,
 PRIMARY KEY (symbol, day)
);
"""
Z50, Z90 = 0.6744897501960817, 1.6448536269514722


def log_prediction(db: Path, run_id: str, ticket: dict, now: datetime) -> bool:
    """One prediction per symbol and New York day; a restart cannot add a second."""
    sd, bid, ask = (ticket["expected"]["price_sd_bps"], ticket["price"]["bid"],
                    ticket["price"]["ask"])
    if sd is None or bid is None:
        return False
    mid, sd = (bid + ask) / 2, sd / 1e4
    center = math.log(mid) + ticket["expected"]["drift_bps"] / 1e4 - sd * sd / 2
    prediction = {"mid": mid, "option": ticket["expected"]["option"],
                  "p_fill": ticket["fill"]["probability"], "action": ticket["action"],
                  **{f"{side}{level}": math.exp(center + sign * z * sd)
                     for level, z in ((50, Z50), (90, Z90))
                     for side, sign in (("lo", -1), ("hi", 1))}}
    with connect(db) as c:
        c.executescript(SCHEMA)
        return c.execute(
            "INSERT OR IGNORE INTO ticket_predictions VALUES (?,?,?,?,?,?,?,?,NULL,NULL,NULL)",
            (ticket["symbol"], utc_time(ticket["as_of"]).astimezone(EASTERN).date().isoformat(),
             run_id, ticket["as_of"], now.isoformat(), ticket["expected"]["horizon_days"],
             json.dumps(prediction, sort_keys=True), int(ticket["synthetic"]))).rowcount == 1


def settle(db: Path, bars_dir: Path, now: datetime) -> int:
    """Outcome = close `horizon` trading days after the decision, in decision-day price units."""
    store, count = CSVBarStore(bars_dir), 0
    with connect(db) as c:
        c.executescript(SCHEMA)
        rows = c.execute("SELECT * FROM ticket_predictions WHERE outcome IS NULL").fetchall()
        for row in rows:
            frame = store.bars(row["symbol"])
            if frame is None:
                continue
            as_of = utc_time(row["as_of"])
            known = [d for d in frame.index if close_time(d) < as_of]
            later = [d for d in frame.index if as_of <= close_time(d) < now]
            if not known or len(later) < row["horizon_days"]:
                continue
            base, day = known[-1], later[row["horizon_days"] - 1]
            # Adjusted ratio, so a split or dividend inside the horizon is not a price move.
            outcome = (frame.loc[day, "adj_close"] / frame.loc[base, "adj_close"]
                       * frame.loc[base, "close"])
            if datetime.fromisoformat(row["logged_at"]) >= close_time(day):
                continue  # logged too late to count as a prediction
            c.execute("UPDATE ticket_predictions SET outcome=?, outcome_day=?, settled_at=? "
                      "WHERE symbol=? AND day=?", (float(outcome), day.isoformat(),
                                                   now.isoformat(), row["symbol"], row["day"]))
            count += 1
    return count


def calibration(db: Path) -> dict:
    with connect(db) as c:
        c.executescript(SCHEMA)
        rows = c.execute("SELECT * FROM ticket_predictions").fetchall()
    done = [(json.loads(r["prediction"]), r["outcome"]) for r in rows if r["outcome"] is not None]
    return {"predictions": len(rows), "settled": len(done), "coverage": {
        level: interval_coverage([p[f"lo{level}"] for p, _ in done],
                                 [p[f"hi{level}"] for p, _ in done], [y for _, y in done])
        for level in ("50", "90")}}


def queue_alert(connection, ticket: dict, run_id: str, channels: dict, now: datetime,
                mode: str = "live") -> bool:
    """Queue a message when the action for a symbol changes to something other than WAIT.

    The message leaves out size and account values, because channels leave this computer.
    """
    ensure_schema(connection)
    last = connection.execute("SELECT state FROM alerts WHERE mode=? AND rule=? AND issuer_cik=? "
                              "ORDER BY id DESC LIMIT 1", (mode, RULE, ticket["symbol"])).fetchone()
    previous = json.loads(last["state"])["action"] if last else "WAIT"
    if ticket["action"] == previous:
        return False
    price = ticket["price"]
    where = (f"limit {price['limit']:.2f} until {price['expiry']}" if price["limit"] else
             f"bid {price['bid']} / ask {price['ask']}")
    label = "SYNTHETIC " if ticket["synthetic"] else ""
    subject = f"[APEX {label}ticket] {ticket['action']} {ticket['symbol']}"
    text = (f"{subject}\n{where}; quote {price['quoted_at']}\n{ticket['reason']}\n"
            f"Size and account details are only in the private ticket {run_id[:12]}.\n"
            f"{ticket['note']}\n")
    waiting = ticket["action"] == "WAIT"  # remembered so a later signal alerts again
    number = connection.execute(
        "INSERT INTO alerts (mode, rule, issuer_cik, kind, state, payload, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (mode, RULE, ticket["symbol"], "reset" if waiting else "new",
         json.dumps({"action": ticket["action"]}),
         json.dumps({"subject": subject, "text": text}), now.isoformat())).lastrowid
    if not waiting:
        connection.executemany(
            "INSERT INTO alert_deliveries (alert_id, channel, status, updated_at) "
            "VALUES (?,?,'pending',?)", [(number, n, now.isoformat()) for n in sorted(channels)])
    return not waiting


def run_pass(db: Path, symbols: list[str], config: dict, quote_of, bars_dir: Path,
             account: Path | None, evidence_db: Path, channels: dict, alert_config: dict, *,
             now: datetime | None = None, synthetic: bool = False) -> dict:
    db, out = Path(db), []
    clock = (lambda: now) if now else (lambda: datetime.now(UTC))
    settled = settle(db, bars_dir, clock())
    for symbol in symbols:
        moment = clock()
        quote = quote_of(symbol, moment)
        moment = clock()  # the decision is made after the quote arrived
        result = decide(db, gather(symbol, moment, config, quote, bars_dir, account, evidence_db,
                                   synthetic))
        ticket = result["ticket"]
        logged = log_prediction(db, result["run_id"], ticket, clock())
        with connect(db) as c:
            alerted = queue_alert(c, ticket, result["run_id"], channels, clock())
        out.append({"symbol": ticket["symbol"], "action": ticket["action"],
                    "reason": ticket["reason"], "run_id": result["run_id"],
                    "prediction_logged": logged, "alerted": alerted})
    with connect(db) as c:
        ensure_schema(c)
        c.commit()
        deliveries = deliver(c, channels, alert_config, "live", clock())
    return {"tickets": out, "settled": settled, "deliveries": deliveries,
            "calibration": calibration(db)}


def reconcile(db: Path, fills: Path, quotes: Path | None, max_age_ms: int = 60_000) -> dict:
    """Actual fills against the last ticket before them, and against the midpoint.

    Without a quote file the ticket's own quote is the benchmark, so a fill long after its
    ticket is reported as having a stale quote rather than being compared anyway.
    """
    executions = read_csv(Path(fills).read_bytes())
    with connect(db) as c:
        runs = c.execute("SELECT id, config, artifacts FROM runs WHERE kind='decision.ticket' AND "
                         "status='complete' ORDER BY created_at").fetchall()
    tickets = []
    for run in runs:
        name = json.loads(run["artifacts"])[0]
        path = Path(name) if Path(name).is_absolute() else Path(db).parent / name
        if path.exists():
            tickets.append(json.loads(path.read_text(encoding="utf-8")))
    if quotes is not None:
        benchmark = read_csv(Path(quotes).read_bytes(), quotes=True)
    else:
        listing = {f["symbol"]: (f["listing"], f["currency"]) for f in executions}
        benchmark = [{"symbol": t["symbol"], "listing": listing[t["symbol"]][0],
                      "currency": listing[t["symbol"]][1], "quoted_at": t["price"]["quoted_at"],
                      "bid": t["price"]["bid"], "ask": t["price"]["ask"], "feed": "ticket"}
                     for t in tickets if t["symbol"] in listing and t["price"]["quoted_at"]]
    measured = analyze(executions, benchmark, max_age_ms)
    rows = []
    for fill in measured:
        side = str(fill["side"]).strip().lower()
        prior = [t for t in tickets if t["symbol"] == str(fill["symbol"]).upper()
                 and utc_time(t["as_of"]) < utc_time(fill["executed_at"])]
        ticket = prior[-1] if prior else None
        row = {"id": fill["id"], "symbol": fill["symbol"], "side": side,
               "status": fill["status"], "ticket": ticket["run_id"] if ticket else None,
               "ticket_action": ticket["action"] if ticket else None,
               "followed_ticket": bool(ticket and side.upper() in ticket["action"])}
        if fill["status"] == "matched":
            half = Decimal(10000) * (fill["ask"] - fill["bid"]) / 2 / fill["midpoint"]
            row |= {"cost_bps": float(fill["cost_bps"]), "half_spread_bps": float(half),
                    "slippage_bps": float(fill["cost_bps"] - half)}
            assumed = (ticket or {}).get("costs", {}).get(
                "entry_slippage" if side == "buy" else "slippage")
            if assumed is not None:
                row["assumed_slippage_bps"] = assumed
        rows.append(row)
    return {"fills": rows, "matched": sum(r["status"] == "matched" for r in rows),
            "unfollowed": sum(not r["followed_ticket"] for r in rows),
            "totals": [{k: str(v) if isinstance(v, Decimal) else v for k, v in t.items()}
                       for t in totals(measured)]}
