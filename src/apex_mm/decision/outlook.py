"""Daily price outlook: a range for each stock, and a direction only when one is earned.

For a stock with daily log returns r_t and an exponentially weighted volatility s_t,

    log(P[t+h] / P[t]) = drift + s_t * sqrt(h) * Q

where Q is drawn from the stock's own past h-day moves, each divided by the volatility
known at the time and centred on zero. Volatility therefore reacts to recent news, and
fat tails come from the data rather than from a bell curve.

`drift` is zero unless a signal passed its real-data holdout (`apex-mm backtest`). Past
average growth is deliberately not used: over a month it is mostly noise.
"""

import csv
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from apex_mm.core.db import connect
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision.decide import close_time
from apex_mm.decision.drift import Signal, combine
from apex_mm.decision.evidence import signal_evidence

HORIZONS = (1, 5, 21)  # trading days
LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
DECAY = 0.94
WARMUP = 63
MIN_RETURNS = 252
SCHEMA = """CREATE TABLE IF NOT EXISTS outlook (
 symbol TEXT NOT NULL, last_date TEXT NOT NULL, horizon INTEGER NOT NULL,
 made_at TEXT NOT NULL, close REAL NOT NULL, volatility REAL NOT NULL, drift REAL NOT NULL,
 q10 REAL NOT NULL, q25 REAL NOT NULL, q50 REAL NOT NULL, q75 REAL NOT NULL, q90 REAL NOT NULL,
 PRIMARY KEY (symbol, last_date, horizon))"""


def ewma_volatility(returns: np.ndarray, decay: float = DECAY) -> np.ndarray:
    """out[i] is the daily volatility known after return i; out[0:WARMUP-1] is NaN."""
    out = np.full(len(returns), np.nan)
    if len(returns) < WARMUP:
        return out
    variance = float(np.mean(returns[:WARMUP] ** 2))
    out[WARMUP - 1] = math.sqrt(variance)
    for i in range(WARMUP, len(returns)):
        variance = decay * variance + (1 - decay) * returns[i] ** 2
        out[i] = math.sqrt(variance)
    return out


def standard_moves(returns: np.ndarray, vol: np.ndarray, horizon: int) -> np.ndarray:
    """Past `horizon`-day moves over the volatility known before each, centred on zero."""
    total = np.concatenate([[0.0], np.cumsum(returns)])
    starts = np.arange(WARMUP - 1, len(returns) - horizon)
    moves = total[starts + 1 + horizon] - total[starts + 1]
    known = vol[starts]
    moves = moves[known > 0] / (known[known > 0] * math.sqrt(horizon))
    return moves - np.median(moves)


def forecast(closes: np.ndarray, horizon: int, drift: float = 0.0) -> tuple[np.ndarray, float]:
    """Quantiles of log(P[t+h]/P[t]) at LEVELS, and today's daily volatility."""
    returns = np.diff(np.log(closes))
    if len(returns) < MIN_RETURNS:
        raise ValueError(f"needs {MIN_RETURNS} daily returns, has {len(returns)}")
    vol = ewma_volatility(returns)
    if not vol[-1] > 0:
        raise ValueError("price history has no recent variation")
    shape = np.quantile(standard_moves(returns, vol, horizon), LEVELS)
    return drift + vol[-1] * math.sqrt(horizon) * shape, float(vol[-1])


def _drift(symbol, as_of, config, bars_dir, evidence_db) -> float:
    """Shrunk drift over `config['horizon_days']` from validated, active signals; else zero."""
    evidence = [signal_evidence(evidence_db, name) for name in config["signals"]]
    if not any(e["status"] == "validated" for e in evidence):
        return 0.0
    from apex_mm.decision.signals import mark_active

    evidence = mark_active(evidence, symbol, as_of, bars_dir, evidence_db)
    tau = max(e["tau"] for e in evidence if e["status"] == "validated")
    return combine([Signal(e["signal"], e["mu_hat"], e["se"], e["status"], e["holdout_run_id"],
                           e["n"]) for e in evidence if e.get("active", True)], tau)[0]


def outlook(symbols: list[str], bars_dir: Path, as_of: datetime, config: dict,
            evidence_db: Path | None) -> dict:
    """Forecast every symbol from bars that had closed before `as_of`."""
    store, rows, skipped = CSVBarStore(bars_dir), [], {}
    for symbol in symbols:
        frame = store.bars(symbol)
        if frame is None:
            skipped[symbol] = "no price history"
            continue
        known = frame[[close_time(d) < as_of for d in frame.index]]
        if known.empty or (as_of.date() - known.index[-1]).days > 7:
            skipped[symbol] = "latest price is more than a week old"
            continue
        drift = _drift(symbol, as_of, config, bars_dir, evidence_db)
        close = float(known["close"].iloc[-1])
        for horizon in HORIZONS:
            share = drift * horizon / config["horizon_days"]
            try:
                logs, vol = forecast(known["adj_close"].to_numpy(float), horizon, share)
            except ValueError as exc:
                skipped[symbol] = str(exc)
                break
            low, midlow, middle, midhigh, high = (float(x) for x in np.exp(logs))
            rows.append({"symbol": symbol, "last_date": known.index[-1].isoformat(),
                         "horizon": horizon, "close": close, "volatility": vol, "drift": share,
                         "q10": low, "q25": midlow, "q50": middle, "q75": midhigh, "q90": high})
    return {"as_of": as_of.isoformat(), "forecasts": rows, "skipped": skipped}


def save(db: Path, result: dict) -> int:
    """Keep the first forecast made from each close; later reruns cannot rewrite it."""
    with connect(db) as connection:
        connection.execute(SCHEMA)
        before = connection.total_changes
        connection.executemany(
            "INSERT OR IGNORE INTO outlook VALUES (:symbol,:last_date,:horizon,:made_at,:close,"
            ":volatility,:drift,:q10,:q25,:q50,:q75,:q90)",
            [{**row, "made_at": result["as_of"]} for row in result["forecasts"]])
        return connection.total_changes - before


def score(db: Path, bars_dir: Path) -> dict:
    """How often real prices landed inside past forecast ranges, and whether direction worked."""
    with connect(db) as connection:
        connection.execute(SCHEMA)
        rows = [dict(r) for r in connection.execute("SELECT * FROM outlook")]
    store, done = CSVBarStore(bars_dir), []
    for row in rows:
        frame = store.bars(row["symbol"])
        start = date.fromisoformat(row["last_date"])
        if frame is None or start not in frame.index:
            continue
        end = frame.index.get_loc(start) + row["horizon"]
        if end >= len(frame):
            continue
        done.append({**row, "moved": float(frame["adj_close"].iloc[end]
                                           / frame["adj_close"].loc[start])})
    report = {"saved": len(rows), "finished": len(done), "horizons": {}}
    for horizon in HORIZONS:
        part = [r for r in done if r["horizon"] == horizon]
        if not part:
            continue
        calls = [r for r in part if r["drift"] and r["moved"] != 1]
        report["horizons"][str(horizon)] = {
            "forecasts": len(part), "days": len({r["last_date"] for r in part}),
            "inside_80": round(np.mean([r["q10"] <= r["moved"] <= r["q90"] for r in part]), 4),
            "inside_50": round(np.mean([r["q25"] <= r["moved"] <= r["q75"] for r in part]), 4),
            "direction_calls": len(calls),
            "direction_right": round(np.mean([(r["moved"] > 1) == (r["drift"] > 0)
                                              for r in calls]), 4) if calls else None}
    return report


def message(result: dict, horizon: int = 21, top: int = 15) -> str:
    rows = [r for r in result["forecasts"] if r["horizon"] == horizon]
    rows.sort(key=lambda r: (-abs(r["drift"]), r["symbol"]))
    lines = [f"Stock outlook, next {horizon} trading days"]
    for r in rows[:top]:
        view = f"{100 * r['drift']:+.1f}% expected" if r["drift"] else "no direction"
        lines.append(f"{r['symbol']} {r['close']:.2f}: 80% range {r['close'] * r['q10']:.2f}"
                     f" to {r['close'] * r['q90']:.2f}, {view}")
    if len(rows) > top:
        lines.append(f"and {len(rows) - top} more in the database")
    if result["skipped"]:
        lines.append(f"{len(result['skipped'])} skipped for missing or old prices")
    if not any(r["drift"] for r in rows):
        lines.append("No signal has passed testing on real data, so APEX gives no up or down call.")
    return "\n".join([*lines, "Research output. No order is placed."])


def read_watchlist(path: Path) -> list[str]:
    """Tickers from a plain list (one per line) or an iShares fund holdings CSV."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    header = next((i for i, x in enumerate(lines)
                   if x.replace('"', "").startswith("Ticker,")), None)
    if header is None:
        names = [x.split("#")[0].strip() for x in lines]
    else:
        table = csv.DictReader(lines[header:])
        names = [(r.get("Ticker") or "").strip() for r in table
                 if (r.get("Asset Class") or "Equity").strip() == "Equity"]
    names = [x.upper() for x in names if x and x != "-"]
    bad = [x for x in names if not x.replace(".", "").replace("-", "").isalnum() or len(x) > 8]
    if bad or not names:
        raise ValueError(f"{path}: not a ticker list ({bad[:3] or 'empty'})")
    return list(dict.fromkeys(names))


def now() -> datetime:
    return datetime.now(UTC)
