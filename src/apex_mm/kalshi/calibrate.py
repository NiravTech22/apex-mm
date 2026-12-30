"""Test whether prices are systematically wrong, on settled markets.

A contract trading at 5 cents should win 5% of the time. Rules are chosen on the earlier
events and judged only on later ones. Confidence intervals resample whole events, because
strikes on the same outcome settle together and are not independent observations.
"""

import csv
import itertools
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from apex_mm.kalshi.fees import FeeModel

FIELDS = ("event", "ticker", "observed_at", "closed_at", "yes_bid", "yes_ask", "result")
EDGES = (0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1)


def collect(client, series: str, horizon_hours: float, limit: int) -> tuple[list[dict], dict]:
    """Bid and ask `horizon_hours` before close for settled markets of one series.

    Markets that can close early are dropped: their close time is only known afterwards, so
    "24 hours before close" would leak the outcome.
    """
    rows, skipped = [], {"can_close_early": 0, "not_yes_no": 0, "no_quote": 0}
    for raw in client.settled_markets(series):
        if len(rows) >= limit:
            break
        if raw.get("can_close_early"):
            skipped["can_close_early"] += 1
            continue
        if raw.get("result") not in ("yes", "no"):
            skipped["not_yes_no"] += 1
            continue
        closed = datetime.fromisoformat(raw["close_time"])
        moment = int(closed.timestamp() - horizon_hours * 3600)
        candles = [c for c in client.candles(raw["ticker"], moment - 6 * 3600, moment)
                   if c["end_period_ts"] <= moment]
        last = max(candles, key=lambda c: c["end_period_ts"], default=None)
        bid = last and last["yes_bid"].get("close_dollars")
        ask = last and last["yes_ask"].get("close_dollars")
        if not bid or not ask or not 0 < Decimal(ask) < 1 or Decimal(bid) >= Decimal(ask):
            skipped["no_quote"] += 1
            continue
        rows.append({"event": raw["event_ticker"], "ticker": raw["ticker"],
                     "observed_at": last["end_period_ts"], "closed_at": raw["close_time"],
                     "yes_bid": bid, "yes_ask": ask, "result": raw["result"]})
    return rows, skipped


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(paths) -> list[dict]:
    rows = {}
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["result"] not in ("yes", "no"):
                    raise ValueError(f"{path}: result must be yes or no")
                rows[row["ticker"]] = row
    return list(rows.values())


def _interval(values, events, alpha: float, draws: int, rng) -> tuple[float, float]:
    """Percentile interval of the mean, resampling events with replacement."""
    names, index = np.unique(events, return_inverse=True)
    totals = np.bincount(index, values, len(names))
    counts = np.bincount(index, minlength=len(names))
    pick = rng.integers(0, len(names), (draws, len(names)))
    means = totals[pick].sum(1) / counts[pick].sum(1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def _trades(rows, fee: FeeModel):
    """Net profit per contract of buying each side at its ask."""
    bid = np.array([float(r["yes_bid"]) for r in rows])
    ask = np.array([float(r["yes_ask"]) for r in rows])
    won = np.array([r["result"] == "yes" for r in rows], dtype=float)

    def cost(price):
        return np.array([p + float(fee.per_contract(Decimal(str(round(p, 6))))) for p in price])

    # With no YES bid there is no NO offer to buy, so that trade is unavailable.
    no = np.where(bid > 0, 1 - won - cost(1 - bid), np.nan)
    return (bid + ask) / 2, won, {"yes": won - cost(ask), "no": no}


def calibrate(rows: list[dict], fee: FeeModel, *, train: float = 0.6, alpha: float = 0.05,
              min_events: int = 30, draws: int = 4000, seed: int = 7) -> dict:
    closes: dict[str, datetime] = {}
    for row in rows:
        stamp = datetime.fromisoformat(row["closed_at"])
        closes[row["event"]] = max(stamp, closes.get(row["event"], stamp))
    order = sorted(closes, key=lambda e: (closes[e], e))
    if len(order) < 2 * min_events:
        raise ValueError(f"{len(order)} settled events; need at least {2 * min_events}")
    early = set(order[: int(len(order) * train)])
    parts = {"train": [r for r in rows if r["event"] in early],
             "test": [r for r in rows if r["event"] not in early]}
    rng, tests = np.random.default_rng(seed), 2 * (len(EDGES) - 1)
    data = {k: (*_trades(v, fee), np.array([r["event"] for r in v])) for k, v in parts.items()}
    buckets, rules = [], []
    for low, high in itertools.pairwise(EDGES):
        mid, won, profit, events = data["train"]
        inside = (mid >= low) & (mid < high)
        count = len(set(events[inside]))
        entry = {"from": low, "to": high, "events": count, "markets": int(inside.sum())}
        buckets.append(entry)
        if count < min_events:
            continue
        ci = _interval(won[inside], events[inside], alpha, draws, rng)
        entry |= {"mean_price": round(float(mid[inside].mean()), 4),
                  "won": round(float(won[inside].mean()), 4), "won_ci": [round(x, 4) for x in ci]}
        for side in ("yes", "no"):
            usable = inside & ~np.isnan(profit[side])
            if len(set(events[usable])) < min_events:
                continue
            # Every bucket and side is a guess, so each must clear a stricter bar (Bonferroni).
            bar = _interval(profit[side][usable], events[usable], alpha / tests, draws * 5, rng)[0]
            if bar <= 0:
                continue
            mid2, _, profit2, events2 = data["test"]
            later = (mid2 >= low) & (mid2 < high) & ~np.isnan(profit2[side])
            rule = {"buy": side, "from": low, "to": high,
                    "train_net_per_contract": round(float(profit[side][usable].mean()), 4),
                    "test_events": len(set(events2[later]))}
            if rule["test_events"] >= 2:
                ci = _interval(profit2[side][later], events2[later], alpha, draws, rng)
                rule |= {"test_net_per_contract": round(float(profit2[side][later].mean()), 4),
                         "test_ci": [round(x, 4) for x in ci]}
            rule["survives"] = rule["test_events"] >= min_events and rule["test_ci"][0] > 0
            rules.append(rule)
    return {"venue": fee.venue, "events": len(order), "markets": len(rows),
            "train_events": len(early), "buckets": buckets, "rules": rules}
