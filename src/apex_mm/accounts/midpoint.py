"""Historical execution-price comparisons in the security's trading currency."""

from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal, InvalidOperation

import pandas as pd

FILL_FIELDS = ("id", "symbol", "listing", "currency", "side", "quantity", "price", "executed_at")
QUOTE_FIELDS = ("symbol", "listing", "currency", "quoted_at", "bid", "ask", "feed")


def decimal(value) -> Decimal:
    try:
        n = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid number") from None
    if not n.is_finite() or n <= 0:
        raise ValueError("expected a positive finite number")
    return n


def timestamp(value) -> pd.Timestamp:
    try:
        t = pd.Timestamp(value)
        if pd.isna(t) or t.tzinfo is None:
            raise ValueError
        return t.tz_convert("UTC").as_unit("ns")
    except (ValueError, TypeError, OverflowError):
        raise ValueError("timestamp needs a date, time and UTC offset") from None


def instrument(row) -> tuple[str, str, str]:
    fields = tuple(str(row.get(k) or "").strip().upper() for k in ("symbol", "listing", "currency"))
    if not all(fields):
        raise ValueError("missing symbol, listing or currency")
    return fields


def analyze(
    fills: list[dict],
    quotes: list[dict],
    max_age_ms: int = 1000,
    *,
    whole_second_quotes: bool = False,
) -> list[dict]:
    if max_age_ms <= 0:
        raise ValueError("quote age limit must be positive")
    books = defaultdict(dict)
    feeds = set()
    for q in quotes:
        key = instrument(q)
        time = timestamp(q["quoted_at"])
        feed = str(q["feed"] or "").strip()
        if not feed:
            raise ValueError("quote feed is required")
        feeds.add(feed)
        try:
            pair = decimal(q["bid"]), decimal(q["ask"])
        except ValueError:
            pair = None
        levels = books[key]
        # An invalid update supersedes the prior book. Equal-time conflicts have unknown order.
        levels[time] = pair if time not in levels or levels[time] == pair else None
    if len(feeds) > 1:
        raise ValueError("select a single benchmark feed per analysis")
    times = {key: sorted(levels) for key, levels in books.items()}
    seen = set()
    results = []
    for fill in fills:
        row = dict(fill)
        results.append(row)
        identity = str(row["id"] or "").strip()
        if not identity or identity in seen:
            raise ValueError("execution IDs must be present and unique within the selected account")
        seen.add(identity)
        try:
            if row.get("issue"):
                raise ValueError(row["issue"])
            key = instrument(row)
            executed = timestamp(row["executed_at"])
            size, price = decimal(row["quantity"]), decimal(row["price"])
            side = str(row["side"]).strip().lower()
            if side not in ("buy", "sell"):
                raise ValueError("unsupported side")
            series = times.get(key, [])
            cutoff = executed.floor("s") if whole_second_quotes else executed
            i = bisect_left(series, cutoff) - 1
            if i < 0:
                raise ValueError("no earlier quote for this listing and currency")
            time = series[i]
            age = (executed - time).value / 1e6
            row.update(quoted_at=time.isoformat(), age_ms=age, feed=next(iter(feeds)))
            if age > max_age_ms:
                raise ValueError("stale quote")
            pair = books[key][time]
            if not pair or pair[0] > pair[1]:
                raise ValueError("invalid or ambiguous quote")
            bid, ask = pair
            mid = (bid + ask) / 2
            cost = (price - mid) * (1 if side == "buy" else -1)
            row.update(
                currency=key[2],
                bid=bid,
                ask=ask,
                midpoint=mid,
                gross_cost=cost * size,
                mid_notional=mid * size,
                cost_bps=10000 * cost / mid,
                status="matched",
            )
        except ValueError as exc:
            row["status"] = str(exc)
    return results


def totals(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "matched":
            groups[(r["currency"], r.get("basis", "fill"))].append(r)
    result = []
    for (ccy, basis), matched in sorted(groups.items()):
        cost = sum(r["gross_cost"] for r in matched)
        result.append(
            {
                "currency": ccy,
                "basis": basis,
                "matched": len(matched),
                "gross_cost": cost,
                "weighted_cost_bps": 10000 * cost / sum(r["mid_notional"] for r in matched),
            }
        )
    return result
