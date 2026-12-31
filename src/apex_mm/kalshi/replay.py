"""Would the arbitrage have filled? Detect on one capture, trade on a later one.

Each leg is an immediate-or-cancel buy at the detected limit price. Prices that moved leave
legs unfilled, and the leftover position is valued at its worst state, or at the real
outcome when results are supplied. Fills do not remove liquidity from later captures.
"""

from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from apex_mm.kalshi.arbitrage import Leg, profits
from apex_mm.kalshi.scan import detect, groups, read_capture
from apex_mm.kalshi.types import Book


def buy(book: Book, side: str, limit: Decimal, quantity: Decimal) -> tuple:
    fills = []
    for level in getattr(book, side):
        take = min(Decimal(int(level.size)), quantity)
        if level.price > limit or take < 1:
            break
        fills.append((level.price, take))
        quantity -= take
    return tuple(fills)


def realised(legs, results: dict[str, str]) -> Decimal | None:
    if any(results.get(x.ticker) not in ("yes", "no") for x in legs):
        return None
    paid = sum((x.quantity for x in legs if results[x.ticker] == x.side), Decimal(0))
    return paid - sum((x.cash for x in legs), Decimal(0))


def replay(captures: list[dict], config: dict, *, latency: float,
           results: dict[str, str] | None = None) -> dict:
    captures = sorted(captures, key=lambda c: c["taken_at"])
    times = [datetime.fromisoformat(c["taken_at"]) for c in captures]
    trades, open_groups, unfillable = [], set(), 0
    for index, capture in enumerate(captures):
        found = {(x["venue"], x["group"]): x for x in detect(capture, config)}
        due = times[index] + timedelta(seconds=latency)
        for key in found.keys() - open_groups:
            item, later = found[key], None
            wanted = {x["ticker"] for x in item["legs"]}
            for j in range(index + 1, len(captures)):
                if times[j] >= due and wanted <= captures[j]["books"].keys():
                    later = captures[j]
                    break
            if later is None:
                unfillable += 1
                continue
            space, fee = next((s, f) for _, s, _, f in groups(capture, config, item["venue"])
                              if s.name == item["group"])
            legs = []
            for leg in item["legs"]:
                fills = buy(Book.from_api(later["books"][leg["ticker"]]), leg["side"],
                            Decimal(leg["limit"]), Decimal(leg["contracts"]))
                if fills:
                    legs.append(Leg(leg["ticker"], leg["side"], fills, fee.cash(fills)))
            complete = {(x.ticker, x.side): x.quantity for x in legs} == {
                (x["ticker"], x["side"]): Decimal(x["contracts"]) for x in item["legs"]}
            actual = realised(legs, results or {}) if legs else Decimal(0)
            trades.append({
                "detected_at": capture["taken_at"], "executed_at": later["taken_at"],
                "venue": item["venue"], "group": item["group"], "all_legs_filled": complete,
                "promised": item["guaranteed_profit"],
                "worst_case": str(min(profits(space, legs)) if legs else Decimal(0)),
                "realised": None if actual is None else str(actual),
            })
        open_groups = set(found)
    trades.sort(key=lambda t: (t["detected_at"], t["venue"], t["group"]))

    def summary(rows):
        known = [Decimal(t["realised"]) for t in rows if t["realised"] is not None]
        return {"attempts": len(rows), "fully_filled": sum(t["all_legs_filled"] for t in rows),
                "promised": str(sum((Decimal(t["promised"]) for t in rows), Decimal(0))),
                "worst_case": str(sum((Decimal(t["worst_case"]) for t in rows), Decimal(0))),
                "realised": str(sum(known, Decimal(0))) if known else None,
                "settled": len(known)}

    # Venues are alternatives for the same trade, so their results are never added together.
    return {"captures": len(captures), "latency_seconds": latency,
            "no_later_capture": unfillable,
            "venues": {v: summary([t for t in trades if t["venue"] == v])
                       for v in config["venues"]},
            "trades": trades}


def load_captures(directory: Path) -> list[dict]:
    paths = sorted(Path(directory).glob("*.json"))
    if len(paths) < 2:
        raise ValueError(f"{directory}: replay needs at least two captures")
    return [read_capture(p) for p in paths]
