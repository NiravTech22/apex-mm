"""Additive cluster score with an exact term-by-term decomposition.

Each term is a weight times a saturating fraction in [0, 1] (liquidity is a
non-positive penalty). Terms are quantized first and the total is their exact
decimal sum, so the decomposition always adds up to the reported score.
"""

import csv
import math
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

TERMS = ("breadth", "seniority", "dollar_size", "relative_size", "opportunistic_share",
         "liquidity")


def _q(value: float | Decimal, precision: Decimal) -> Decimal:
    return Decimal(str(value)).quantize(precision, rounding=ROUND_HALF_UP)


def role_weight(member_roles: list[str], weights: dict) -> float:
    return max(float(weights.get(role, weights.get("other", 0))) for role in member_roles)


def score_cluster(members: list[dict], total_value: Decimal, settings: dict,
                  liquidity_usd: Decimal | None) -> dict:
    """`members` need `roles`, `relative_size` (or None) and `classification`."""
    precision = Decimal(str(settings.get("precision", "0.0001")))
    w = {k: float(v) for k, v in settings["weights"].items()}
    n = len(members)
    seniority = sum(role_weight(m["roles"], settings["role_weights"]) for m in members)
    known = [m["relative_size"] for m in members if m["relative_size"] is not None]
    cap = float(settings["relative_cap"])
    relative = (sum(min(float(r), cap) for r in known) / len(known) / cap) if known else 0.0
    opportunistic = sum(m["classification"]["status"] == "opportunistic" for m in members)
    dollar_cap = float(settings["dollar_cap"])
    fractions = {
        "breadth": min(n, settings["breadth_cap"]) / settings["breadth_cap"],
        "seniority": min(seniority, settings["seniority_cap"]) / settings["seniority_cap"],
        "dollar_size": min(math.log10(1 + float(total_value)) / math.log10(1 + dollar_cap), 1.0),
        "relative_size": relative,
        "opportunistic_share": opportunistic / n if n else 0.0,
    }
    terms = {name: _q(w[name] * fraction, precision) for name, fraction in fractions.items()}
    floor = Decimal(str(settings["liquidity_floor_usd"]))
    below = liquidity_usd is not None and liquidity_usd < floor
    terms["liquidity"] = _q(-w["liquidity"] if below else 0, precision)
    flags = []
    if liquidity_usd is None:
        flags.append("liquidity unknown: no average daily dollar volume supplied")
    elif below:
        flags.append(f"below liquidity floor {floor}")
    if len(known) < n:
        flags.append(f"relative size unknown for {n - len(known)} member(s)")
    return {
        "total": str(sum(terms.values(), Decimal(0))),
        "terms": {k: str(terms[k]) for k in TERMS},
        "inputs": {
            "insiders": n,
            "summed_role_weight": round(seniority, 6),
            "total_value": str(total_value),
            "mean_capped_relative_size": round(relative * cap, 6),
            "opportunistic_members": opportunistic,
            "liquidity_usd": None if liquidity_usd is None else str(liquidity_usd),
        },
        "flags": flags,
    }


def load_liquidity(path: Path | None, as_of: date) -> dict[str, Decimal]:
    """Point-in-time average daily dollar volume: CSV `date,ticker,adv_usd`, latest <= as_of."""
    if path is None:
        return {}
    latest: dict[str, tuple[date, Decimal]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"date", "ticker", "adv_usd"} <= set(reader.fieldnames or []):
            raise ValueError("liquidity CSV requires date,ticker,adv_usd columns")
        for row in reader:
            day = date.fromisoformat(row["date"])
            if day > as_of:
                continue
            ticker = row["ticker"].strip().upper()
            if ticker not in latest or day > latest[ticker][0]:
                latest[ticker] = (day, Decimal(row["adv_usd"]))
    return {ticker: value for ticker, (_, value) in latest.items()}
