"""Validated holdings snapshots and exact decimal CAD/USD valuation."""

import csv
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from apex_mm.data.providers.prices import PriceProvider

FIELDS = {"symbol", "quantity", "cost_basis", "currency", "account_type"}
ACCOUNTS = {"taxable", "TFSA", "RRSP", "FHSA", "RESP", "RRIF", "LIRA", "other"}


def read_holdings(path: Path, mapping: dict | None = None) -> list[dict]:
    mapping = mapping or {}
    if set(mapping) - FIELDS:
        raise ValueError("mapping keys must be canonical holdings columns")
    holdings = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {mapping.get(name, name) for name in FIELDS} <= set(reader.fieldnames or []):
            raise ValueError("holdings require symbol,quantity,cost_basis,currency,account_type")
        for line, raw in enumerate(reader, 2):
            row = {name: raw[mapping.get(name, name)].strip() for name in FIELDS}
            row["symbol"] = row["symbol"].upper()
            row["currency"] = row["currency"].upper()
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,19}", row["symbol"]):
                raise ValueError(f"line {line}: invalid symbol")
            if row["currency"] not in {"CAD", "USD"} or row["account_type"] not in ACCOUNTS:
                raise ValueError(f"line {line}: unsupported currency or account_type")
            for name in ("quantity", "cost_basis"):
                amount = Decimal(row[name])
                if not amount.is_finite() or amount < 0:
                    raise ValueError(f"line {line}: {name} must be finite and nonnegative")
                row[name] = str(amount)
            holdings.append(row)
    if not holdings:
        raise ValueError("holdings CSV is empty")
    return holdings


def value_holdings(
    holdings: list[dict],
    prices: PriceProvider,
    fx: PriceProvider,
    as_of: date,
    base_currency: str = "CAD",
) -> dict:
    if base_currency not in {"CAD", "USD"}:
        raise ValueError("base_currency must be CAD or USD")
    positions = []
    total = Decimal(0)
    for row in holdings:
        price = prices.price(row["symbol"], row["currency"], as_of)
        rate = (
            Decimal(1)
            if row["currency"] == base_currency
            else fx.price(row["currency"] + base_currency, base_currency, as_of)
        )
        value = Decimal(row["quantity"]) * price * rate
        total += value
        positions.append({**row, "price": str(price), "fx": str(rate), "value": str(value)})
    return {
        "base_currency": base_currency,
        "as_of": as_of.isoformat(),
        "value": str(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "positions": positions,
    }
