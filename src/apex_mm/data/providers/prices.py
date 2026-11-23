"""Offline prices: no forward fill across a future observation."""

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Protocol


class PriceProvider(Protocol):
    def price(self, symbol: str, currency: str, as_of: date) -> Decimal: ...


class CSVPriceProvider:
    """Raw closing prices for valuation, not dividend-adjusted returns."""

    def __init__(self, path: Path):
        self.rows: dict[tuple[str, str, date], Decimal] = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"date", "symbol", "currency", "close"} <= set(reader.fieldnames or []):
                raise ValueError("prices require date,symbol,currency,close columns")
            for row in reader:
                key = (
                    row["symbol"].strip().upper(),
                    row["currency"].strip().upper(),
                    date.fromisoformat(row["date"]),
                )
                value = Decimal(row["close"])
                if not value.is_finite() or value <= 0 or key in self.rows:
                    raise ValueError("prices must be unique, finite, and positive")
                self.rows[key] = value

    def price(self, symbol: str, currency: str, as_of: date) -> Decimal:
        observations = [
            (day, value)
            for (name, unit, day), value in self.rows.items()
            if name == symbol and unit == currency and day <= as_of
        ]
        if not observations:
            raise ValueError(f"no price available on or before {as_of}: {symbol}/{currency}")
        day, value = max(observations)
        if (as_of - day).days > 7:
            raise ValueError(f"stale price for {symbol}: {day}")
        return value


class CachedPriceProvider:
    """Per-provider cache; instantiate a new cache for each immutable data snapshot."""

    def __init__(self, provider: PriceProvider):
        self.provider = provider
        self.cache: dict[tuple[str, str, date], Decimal] = {}

    def price(self, symbol: str, currency: str, as_of: date) -> Decimal:
        key = symbol, currency, as_of
        if key not in self.cache:
            self.cache[key] = self.provider.price(*key)
        return self.cache[key]
