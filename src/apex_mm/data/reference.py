"""Point-in-time security reference: sector, exchange, shares outstanding, market cap.

Static attributes come from a CSV `ticker,sector,exchange`. Shares outstanding
come from a CSV `date,ticker,shares_outstanding` whose `date` is when the
figure became public (for SEC XBRL facts, the `filed` date, never the period
end), or from SEC company-facts JSON via `shares_from_companyfacts`. Market
cap on a day = latest public shares figure on or before that day times the
latest raw close on or before it (at most seven calendar days stale).
"""

import bisect
import csv
import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from apex_mm.data.providers.bars import BarProvider

SHARE_CONCEPTS = (("dei", "EntityCommonStockSharesOutstanding"),
                  ("us-gaap", "CommonStockSharesOutstanding"))
STALE_DAYS = 7


def shares_from_companyfacts(content: bytes, ticker: str) -> list[tuple[date, str, float]]:
    """(filed date, ticker, shares) rows from an SEC `companyfacts` JSON document.

    Uses `dei:EntityCommonStockSharesOutstanding`, falling back to
    `us-gaap:CommonStockSharesOutstanding` when the first is absent. Rows are
    dated by `filed` so a later lookup cannot see a figure before it was public.
    """
    facts = json.loads(content.decode("utf-8")).get("facts", {})
    for taxonomy, concept in SHARE_CONCEPTS:
        units = facts.get(taxonomy, {}).get(concept, {}).get("units", {}).get("shares", [])
        rows = {}
        for item in units:
            if not item.get("filed") or item.get("val") in (None, 0):
                continue
            filed = date.fromisoformat(item["filed"])
            key = (filed, item.get("end", ""))
            rows[key] = float(item["val"])
        if rows:
            latest_per_day: dict[date, tuple[str, float]] = {}
            for (filed, end), value in sorted(rows.items()):
                latest_per_day[filed] = (end, value)  # latest period end filed that day wins
            return [(d, ticker.upper(), v) for d, (_, v) in sorted(latest_per_day.items())]
    return []


@dataclass
class SecurityMaster:
    static: dict[str, dict] = field(default_factory=dict)
    shares: dict[str, list[tuple[date, float]]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)  # name -> sha256 of the input file
    _closes: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_csv(cls, securities: Path, shares: Path | None = None) -> "SecurityMaster":
        master = cls()
        with Path(securities).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"ticker", "sector", "exchange"} <= set(reader.fieldnames or []):
                raise ValueError("securities CSV requires ticker,sector,exchange")
            for row in reader:
                ticker = row["ticker"].strip().upper()
                master.static[ticker] = {"sector": row["sector"].strip() or "unknown",
                                         "exchange": row["exchange"].strip().upper()}
        master.sources["securities"] = hashlib.sha256(Path(securities).read_bytes()).hexdigest()
        if shares is not None:
            with Path(shares).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not {"date", "ticker", "shares_outstanding"} <= set(reader.fieldnames or []):
                    raise ValueError("shares CSV requires date,ticker,shares_outstanding")
                for row in reader:
                    master.add_shares(row["ticker"], date.fromisoformat(row["date"]),
                                      float(row["shares_outstanding"]))
            master.sources["shares"] = hashlib.sha256(Path(shares).read_bytes()).hexdigest()
        return master

    def add_shares(self, ticker: str, public: date, value: float) -> None:
        if not value > 0:
            raise ValueError(f"shares outstanding must be positive: {ticker} {public}")
        series = self.shares.setdefault(ticker.upper(), [])
        bisect.insort(series, (public, value))

    def sector(self, ticker: str) -> str:
        return self.static.get(ticker.upper(), {}).get("sector", "unknown")

    def exchange(self, ticker: str) -> str:
        return self.static.get(ticker.upper(), {}).get("exchange", "")

    def shares_on(self, ticker: str, day: date) -> float | None:
        series = self.shares.get(ticker.upper(), [])
        index = bisect.bisect_right(series, (day, float("inf"))) - 1
        return series[index][1] if index >= 0 else None

    def market_cap(self, ticker: str, day: date, bars: BarProvider) -> float | None:
        shares = self.shares_on(ticker, day)
        if shares is None:
            return None
        key = (id(bars), ticker.upper())
        if key not in self._closes:
            frame = bars.bars(ticker)
            self._closes[key] = None if frame is None else (list(frame.index),
                                                             frame["close"].tolist())
        series = self._closes[key]
        if series is None:
            return None
        dates, closes = series
        index = bisect.bisect_right(dates, day) - 1
        if index < 0 or (day - dates[index]) > timedelta(days=STALE_DAYS):
            return None
        return shares * float(closes[index])


def cap_band(market_cap: float | None, bands: dict[str, list[float]]) -> str:
    """Name of the first band [lo, hi) containing the cap; 'unknown' when cap is missing."""
    if market_cap is None:
        return "unknown"
    for name, (lo, hi) in bands.items():
        if lo <= market_cap < hi:
            return name
    return "other"
