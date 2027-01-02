"""Daily bars (raw and dividend/split-adjusted) behind one small interface, cached locally.

Cache layout: one UTF-8 CSV per symbol, `<dir>/<SYMBOL>.csv`, columns
`date,symbol,open,close,adj_open,adj_close,volume`. Raw prices value positions
and market capitalization; adjusted prices measure returns. Dates are exchange
trading days. Nothing is forward-filled: a missing day is simply absent.

`AlpacaDailyBars` is the only network adapter. It needs `APCA_API_KEY_ID` and
`APCA_API_SECRET_KEY` from the environment, reads market data only, and writes
the merged raw/adjusted series into the cache. Tests use a fake session.
"""

import csv
import hashlib
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

import pandas as pd

COLUMNS = ("date", "symbol", "open", "close", "adj_open", "adj_close", "volume")
ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"


class BarsError(RuntimeError):
    pass


class BarProvider(Protocol):
    def bars(self, symbol: str) -> pd.DataFrame | None:
        """Bars indexed by `date` (datetime.date), or None when the symbol has no data."""


def _validate(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise BarsError(f"{source}: missing columns {sorted(missing)}")
    frame = frame.loc[:, list(COLUMNS)].copy()
    frame["date"] = [date.fromisoformat(str(d)) for d in frame["date"]]
    for column in ("open", "close", "adj_open", "adj_close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    prices = frame[["open", "close", "adj_open", "adj_close"]]
    if (prices <= 0).any().any() or not prices.map(pd.notna).all().all():
        raise BarsError(f"{source}: prices must be finite and positive")
    if frame["date"].duplicated().any():
        raise BarsError(f"{source}: duplicate dates")
    return frame.sort_values("date").set_index("date")


class CSVBarStore:
    """Per-symbol CSV cache; also a `BarProvider`."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._cache: dict[str, pd.DataFrame | None] = {}

    def path(self, symbol: str) -> Path:
        return self.directory / f"{symbol.upper()}.csv"

    def bars(self, symbol: str) -> pd.DataFrame | None:
        symbol = symbol.upper()
        if symbol not in self._cache:
            path = self.path(symbol)
            if not path.exists():
                self._cache[symbol] = None
            else:
                frame = pd.read_csv(path, dtype={"date": str, "symbol": str}, encoding="utf-8")
                self._cache[symbol] = _validate(frame, path.name)
        return self._cache[symbol]

    def symbols(self) -> list[str]:
        return sorted(p.stem for p in self.directory.glob("*.csv"))

    def write(self, symbol: str, frame: pd.DataFrame) -> Path:
        frame = _validate(frame.reset_index() if "date" not in frame.columns else frame, symbol)
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(symbol)
        out = frame.reset_index()
        out["date"] = [d.isoformat() for d in out["date"]]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            for row in out.itertuples(index=False):
                writer.writerow([row.date, symbol.upper(), *(repr(float(getattr(row, c)))
                                 for c in COLUMNS[2:]) ])
        self._cache.pop(symbol.upper(), None)
        return path

    def content_hash(self) -> str:
        """SHA-256 over file names and bytes, in name order: the snapshot identity."""
        digest = hashlib.sha256()
        for path in sorted(self.directory.glob("*.csv")):
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
        return digest.hexdigest()


@dataclass
class AlpacaDailyBars:
    """Fetch daily bars from Alpaca market data (read-only) into a `CSVBarStore`."""

    store: CSVBarStore
    feed: str = "iex"
    session: object = None

    def _credentials(self) -> tuple[str, str]:
        key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise BarsError("set APCA_API_KEY_ID and APCA_API_SECRET_KEY to fetch Alpaca bars")
        return key, secret

    def _get(self, symbol: str, start: date, end: date, adjustment: str) -> list[dict]:
        import requests

        key, secret = self._credentials()
        http = self.session or requests.Session()
        params = {"symbols": symbol, "timeframe": "1Day", "start": start.isoformat(),
                  "end": end.isoformat(), "adjustment": adjustment, "feed": self.feed,
                  "limit": 10000}
        bars: list[dict] = []
        while True:
            response = http.get(ALPACA_BARS_URL, params=params, timeout=30,
                                allow_redirects=False,
                                headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
            if response.status_code != 200:
                raise BarsError(f"Alpaca bars returned HTTP {response.status_code} for {symbol}")
            body = response.json()
            bars += (body.get("bars") or {}).get(symbol, [])
            token = body.get("next_page_token")
            if not token:
                return bars
            params = {**params, "page_token": token}

    def fetch(self, symbol: str, start: date, end: date) -> Path:
        symbol = symbol.upper()
        raw = {b["t"][:10]: b for b in self._get(symbol, start, end, "raw")}
        adjusted = {b["t"][:10]: b for b in self._get(symbol, start, end, "all")}
        days = sorted(set(raw) & set(adjusted))
        if not days:
            raise BarsError(f"Alpaca returned no daily bars for {symbol}")
        frame = pd.DataFrame([
            {"date": d, "symbol": symbol, "open": raw[d]["o"], "close": raw[d]["c"],
             "adj_open": adjusted[d]["o"], "adj_close": adjusted[d]["c"], "volume": raw[d]["v"]}
            for d in days
        ])
        return self.store.write(symbol, frame)
