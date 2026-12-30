"""Read-only client for Kalshi's public market data. It holds no credentials and only GETs."""

import logging
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime

import requests

log = logging.getLogger("apex_mm.kalshi")
BASE = "https://external-api.kalshi.com/trade-api/v2"
RETRY = {429, 500, 502, 503, 504}


class KalshiError(RuntimeError):
    pass


class KalshiClient:
    def __init__(self, max_rps: float = 8.0, retries: int = 4, session=None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if not 0 < max_rps <= 20:
            raise ValueError("max_rps must be in (0, 20]")
        self.interval, self.retries = 1 / max_rps, retries
        self.session = session or requests.Session()
        self.clock, self.sleep, self.last = clock, sleep, None

    def get(self, path: str, **params) -> dict:
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(self.retries + 1):
            if self.last is not None:
                self.sleep(max(0.0, self.last + self.interval - self.clock()))
            self.last = self.clock()
            try:
                response = self.session.get(BASE + path, params=params, timeout=20,
                                            allow_redirects=False)
                status = response.status_code
            except (requests.ConnectionError, requests.Timeout) as exc:
                status = type(exc).__name__
            if status == 200:
                return response.json()
            if (isinstance(status, str) or status in RETRY) and attempt < self.retries:
                log.warning("Kalshi %s on %s, backing off", status, path)
                self.sleep(0.5 * 2**attempt)
                continue
            raise KalshiError(f"GET {path} failed: {status}")
        raise AssertionError("unreachable")

    def pages(self, path: str, key: str, **params) -> Iterator[dict]:
        cursor = None
        while True:
            page = self.get(path, cursor=cursor, **params)
            yield from page.get(key) or ()
            following = page.get("cursor")
            if not following or following == cursor:
                return
            cursor = following

    def series(self) -> dict[str, dict]:
        keep = ("ticker", "title", "category", "categories", "fee_type", "fee_multiplier")
        return {s["ticker"]: {k: s.get(k) for k in keep}
                for s in self.get("/series").get("series") or ()}

    def open_events(self, series: str | None = None) -> Iterator[dict]:
        return self.pages("/events", "events", status="open", limit=200,
                          with_nested_markets="true", series_ticker=series)

    def markets(self, tickers: list[str]) -> list[dict]:
        found = []
        for start in range(0, len(tickers), 50):
            chunk = ",".join(tickers[start:start + 50])
            found += self.pages("/markets", "markets", tickers=chunk, limit=1000)
        return found

    def settled_markets(self, series: str) -> Iterator[dict]:
        return self.pages("/markets", "markets", series_ticker=series, status="settled",
                          limit=1000)

    def book(self, ticker: str) -> dict:
        payload = self.get(f"/markets/{ticker}/orderbook")
        return {"at": datetime.now(UTC).isoformat(), "orderbook_fp": payload["orderbook_fp"]}

    def candles(self, ticker: str, start: int, end: int, minutes: int = 60) -> list[dict]:
        payload = self.get("/markets/candlesticks", market_tickers=ticker, start_ts=start,
                           end_ts=end, period_interval=minutes)
        return next((m["candlesticks"] for m in payload.get("markets") or ()
                     if m["market_ticker"] == ticker), [])
