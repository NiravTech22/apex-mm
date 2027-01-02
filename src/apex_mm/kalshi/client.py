"""Read-only client for Kalshi's public market data. It holds no credentials and only GETs.

Limits follow https://docs.kalshi.com/getting_started/rate_limits (checked 2026-12-31): the
Basic tier reads 200 tokens a second at 10 per request, and holds 3 seconds of budget. The
page does not cover requests without a key, so the default pace is 40% of Basic. A 429 carries
no Retry-After header, so retries back off exponentially with jitter.
"""

import logging
import random
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import requests

log = logging.getLogger("apex_mm.kalshi")
BASE = "https://external-api.kalshi.com/trade-api/v2"
RETRY = {429, 500, 502, 503, 504}
BATCH = 50  # billed per market, and a whole batch must fit in the 60-request bucket
EASTERN = ZoneInfo("America/New_York")


class KalshiError(RuntimeError):
    def __init__(self, message: str, status: int | str | None = None):
        super().__init__(message)
        self.status = status


def in_maintenance(now: datetime) -> bool:
    """Kalshi pauses trading every Thursday from 3 to 5 AM Eastern, so quotes go stale."""
    local = now.astimezone(EASTERN)
    return local.weekday() == 3 and 3 <= local.hour < 5


class KalshiClient:
    def __init__(self, max_rps: float = 8.0, retries: int = 4, session=None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if not 0 < max_rps <= 20:
            raise ValueError("max_rps must be in (0, 20]")
        self.interval, self.retries = 1 / max_rps, retries
        self.session = session or requests.Session()
        self.clock, self.sleep, self.ready = clock, sleep, None
        self.batching = True

    def get(self, path: str, cost: int = 1, **params) -> dict:
        """GET with pacing. `cost` is how many ordinary requests this one is billed as."""
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(self.retries + 1):
            if self.ready is not None:
                self.sleep(max(0.0, self.ready - self.clock()))
            self.ready = self.clock() + cost * self.interval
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
                self.sleep(0.5 * 2**attempt * random.uniform(1, 1.5))
                continue
            raise KalshiError(f"GET {path} failed: {status}", status)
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

    def books(self, tickers: list[str]) -> dict[str, dict]:
        """Many books at once, so related prices share a moment. Falls back to one by one.

        The batch endpoint documents a 401, so it may need a key that this client never has.
        """
        found = {}
        for start in range(0, len(tickers), BATCH):
            chunk = tickers[start:start + BATCH]
            if self.batching:
                try:
                    payload = self.get("/markets/orderbooks", cost=len(chunk), tickers=chunk)
                except KalshiError as exc:
                    if exc.status not in (400, 401, 403, 404):
                        raise
                    log.warning("Batch order books unavailable (%s); reading singly", exc.status)
                    self.batching = False
                else:
                    at = datetime.now(UTC).isoformat()
                    found |= {b["ticker"]: {"at": at, "orderbook_fp": b["orderbook_fp"]}
                              for b in payload["orderbooks"]}
            for ticker in chunk:
                if ticker not in found:
                    found[ticker] = self.book(ticker)
        return found

    def candles(self, ticker: str, start: int, end: int, minutes: int = 60) -> list[dict]:
        payload = self.get("/markets/candlesticks", market_tickers=ticker, start_ts=start,
                           end_ts=end, period_interval=minutes)
        return next((m["candlesticks"] for m in payload.get("markets") or ()
                     if m["market_ticker"] == ticker), [])
