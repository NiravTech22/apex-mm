"""Record Kraken's public WebSocket v2 book and trade channels. No account, no key, no orders.

Every book message is checksum-verified on arrival. A bad checksum, a silent connection,
a skipped trade id or a disconnect writes a `gap` row, and the book is rebuilt from a new
snapshot. Heartbeats arrive about once a second, so silence for `timeout` seconds means
the connection is dead.

Raw recordings are for private local research: Kraken's terms do not address storing public
market data explicitly (docs/DECISIONS.md), so nothing recorded is committed or shared.
"""

import asyncio
import json
import random
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from apex_mm.market.book import ChecksumError, LevelBook
from apex_mm.market.store import Writer

URL = "wss://ws.kraken.com/v2"
VENUE = "kraken"
DEPTH = 100


def exchange_ns(text: str) -> int:
    """RFC3339 with up to nanosecond digits, exactly."""
    head, _, fraction = text.removesuffix("Z").partition(".")
    seconds = int(datetime.fromisoformat(head).replace(tzinfo=UTC).timestamp())
    return seconds * 10**9 + int((fraction + "0" * 9)[:9])


def parse(text: str) -> dict:
    return json.loads(text, parse_float=Decimal, parse_int=Decimal)


class Recorder:
    """Protocol state machine: feed it messages, it verifies and stores them."""

    def __init__(self, root: Path, pair: str, session: str, flush_rows: int = 50000,
                 synthetic: bool = False, listener=None):
        self.listener = listener  # called with every stored row, after it is stored
        self.root, self.pair, self.session = Path(root), pair, session
        self.flush_rows, self.synthetic = flush_rows, synthetic
        self.writer: Writer | None = None
        self.book: LevelBook | None = None
        self.last_trade: int | None = None
        self.counts = {"book_messages": 0, "trades": 0, "gaps": 0, "checksum_failures": 0,
                       "snapshots": 0}

    def instrument(self, pairs: list[dict], now: int) -> bool:
        for item in pairs:
            if item["symbol"] == self.pair and self.writer is None:
                decimals = int(item.get("ws_display_price_precision", item["price_precision"]))
                self.price_decimals, self.qty_decimals = decimals, int(item["qty_precision"])
                self.writer = Writer(self.root, VENUE, self.pair, self.session, {
                    "price_decimals": decimals, "qty_decimals": self.qty_decimals,
                    "tick": str(item["price_increment"]), "depth": DEPTH, "started_ns": now,
                    "synthetic": self.synthetic}, self.flush_rows, self.listener)
        return self.writer is not None

    def _units(self, value: Decimal, decimals: int) -> int:
        scaled = value.scaleb(decimals)
        if scaled != int(scaled):
            raise ValueError("value has more digits than the instrument allows")
        return int(scaled)

    def _fixed(self, levels) -> list[tuple[Decimal, Decimal]]:
        """Levels with the instrument's digits, as the checksum requires."""
        price, qty = Decimal(1).scaleb(-self.price_decimals), Decimal(1).scaleb(-self.qty_decimals)
        return [(x["price"].quantize(price), x["qty"].quantize(qty)) for x in levels]

    def gap(self, reason: str, now: int) -> None:
        self.book = None
        if self.writer is not None:
            self.writer.add("gap", now, note=reason)
            self.counts["gaps"] += 1

    def message(self, message: dict, now: int) -> str | None:
        """Handle one message; returns "resync" when the book must be requested again."""
        channel = message.get("channel")
        if channel == "instrument":
            self.instrument(message["data"].get("pairs", []), now)
        elif channel == "book" and self.writer is not None:
            return self._book(message, now)
        elif channel == "trade" and self.writer is not None:
            for t in sorted(message["data"], key=lambda t: int(t["trade_id"])):
                if t["symbol"] == self.pair:
                    self._trade(t, message["type"], now)
            self.writer.maybe_flush()
        return None

    def _book(self, message: dict, now: int) -> str | None:
        data = message["data"][0]
        if data["symbol"] != self.pair:
            return None
        bids, asks = self._fixed(data["bids"]), self._fixed(data["asks"])
        if message["type"] == "snapshot":
            self.book = LevelBook(DEPTH)
            self.book.load(bids, asks)
            self.counts["snapshots"] += 1
        elif self.book is None:
            return None  # waiting for a fresh snapshot
        else:
            self.book.apply(bids, asks)
        try:
            self.book.verify(int(data["checksum"]))
        except ChecksumError as exc:
            self.counts["checksum_failures"] += 1
            self.gap(str(exc), now)
            return "resync"
        stamp = exchange_ns(data["timestamp"]) if data.get("timestamp") else None
        if message["type"] == "snapshot":
            self.writer.add("snapshot", now, stamp)
        for kind, levels in (("bid", bids), ("ask", asks)):
            for price, qty in levels:
                self.writer.add(kind, now, stamp, self._units(price, self.price_decimals),
                                self._units(qty, self.qty_decimals))
        self.writer.add("check", now, stamp, ref=int(data["checksum"]))
        self.counts["book_messages"] += 1
        self.writer.maybe_flush()
        return None

    def _trade(self, trade: dict, kind: str, now: int) -> None:
        number = int(trade["trade_id"])
        if kind == "snapshot" or (self.last_trade is not None and number <= self.last_trade):
            return
        if self.last_trade is not None and number != self.last_trade + 1:
            self.writer.add("gap", now, note=f"missed trades {self.last_trade + 1}-{number - 1}")
            self.counts["gaps"] += 1
        self.last_trade = number
        self.writer.add("trade_buy" if trade["side"] == "buy" else "trade_sell", now,
                        exchange_ns(trade["timestamp"]),
                        self._units(trade["price"], self.price_decimals),
                        self._units(trade["qty"], self.qty_decimals), number)
        self.counts["trades"] += 1

    def close(self, now: int, reason: str = "recording ended") -> dict:
        if self.writer is not None:
            self.writer.add("end", now, note=reason)
            self.writer.flush()
        return {"session": self.session, **self.counts}


def _subscribe(channel: str, **params) -> str:
    return json.dumps({"method": "subscribe", "params": {"channel": channel, **params}})


async def record(root: Path, pair: str, seconds: float, *, url: str = URL, timeout: float = 5.0,
                 log=print, listener=None) -> dict:
    import websockets

    recorder = Recorder(root, pair, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
                        listener=listener)
    deadline, delay = time.monotonic() + seconds, 1.0
    book = {"symbol": [pair], "depth": DEPTH}
    next_log = time.monotonic() + 300
    try:
        while time.monotonic() < deadline:
            try:
                async with websockets.connect(url, max_size=2**24, open_timeout=15) as socket:
                    await socket.send(_subscribe("instrument"))
                    subscribed = False
                    while time.monotonic() < deadline:
                        # The instrument list is large, so allow longer before subscribing.
                        text = await asyncio.wait_for(socket.recv(), timeout if subscribed else 20)
                        now = time.time_ns()
                        message = parse(text)
                        if message.get("success") is False:
                            raise ValueError(f"subscription refused: {message.get('error')}")
                        action = recorder.message(message, now)
                        if not subscribed and recorder.writer is not None:
                            await socket.send(_subscribe("trade", symbol=[pair], snapshot=False))
                            await socket.send(_subscribe("book", snapshot=True, **book))
                            subscribed, delay = True, 1.0
                        if action == "resync":
                            await socket.send(json.dumps({
                                "method": "unsubscribe", "params": {"channel": "book", **book}}))
                            await socket.send(_subscribe("book", snapshot=True, **book))
                        if time.monotonic() > next_log:
                            log(json.dumps(recorder.counts))
                            next_log += 300
            except (TimeoutError, OSError, websockets.WebSocketException) as exc:
                recorder.gap(f"disconnected: {type(exc).__name__}", time.time_ns())
                log(f"disconnected ({type(exc).__name__}); retrying in {delay:.0f}s")
                await asyncio.sleep(min(delay * random.uniform(0.5, 1.5),
                                        max(0.0, deadline - time.monotonic())))
                delay = min(delay * 2, 60)
    finally:
        summary = recorder.close(time.time_ns())
    if recorder.writer is None:
        raise ValueError(f"{pair} was not found or Kraken was unreachable; nothing was recorded")
    return summary
