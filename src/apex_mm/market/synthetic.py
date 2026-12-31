"""SYNTHETIC recordings in the live format, for tests and offline use. Not market data.

Messages are generated with exact exchange-style checksums and passed through the real
recorder state machine, so the whole pipeline is exercised without a network.
"""

from decimal import Decimal
from pathlib import Path

import numpy as np

from apex_mm.market.book import LevelBook
from apex_mm.market.kraken import DEPTH, Recorder

START_NS = 1_767_225_600 * 10**9  # 2026-01-01T00:00:00Z


def _stamp(ns: int) -> str:
    from datetime import UTC, datetime

    head = datetime.fromtimestamp(ns // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{head}.{ns % 10**9:09d}Z"


def _levels(rows) -> list[dict]:
    return [{"price": p, "qty": q} for p, q in rows]


def synthetic_messages(seed: int, seconds: int, pair: str = "BTC/USD", start_ns: int = START_NS):
    """(receive_ns, message) pairs: an instrument list, a snapshot, then trades and updates."""
    rng = np.random.default_rng(seed)
    tick, lot = Decimal("0.1"), Decimal("0.00000001")

    def size():
        return (Decimal(int(rng.integers(100_000, 50_000_000))) * lot).quantize(lot)

    center = 500_000
    book = LevelBook(DEPTH)
    book.load({(center - 1 - i) * tick: size() for i in range(DEPTH)},
              {(center + 1 + i) * tick: size() for i in range(DEPTH)})
    yield start_ns, {"channel": "instrument", "type": "snapshot", "data": {"pairs": [{
        "symbol": pair, "price_precision": Decimal(1), "ws_display_price_precision": Decimal(1),
        "qty_precision": Decimal(8), "price_increment": tick}]}}

    def message(kind, bids, asks, ns):
        return {"channel": "book", "type": kind, "data": [{
            "symbol": pair, "bids": _levels(bids), "asks": _levels(asks),
            "checksum": Decimal(book.checksum()), "timestamp": _stamp(ns)}]}

    yield start_ns, message("snapshot", book.bids.items(), book.asks.items(), start_ns)
    ns, trade_id, drift = start_ns, 1000, 0.0
    while ns < start_ns + seconds * 10**9:
        ns += int(rng.exponential(0.08) * 1e9) + 1000
        best_bid, best_ask = max(book.bids), min(book.asks)
        drift = 0.9 * drift + rng.normal(0, 0.2)
        buy = rng.random() < 0.5 + 0.3 * np.tanh(drift)
        side, best = (book.asks, best_ask) if buy else (book.bids, best_bid)
        if rng.random() < 0.3:  # a trade, then its book update with the same exchange time
            qty = min(side[best], size())
            trade_id += 1
            yield ns + 10**7, {"channel": "trade", "type": "update", "data": [{
                "symbol": pair, "side": "buy" if buy else "sell", "price": best, "qty": qty,
                "ord_type": "market", "trade_id": Decimal(trade_id), "timestamp": _stamp(ns)}]}
            change = [(best, side[best] - qty)]
            if side[best] == qty and rng.random() < 0.7:  # the other side follows the move
                other = (best_bid if buy else best_ask) + (tick if buy else -tick)
                rest = [(other, size())] if (other < best if buy else other > best) else []
            else:
                rest = []
            bids, asks = (rest, change) if buy else (change, rest)
        else:  # a limit order or a cancellation near the touch
            wide = best_ask - best_bid > 2 * tick and rng.random() < 0.7
            steps = -1 if wide else int(rng.integers(0, 6))  # a wide spread attracts quotes
            level = best + (1 if buy else -1) * tick * steps
            current = side.get(level, Decimal(0) * lot)
            if current and rng.random() < 0.5 and len(side) > 20:
                qty = (current * int(rng.integers(0, 10)) / 10).quantize(lot)
            else:
                qty = current + size()
            bids, asks = ([], [(level, qty)]) if buy else ([(level, qty)], [])
        # Keep both sides deep enough to form a full book after truncation.
        for levels, extra, sign in ((book.bids, bids, -1), (book.asks, asks, 1)):
            if len(levels) < DEPTH - 2:
                far = min(levels) if sign < 0 else max(levels)
                extra.append((far + sign * tick, size()))
        book.apply(bids, asks)
        yield ns + 10**7, message("update", bids, asks, ns)


def write_synthetic(root: Path, seed: int = 1, seconds: int = 300, pair: str = "BTC/USD",
                    start_ns: int = START_NS, mutate=None) -> Recorder:
    """Write a labelled synthetic session; `mutate(i, message)` may alter or drop messages."""
    recorder = Recorder(root, pair, f"synthetic-{seed}", synthetic=True)
    last = start_ns
    for i, (now, message) in enumerate(synthetic_messages(seed, seconds, pair, start_ns)):
        if mutate is not None:
            message = mutate(i, message)
            if message is None:
                continue
        recorder.message(message, now)
        last = now
    recorder.close(last)
    return recorder
