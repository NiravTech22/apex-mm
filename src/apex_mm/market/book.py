"""Price-level book rebuilt from exchange messages, with Kraken's CRC32 checksum.

Protocol: https://docs.kraken.com/api/docs/guides/spot-ws-book-v2 (checked 2026-12-22).
Prices and quantities stay `Decimal` with the exact digits received, because the checksum
is computed over those digits.
"""

import zlib
from decimal import Decimal


def _digits(value: Decimal) -> str:
    return format(value, "f").replace(".", "").lstrip("0")


class ChecksumError(ValueError):
    pass


class LevelBook:
    def __init__(self, depth: int):
        if depth < 10:
            raise ValueError("checksums need at least ten levels")
        self.depth = depth
        self.bids: dict[Decimal, Decimal] = {}
        self.asks: dict[Decimal, Decimal] = {}

    def load(self, bids, asks) -> None:
        self.bids, self.asks = dict(bids), dict(asks)

    def apply(self, bids, asks) -> None:
        """All level updates of one message in sequence, then truncation to the depth."""
        for side, updates in ((self.bids, bids), (self.asks, asks)):
            for price, qty in updates:
                if qty == 0:
                    side.pop(price, None)
                else:
                    side[price] = qty
        for price in sorted(self.bids, reverse=True)[self.depth:]:
            del self.bids[price]
        for price in sorted(self.asks)[self.depth:]:
            del self.asks[price]

    def checksum(self) -> int:
        asks = "".join(_digits(p) + _digits(self.asks[p]) for p in sorted(self.asks)[:10])
        bids = "".join(_digits(p) + _digits(self.bids[p])
                       for p in sorted(self.bids, reverse=True)[:10])
        return zlib.crc32((asks + bids).encode("ascii"))

    def verify(self, expected: int) -> None:
        if self.checksum() != expected:
            raise ChecksumError("book checksum mismatch")
        if self.bids and self.asks and max(self.bids) >= min(self.asks):
            raise ChecksumError("book is crossed")
