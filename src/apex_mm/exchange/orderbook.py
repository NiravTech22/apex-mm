import hashlib
import json
from dataclasses import asdict

from .order import Order, Side, Trade


def positive(value: int) -> bool:
    return type(value) is int and value > 0


class OrderBook:
    """At equal timestamps calls are sequenced by arrival. Prices and sizes are integral."""

    def __init__(self):
        self.levels: dict[str, dict[int, dict[int, Order]]] = {"buy": {}, "sell": {}}
        self.orders: dict[int, Order] = {}
        self.trades: list[Trade] = []
        self.timestamp = 0
        self._events: list[str] = []

    @property
    def events(self) -> tuple[str, ...]:
        """Immutable snapshots of accepted commands, in exchange arrival order."""
        return tuple(self._events)

    @property
    def log_hash(self) -> str:
        return hashlib.sha256("\n".join(self._events).encode("utf-8")).hexdigest()

    def _record(self, kind: str, **fields):
        self._events.append(json.dumps({"kind": kind, **fields}, sort_keys=True))

    @classmethod
    def replay(cls, events):
        book = cls()
        for event in events:
            fields = json.loads(event)
            kind = fields.pop("kind")
            if kind == "submit":
                book.submit(Order(**fields))
            elif kind == "cancel":
                book.cancel(**fields)
            elif kind == "modify":
                book.modify(**fields)
            else:
                raise ValueError(f"unknown exchange event: {kind}")
        return book

    def best(self, side: Side) -> int | None:
        prices = self.levels[side]
        return (max if side == "buy" else min)(prices, default=None)

    @property
    def spread(self):
        bid, ask = self.best("buy"), self.best("sell")
        return ask - bid if bid is not None and ask is not None else None

    @property
    def midprice(self):
        bid, ask = self.best("buy"), self.best("sell")
        return (bid + ask) / 2 if bid is not None and ask is not None else None

    def depth(self, side: Side) -> list[tuple[int, int]]:
        return [
            (p, sum(o.remaining_quantity for o in self.levels[side][p].values()))
            for p in sorted(self.levels[side], reverse=side == "buy")
        ]

    def _clock(self, timestamp: int):
        if type(timestamp) is not int or timestamp < self.timestamp:
            raise ValueError("out-of-sequence timestamp")
        self.timestamp = timestamp

    def _remove(self, order: Order):
        levels = self.levels[order.side]
        queue = levels[order.price_ticks]
        del queue[order.order_id]
        if not queue:
            del levels[order.price_ticks]

    def submit(self, order: Order) -> list[Trade]:
        if (
            not positive(order.order_id)
            or order.order_id in self.orders
            or order.status != "new"
            or not order.trader_id
            or order.side not in self.levels
            or order.order_type not in ("limit", "market")
            or not positive(order.quantity)
            or order.remaining_quantity != order.quantity
            or (order.order_type == "limit" and not positive(order.price_ticks))
            or (order.order_type == "market" and order.price_ticks is not None)
        ):
            raise ValueError("invalid or duplicate order")
        self._clock(order.timestamp)
        fields = asdict(order)
        fields.pop("status")
        fields.pop("remaining_quantity")
        self._record("submit", **fields)
        self.orders[order.order_id] = order
        return self._match(order)

    def _match(self, order: Order) -> list[Trade]:
        start = len(self.trades)
        other = "sell" if order.side == "buy" else "buy"
        while order.remaining_quantity and (price := self.best(other)) is not None:
            if order.price_ticks is not None and (
                price > order.price_ticks if order.side == "buy" else price < order.price_ticks
            ):
                break
            maker = next(iter(self.levels[other][price].values()))
            size = min(order.remaining_quantity, maker.remaining_quantity)
            self.trades.append(
                Trade(
                    self.timestamp,
                    price,
                    size,
                    maker.trader_id,
                    order.trader_id,
                    maker.order_id,
                    order.order_id,
                    order.side,
                )
            )
            maker.remaining_quantity -= size
            order.remaining_quantity -= size
            maker.status = "partial" if maker.remaining_quantity else "filled"
            if not maker.remaining_quantity:
                self._remove(maker)
        if not order.remaining_quantity:
            order.status = "filled"
        elif order.order_type == "market":
            order.status = "expired"
        else:
            order.status = "open" if order.quantity == order.remaining_quantity else "partial"
            self.levels[order.side].setdefault(order.price_ticks, {})[order.order_id] = order
        return self.trades[start:]

    def _resting(self, order_id: int) -> Order:
        order = self.orders.get(order_id)
        if order is None or order.status not in ("open", "partial"):
            raise ValueError("order is not resting")
        return order

    def cancel(self, order_id: int, timestamp: int):
        order = self._resting(order_id)
        self._clock(timestamp)
        self._record("cancel", order_id=order_id, timestamp=timestamp)
        self._remove(order)
        order.status = "cancelled"

    def modify(self, order_id: int, timestamp: int, price: int, remaining: int) -> list[Trade]:
        order = self._resting(order_id)
        if not positive(price) or not positive(remaining):
            raise ValueError("invalid amendment")
        self._clock(timestamp)
        self._record(
            "modify", order_id=order_id, timestamp=timestamp, price=price, remaining=remaining
        )
        keep = price == order.price_ticks and remaining <= order.remaining_quantity
        if not keep:
            self._remove(order)
        order.quantity += remaining - order.remaining_quantity
        order.remaining_quantity = remaining
        if keep:
            return []
        order.timestamp, order.price_ticks = timestamp, price
        return self._match(order)
