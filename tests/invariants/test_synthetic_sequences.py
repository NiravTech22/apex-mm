"""Synthetic event streams; no real exchange observations or trading results."""

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from apex_mm.exchange.order import Order
from apex_mm.exchange.orderbook import OrderBook


def synthetic_sequence(seed):
    rng = random.Random(seed)
    book = OrderBook()
    for timestamp in range(1, 33):
        resting = [o for o in book.orders.values() if o.status in ("open", "partial")]
        action = rng.randrange(4)
        if resting and action < 2:
            order = rng.choice(resting)
            if action == 0:
                book.cancel(order.order_id, timestamp)
            else:
                book.modify(order.order_id, timestamp, rng.randint(95, 105), rng.randint(1, 8))
        else:
            market = rng.randrange(4) == 0
            book.submit(
                Order(
                    timestamp,
                    timestamp,
                    rng.choice(["buy", "sell"]),
                    "market" if market else "limit",
                    None if market else rng.randint(95, 105),
                    rng.randint(1, 8),
                    "synthetic",
                )
            )
        assert book.spread is None or book.spread > 0
        executed = {"buy": 0, "sell": 0}
        filled = dict.fromkeys(book.orders, 0)
        for trade in book.trades:
            maker, taker = book.orders[trade.maker_id], book.orders[trade.taker_id]
            assert maker.side != taker.side
            for order in (maker, taker):
                executed[order.side] += trade.quantity
                filled[order.order_id] += trade.quantity
        assert executed["buy"] == executed["sell"]
        for order in book.orders.values():
            # quantity is the accepted amended total; cancellation leaves residual intact.
            assert filled[order.order_id] + order.remaining_quantity == order.quantity
    replay = OrderBook.replay(book.events)
    assert replay.orders == book.orders
    assert replay.trades == book.trades
    assert replay.depth("buy") == book.depth("buy")
    assert replay.depth("sell") == book.depth("sell")
    assert replay.log_hash == book.log_hash
    return book.log_hash


# max_examples comes from the active profile in tests/conftest.py (gate = 10000).
@settings(deadline=None, derandomize=True, database=None)
@given(seed=st.integers(min_value=0, max_value=9999))
def test_independent_seeded_sequences(seed):
    assert synthetic_sequence(seed) == synthetic_sequence(seed)
