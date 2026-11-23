import random

import pytest

from apex_mm.exchange.order import Order
from apex_mm.exchange.orderbook import OrderBook


def limit(i, p, q=2, side="sell"):
    return Order(i, i, side, "limit", p, q, "lp")


def test_price_time_sweep_and_partial():
    b = OrderBook()
    for i, price in enumerate([103, 101, 101], 1):
        b.submit(limit(i, price))
    trades = b.submit(Order(4, 4, "buy", "market", None, 5, "buyer"))
    assert [(t.maker_id, t.quantity) for t in trades] == [(2, 2), (3, 2), (1, 1)]
    assert b.orders[1].status == "partial"
    assert b.depth("sell") == [(103, 1)]
    b.cancel(1, 4)
    assert not b.depth("sell")
    with pytest.raises(ValueError):
        b.cancel(1, 4)


@pytest.mark.parametrize("size,first", [(1, 1), (3, 2)])
def test_amend_priority(size, first):
    b = OrderBook()
    b.submit(limit(1, 100))
    b.submit(limit(2, 100))
    b.modify(1, 3, 100, size)
    assert b.submit(limit(4, 101, 1, "buy"))[0].maker_id == first


def test_reprice_and_expire():
    b = OrderBook()
    b.submit(limit(1, 100))
    b.submit(limit(2, 99, side="buy"))
    assert b.modify(2, 3, 100, 1)[0].price == 100
    sweep = Order(4, 4, "buy", "market", None, 5, "buyer")
    b.submit(sweep)
    assert (sweep.status, sweep.remaining_quantity) == ("expired", 4)


@pytest.mark.parametrize(
    "order",
    [limit(1, 0), limit(2, 10, -2), limit(2, 10.5), limit(2, 10, side="bad"), limit(1, 10, True)],
)
def test_invalid(order):
    with pytest.raises(ValueError):
        OrderBook().submit(order)


def replay():
    rng = random.Random(108)
    b = OrderBook()
    for i in range(1, 3001):
        b.submit(limit(i, rng.randint(90, 110), rng.randint(1, 7), rng.choice(["buy", "sell"])))
        assert b.spread is None or b.spread > 0
    volume = sum(t.quantity for t in b.trades)
    for side in ("buy", "sell"):
        assert sum(o.quantity for o in b.orders.values() if o.side == side) == (
            volume + sum(q for _, q in b.depth(side))
        )
    return b.trades, b.depth("buy"), b.depth("sell")


def test_conservation_and_replay():
    assert replay() == replay()


def test_event_log_snapshot_and_rejected_commands():
    book = OrderBook()
    book.submit(limit(1, 100))
    before = book.events
    with pytest.raises(ValueError):
        book.modify(1, 2, 100, 0)
    assert book.events == before
    book.cancel(1, 3)
    assert len(before) == 1 and len(book.events) == 2
    restored = OrderBook.replay(book.events)
    assert restored.orders == book.orders
    assert restored.log_hash == book.log_hash
