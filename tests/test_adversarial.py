import pytest

from apex_mm.environments.market_making_env import CANCEL, MarketMakingEnv
from apex_mm.simulator.market import Frame


def test_midprice_touch_does_not_fill():
    e = MarketMakingEnv()
    e.reset(seed=0)
    e._deliver(0, 0, 0, e.mid)
    bid = next(o for o in e.live if o.side == "buy")
    # An external midpoint move to our bid without a marketable contra order.
    e._refresh(900, Frame(bid.price_ticks, 2, 4, 4, []))
    assert bid.remaining_quantity == 1 and not e.fills


def test_pending_cancel_has_latency():
    e = MarketMakingEnv(steps=3, latency_ms=500)
    e.reset(seed=0)
    e.frames[1:] = [
        Frame(10000, 1, 4, 4, []),
        Frame(10000, 1, 4, 4, [(100, "sell", 5)]),
        Frame(10000, 1, 4, 4, []),
    ]
    e.step(0)
    e.step(CANCEL)
    assert e.account.inventory == 1 and not e.live
    e.step(CANCEL)
    assert e.account.inventory == 0
    assert e.account.cash == pytest.approx(-0.16)


def test_requoting_loses_fifo_and_cannot_collect_free_reward():
    e = MarketMakingEnv()
    e.reset(seed=0)
    e._deliver(0, 0, 0, e.mid)
    old = e.live[0].order_id
    e._deliver(1, 1, 0, e.mid)
    assert e.book.orders[old].status == "cancelled"
    assert e.account.equity(e.mid) == 0
    assert all(o.timestamp == 1 for o in e.live)


def test_order_above_limit_leaves_ledger_unchanged():
    from apex_mm.risk.risk_engine import Limits

    e = MarketMakingEnv(limits=Limits(max_size=1))
    e.reset(seed=4)
    e._deliver(0, 0, 7, e.mid)
    assert e.rejects == 2 and not e.live and e.account.cash == 0
