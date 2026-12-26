"""Queue, fill, latency, fee and look-ahead rules of the historical replay. SYNTHETIC."""

from array import array

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from apex_mm.core import registry
from apex_mm.market import tape
from apex_mm.market.store import files
from apex_mm.market.study import load_result, run_calibrate, run_compare, run_replay, run_verify
from apex_mm.market.synthetic import write_synthetic
from apex_mm.market.tape import ASK, BID, CHECK, TRADE_BUY, TRADE_SELL, Window
from apex_mm.simulator.replay import QUEUES, ReplayConfig, replay

S = 10**9


def window(events, seconds=20):
    """Book: bids 100 x50, 99 x80; asks 102 x50, 103 x80. Events are (seconds, kind, price, qty)."""
    w = Window(0, 0, seconds * S, {100: 50, 99: 80}, {102: 50, 103: 80})
    for at, kind, price, qty in events:
        w.add(kind, int(at * S), price, qty)
    w.add(CHECK, seconds * S + 1, 0, 0)
    return w


def bid_at(price):
    return lambda view: (price, None)


def run(events, strategy=None, **config):
    config = {"latency_ms": 100, "maker_bps": 0, "taker_bps": 0, "size": 10, **config}
    return replay(window(events), {"s": strategy or bid_at(100)}, ReplayConfig(**config))["s"]


def test_touch_alone_is_never_a_fill():
    assert run([(3, CHECK, 0, 0), (9, CHECK, 0, 0)])["passive_fills"] == 0


def test_trade_consumes_queue_ahead_first():
    assert run([(5, TRADE_SELL, 100, 50)])["passive_qty"] == 0
    assert run([(5, TRADE_SELL, 100, 57)])["passive_qty"] == 7
    assert run([(5, TRADE_SELL, 100, 30), (6, TRADE_SELL, 100, 30)])["passive_qty"] == 10


def test_buyer_initiated_trade_never_fills_our_bid():
    assert run([(5, TRADE_BUY, 100, 500)])["passive_qty"] == 0


def test_cancellations_split_the_two_queue_models():
    events = [(5, BID, 100, 90), (6, BID, 100, 50), (7, TRADE_SELL, 100, 35)]
    # 50 ahead at arrival, 40 join behind, 40 cancel. Conservative: all behind us.
    assert run(events, queue="conservative")["passive_qty"] == 0
    # Proportional: 40 * 50 / 90 = 22 of them were ahead, leaving 28.
    assert run(events, queue="proportional")["passive_qty"] == 7


def test_displayed_size_below_our_queue_moves_us_even_when_conservative():
    events = [(5, BID, 100, 20), (6, TRADE_SELL, 100, 25)]
    assert run(events)["passive_qty"] == 5


@pytest.mark.parametrize("queue", QUEUES)
def test_trade_and_its_book_update_count_once_in_either_order(queue):
    trade, book = (5, TRADE_SELL, 100, 30), (5.001, BID, 100, 20)
    later = (6.5, TRADE_SELL, 100, 24)
    forward = run([trade, book, later], queue=queue)["passive_qty"]
    reverse = run([(5, *book[1:]), (5.001, *trade[1:]), later], queue=queue)["passive_qty"]
    assert forward == reverse == 4


def test_trade_through_and_crossed_book_fill_us():
    assert run([(5, TRADE_SELL, 99, 1)])["passive_qty"] == 10
    assert run([(5, ASK, 100, 5), (5, CHECK, 0, 0)])["passive_qty"] == 10


def test_order_is_not_live_before_latency():
    # First decision at 1 s; with 5 s latency the order arrives at 6 s.
    events = [(5, TRADE_SELL, 99, 1)]
    assert run(events, latency_ms=5000)["passive_qty"] == 0
    assert run(events, latency_ms=3000)["passive_qty"] == 10


def test_order_can_fill_while_its_cancel_is_in_flight():
    def once(view):
        return (100 if view.seconds_left > 18.5 else None, None)

    assert run([(2.5, TRADE_SELL, 99, 1)], once, latency_ms=900)["passive_qty"] == 10
    assert run([(3.5, TRADE_SELL, 99, 1)], once, latency_ms=900)["passive_qty"] == 0


def test_post_only_order_that_would_cross_is_rejected():
    result = run([(1.05, ASK, 100, 5), (1.05, CHECK, 0, 0), (19, CHECK, 0, 0)])
    assert result["rejects"] >= 1 and result["passive_qty"] == 0


def test_fees_and_liquidation_are_exact_integers():
    result = run([(5, TRADE_SELL, 99, 1)], maker_bps=40, taker_bps=80, max_units=1)
    # Buy 10 at 100 (fee 4), sell 10 at the bid 100 (fee 8).
    assert (result["gross"], result["fees"], result["pnl"]) == (0, 12, -12)
    assert isinstance(result["pnl"], int)


def test_inventory_never_exceeds_the_limit():
    events = [(t, TRADE_SELL, 99, 1) for t in range(2, 20)]
    result = run(events, max_units=3)
    assert result["passive_qty"] == 30


def test_liquidation_never_invents_liquidity():
    events = [(5, TRADE_SELL, 99, 1), (6, BID, 100, 2), (6, BID, 99, 0), (6, CHECK, 0, 0)]
    with pytest.raises(RuntimeError, match="depth"):
        run(events)


def test_strategy_sees_only_the_book_before_its_decision():
    seen = {}

    def spy(view):
        seen[round(20 - view.seconds_left)] = view.bid
        return None, None

    run([(5, BID, 101, 10), (5, CHECK, 0, 0)], spy)
    assert seen[5] == 100 and seen[6] == 101


@given(st.lists(st.tuples(st.sampled_from([BID, ASK, TRADE_BUY, TRADE_SELL]),
                          st.integers(0, 3), st.integers(1, 90)), max_size=40),
       st.integers(1, 30))
def test_changing_the_future_never_changes_the_past(events, cut):
    def build(rows):
        out = []
        for i, (kind, offset, qty) in enumerate(rows):
            price = 100 - offset if kind in (BID, TRADE_SELL) else 102 + offset
            out += [(1 + i * 0.4, kind, price, qty), (1 + i * 0.4, CHECK, 0, 0)]
        # Depth for the final liquidation, which refuses to invent liquidity.
        return [*out, (19.5, BID, 90, 10**4), (19.5, ASK, 112, 10**4), (19.5, CHECK, 0, 0)]

    def both(view):
        return view.bid, view.ask

    full, part = run(build(events), both), run(build(events[:cut]), both)
    limit = int((1 + cut * 0.4) * S)  # rounded exactly like the event times
    before = [f for f in full["fills"] if f["ns"] < limit and f["passive"]]
    assert before == [f for f in part["fills"] if f["ns"] < limit and f["passive"]]


@given(st.lists(st.tuples(st.booleans(), st.integers(0, 90)), max_size=30))
def test_proportional_queue_never_fills_later_than_conservative(events):
    size, rows = 50, []
    for i, (is_trade, qty) in enumerate(events):
        at = 1.5 + i * 0.6
        if is_trade and qty:
            rows.append((at, TRADE_SELL, 100, qty))
            size = max(size - qty, 1)
        else:
            size = max(qty, 1)
        rows.append((at, BID, 100, size))
    # One lot, so the first fill completes the order. After a partial fill the strategy
    # requotes, and total quantity would then depend on that reaction as well.
    first = {}
    for queue in QUEUES:
        fills = [f["ns"] for f in run(rows, queue=queue, size=1)["fills"] if f["passive"]]
        first[queue] = min(fills, default=float("inf"))
    assert first["proportional"] <= first["conservative"]


def test_registered_runs_reproduce_and_record_second_looks(tmp_path):
    root, db = tmp_path / "market", tmp_path / "apex.sqlite"
    write_synthetic(root, 2, 150)
    day = "2026-01-01"
    verified = run_verify(db, root, "BTC/USD", day, day)
    fit = run_calibrate(db, root, "BTC/USD", day, day, 20, 0.6, 1)
    assert fit["synthetic"] and verified["synthetic"]
    single = run_replay(db, fit["run_id"], "skew", "conservative", 250, workers=1)
    first = run_compare(db, fit["run_id"], ["fixed", "as-fee"], workers=1)
    again = run_compare(db, fit["run_id"], ["fixed", "as-fee"], workers=1)
    assert not first["contaminated"] and again["contaminated"]
    assert first["table"] == again["table"]
    from apex_mm.market.stress import run_stress

    with_skew = run_compare(db, fit["run_id"], ["fixed", "skew"], workers=1)
    stress = run_stress(db, with_skew["run_id"], windows=2, seconds=30.0, workers=1)
    assert stress["synthetic"] and set(stress["scenarios"]) >= {"jumps", "combined"}
    for result in (verified, fit, single, first, stress):
        registry.reproduce(db, result["run_id"])
    # Parameters come from the training windows and each strategy had the same budget.
    _, tuned = load_result(db, first["tune_run"], "mm.tune")
    assert {c["trials"] for c in tuned["chosen"].values()} == {4}
    path = files(root, "kraken", "BTC/USD", day, day)[0]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        registry.reproduce(db, first["run_id"])


def test_stress_books_follow_the_calibrated_inputs():
    from apex_mm.market.calibrate import observe
    from apex_mm.market.stress import SCENARIOS, make_window

    fit = {"volatility_per_sqrt_second": {"train": 40.0}, "median_spread": {"train": 20.0},
           "intensity": {"k": 0.02, "beyond_share": 0.4, "orders": 3000},
           "train_seconds": 3000.0,
           "mean_price": 475000.0}
    seen = {}
    for name in ("base", "hawkes_flow", "wide_spread"):
        parts = [observe(make_window(i, 1, 300, fit, SCENARIOS[name])) for i in range(6)]
        orders = sum(len(p["sweeps"]) for p in parts)
        seen[name] = {"rate": orders / 1800,
                      "spread": np.median(np.concatenate([p["spreads"] for p in parts])),
                      "vol": np.std(np.concatenate([np.diff(p["mids"]) for p in parts]))}
    # Orders that clear a level move the midpoint too, on top of the calibrated volatility.
    assert 38 < seen["base"]["vol"] < 48
    assert seen["base"]["rate"] == pytest.approx(1, rel=0.1)
    assert seen["hawkes_flow"]["rate"] == pytest.approx(1, rel=0.25)
    assert seen["base"]["spread"] == pytest.approx(20, abs=13)
    assert seen["wide_spread"]["spread"] > 80
    again = make_window(0, 1, 300, fit, SCENARIOS["combined"])
    assert again == make_window(0, 1, 300, fit, SCENARIOS["combined"])


def test_probe_does_not_resend_a_price_the_market_has_passed():
    from apex_mm.market.strategies import Probe
    from apex_mm.simulator.replay import View

    probe = Probe(3, 30, 1)

    def at(left, bid, ask):
        return probe(View(bid, ask, 1, 1, 0.0, 0.0, left))

    assert at(200, 100, 102) == (98, 104)
    assert at(199, 101, 103) == (98, 104)  # unchanged: the quote keeps resting
    assert at(198, 105, 107) == (98, None)  # the sell price was passed
    assert at(197, 100, 102) == (98, None)  # and is not sent again when the price returns
    assert at(169, 100, 102) == (None, None)
    assert at(168, 100, 102) == (98, 104)  # next probe


def test_window_columns_are_compact():
    assert isinstance(window([]).kinds, array) and tape.LISTED
