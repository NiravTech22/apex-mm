"""D1: background orders persist, agent priority is earned, fees scale with notional."""

import json
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from apex_mm.baselines.policies import Classical, as_half_spread, fee_in_ticks
from apex_mm.environments.market_making_env import MarketMakingEnv, Quote
from apex_mm.simulator.account import UNITS_PER_TICK, Account, fee_units_bps
from apex_mm.simulator.market import Frame
from apex_mm.training.evaluate import environment, episode


def ahead(env, order):
    total = 0
    for other in env.book.levels[order.side][order.price_ticks].values():
        if other.order_id == order.order_id:
            return total
        total += other.remaining_quantity
    raise AssertionError("order is not resting")


def start(queue="persistent", **options):
    env = MarketMakingEnv(queue=queue, **options)
    env.reset(seed=0)
    env._deliver(0, 0, 0, env.mid)  # one tick either side: joins behind the background
    return env


@given(st.lists(st.tuples(st.integers(1, 12), st.integers(1, 12)), min_size=1, max_size=20))
def test_unchanged_price_refresh_never_passes_orders_that_still_rest(sizes):
    env = start()
    for step, (bids, asks) in enumerate(sizes):
        orders = {o.side: o for o in env.live}
        before = {s: ahead(env, o) for s, o in orders.items()}
        env._refresh(900 + step, Frame(10000, 1, bids, asks, []))
        for side, wanted in (("buy", bids), ("sell", asks)):
            # Only a real withdrawal (the level shrinking below what was ahead) can help.
            assert ahead(env, orders[side]) == min(before[side], wanted)
            level = env.book.levels[side][orders[side].price_ticks].values()
            assert sum(o.remaining_quantity for o in level) == wanted + 1


def test_identical_refresh_leaves_the_queue_untouched_and_legacy_jumps():
    env, old = start(), start("legacy")
    frame = Frame(10000, 1, 4, 4, [])
    assert ahead(env, env.live[0]) == ahead(old, old.live[0]) == 4
    events = len(env.book.events)
    env._refresh(900, frame)
    old._refresh(900, frame)
    assert len(env.book.events) == events and ahead(env, env.live[0]) == 4
    assert ahead(old, old.live[0]) == 0  # the archived defect, preserved on purpose


def test_trades_ahead_advance_the_agent_and_replenishment_joins_behind():
    env = start()
    env._send(10, "sell", None, 3, "flow")
    bid = next(o for o in env.live if o.side == "buy")
    assert ahead(env, bid) == 1
    env._refresh(900, Frame(10000, 1, 4, 4, []))
    assert ahead(env, bid) == 1


def test_keep_quotes_option_holds_an_unchanged_quote_only():
    env = start(keep_quotes=True)
    first = [o.order_id for o in env.live]
    env._deliver(1, 1, 0, env.mid)
    assert [o.order_id for o in env.live] == first
    env._deliver(2, 2, Quote(1, 1, 2), env.mid)
    assert not {o.order_id for o in env.live} & set(first)
    env.vol = 99.0  # over the volatility limit: resting quotes are withdrawn too
    env._deliver(3, 3, Quote(1, 1, 2), env.mid)
    assert not env.live


def test_legacy_mode_reproduces_archived_sessions():
    archive = pd.read_csv(Path("experiments/integer-ledger-2026-11-25/episodes.csv"))
    for name in ("fixed", "skew", "as"):
        for scenario in ("stable", "switching"):
            rows = archive[(archive.strategy == name) & (archive.scenario == scenario)].head(3)
            for row in rows.itertuples():
                got, _ = episode(Classical(name), row.seed, profile="legacy", regime=scenario)
                assert got["pnl"] == row.pnl and got["fills"] == row.fills


@given(st.integers(-9, 9).filter(bool), st.integers(1, 20000), st.sampled_from([0, 1, 16, 40, 80]))
def test_bps_fees_are_exact_integers(signed, price, bps):
    fee = fee_units_bps(signed, price, bps)
    assert type(fee) is int
    assert abs(fee * 10000 - abs(signed) * price * bps * UNITS_PER_TICK) <= 5000
    account = Account()
    account.fill(signed, price, fee_bps=bps)
    assert account.cash_units == -signed * price * UNITS_PER_TICK - fee


def test_default_environment_charges_the_configured_retail_schedule():
    env = environment()
    assert env.queue == "persistent" and env.maker_fee_bps == 40 and env.taker_fee_bps == 80
    assert environment(maker_fee_bps=1, taker_fee_bps=2).maker_fee_bps == 1
    old = environment(profile="legacy")
    assert (old.queue, old.maker_fee, old.maker_fee_bps) == ("legacy", 0.04, None)
    assert environment(maker_fee=0.5, taker_fee=1).maker_fee_bps is None
    with pytest.raises(ValueError):
        MarketMakingEnv(maker_fee_bps=1)


def test_fee_aware_quotes_leave_the_grid():
    assert as_half_spread(0.08, 1, 0) == pytest.approx(0.962013, abs=1e-6)
    assert as_half_spread(0.08, 1, 0, 2) == pytest.approx(2.962013, abs=1e-6)
    assert fee_in_ticks(40, 10000, 1) == pytest.approx(40)
    env = environment()
    env.reset(seed=3)
    quote = Classical("as-fee", free=True).action(env)
    assert isinstance(quote, Quote) and min(quote.bid, quote.ask) > 40
    env.step(quote)
    assert {o.price_ticks for o in env.live} == {10000 - quote.bid, 10000 + quote.ask}
    with pytest.raises(ValueError):
        Quote(1.5, 1)


def test_challenge_configs_keep_archived_rules_and_hash():
    from apex_mm.challenge.mm_domain import MarketMakingDomain

    domain = MarketMakingDomain()
    base = {"holdout_first_seed": 1, "holdout_seeds": 2, "scenarios": ["stable"]}
    assert domain.source(base, {}, None)[1] == domain.source({**base, "profile": "legacy"}, {},
                                                             None)[1]
    assert json.dumps(domain.source({**base, "profile": "realistic"}, {}, None)[1]) != json.dumps(
        domain.source(base, {}, None)[1])
