"""M8: the integer cash ledger is exact (no tolerances) and deterministic."""

from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from apex_mm.environments.market_making_env import ACTIONS, MarketMakingEnv
from apex_mm.simulator.account import UNITS_PER_TICK, Account, fee_units

fills = st.lists(
    st.tuples(st.integers(-6, 6).filter(bool), st.integers(9900, 10100),
              st.sampled_from([0.0, 0.04, 0.12, 0.08, 0.24, 0.1, 0.005])),
    max_size=60,
)
mids = st.integers(19800, 20200).map(lambda half_ticks: half_ticks / 2)


@given(fills, mids)
def test_cash_identity_equity_reconciliation_and_single_fees(sequence, mid):
    account = Account()
    expected_cash, expected_fees = 0, 0
    for signed, price, rate in sequence:
        account.fill(signed, price, rate)
        fee = fee_units(signed, rate)
        expected_fees += fee
        expected_cash -= signed * price * UNITS_PER_TICK + fee
        assert isinstance(account.cash_units, int) and isinstance(account.fee_units, int)
        assert account.cash_units == expected_cash  # exact cash identity
        assert account.fee_units == expected_fees  # each fee applied once
    assert account.fills == len(sequence)
    inventory = sum(s for s, _, _ in sequence)
    assert account.inventory == inventory
    equity = account.equity_units(mid)
    assert equity == account.cash_units + inventory * Fraction(mid) * UNITS_PER_TICK
    assert equity.denominator == 1  # whole units: half-tick mids are exact
    # Average-cost decomposition holds exactly: gross P&L = realized + unrealized.
    gross_ticks = Fraction(account.cash_units + account.fee_units, UNITS_PER_TICK) \
        + inventory * Fraction(mid)
    assert gross_ticks == account.realized_exact + inventory * (Fraction(mid) - account.basis_exact)


def test_fee_rounding_rule_is_half_up_per_fill():
    assert fee_units(3, 0.04) == 12 and fee_units(-3, 0.12) == 36
    assert fee_units(1, 0.005) == 1  # 0.5 unit rounds half up
    assert fee_units(1, 0.004) == 0


def test_fill_rejects_non_integer_prices():
    with pytest.raises(ValueError, match="integer"):
        Account().fill(1, 100.5, 0.04)


def _session(seed):
    env = MarketMakingEnv(regime="switching")
    env.reset(seed=seed)
    for step in range(env.steps):
        env.step(step % len(ACTIONS))
    return env


@pytest.mark.parametrize("seed", [50000, 50001, 50002])
def test_sessions_reconcile_exactly_and_are_deterministic(seed):
    first, second = _session(seed), _session(seed)
    for env in (first, second):
        account = env.account
        assert account.inventory == 0  # terminal liquidation
        assert account.equity_units(env.mid) == account.cash_units
        assert env.history[-1]["equity"] == account.cash_units / UNITS_PER_TICK
        assert account.fills == len(env.fills)
    assert (first.account.cash_units, first.account.fee_units) == (
        second.account.cash_units, second.account.fee_units)
    assert first.history == second.history
