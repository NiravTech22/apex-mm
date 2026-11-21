import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from apex_mm.environments.market_making_env import ACTIONS, CANCEL, MarketMakingEnv
from apex_mm.risk.risk_engine import Limits
from apex_mm.simulator.account import Account


def test_reversal_and_fees():
    a = Account()
    for signed, price in [(3, 100), (-5, 103), (2, 101)]:
        a.fill(signed, price, 0.1)
        assert a.equity(107) == pytest.approx(
            a.gross_realized - a.fees + a.inventory * (107 - a.basis)
        )
    assert a.inventory == 0 and a.cash == pytest.approx(12)


def test_env_api():
    check_env(MarketMakingEnv(), skip_render_check=True)


@pytest.mark.parametrize("regime", ["stable", "switching", "delay", "concentration", "flash"])
def test_episode_accounting(regime):
    env = MarketMakingEnv(regime=regime, penalty=0, limits=Limits(long=3, short=2))
    env.reset(seed=50)
    reward = 0
    for i in range(env.steps):
        obs, r, done, _, info = env.step(i % len(ACTIONS))
        reward += r
        assert env.observation_space.contains(obs)
        assert -2 <= info["inventory"] - info["asks"] <= info["inventory"] + info["bids"] <= 3
        assert info["realized"] + info["unrealized"] == pytest.approx(info["equity"], abs=1e-8)
    assert done and not env.live and not env.pending and env.account.inventory == 0
    assert reward == pytest.approx(env.account.cash)
    assert env.peak_inventory <= 3


def test_stale_postonly_and_queue():
    e = MarketMakingEnv(limits=Limits(stale_ms=50))
    e.reset(seed=1)
    e._deliver(100, 0, 0, e.mid)
    assert e.rejects == 2 and not e.live
    e._deliver(100, 100, 0, e.mid + 10)
    assert e.rejects == 3
    e._deliver(100, 100, 0, e.mid)
    e._send(101, "sell", None, 4, "flow")
    assert not e.fills
    e._send(102, "sell", None, 1, "flow")
    assert e.account.inventory == 1


def test_future_tape_invisible_and_no_free_terminal_gain():
    e = MarketMakingEnv()
    obs, _ = e.reset(seed=11)
    e.frames.reverse()
    np.testing.assert_array_equal(obs, e._observation())
    e.reset(seed=11)
    with pytest.raises(ValueError):
        e.step(-1)
    for _ in range(e.steps):
        _, r, *_ = e.step(CANCEL)
        assert r == 0


def test_limits_and_breaker():
    lim = Limits()
    assert not lim.permits("buy", 4, 0, 0, 0, 0, 0, False)
    assert not lim.permits("buy", 2, 6, 1, 0, 0, 0, False)
    assert not lim.permits("sell", 1, 0, 3, 3, 0, 0, False)
    assert not lim.permits("buy", 1, 0, 0, 0, 0, 6, False)
    e = MarketMakingEnv()
    e.reset(seed=7)
    e._deliver(0, 0, 0, e.mid)
    e.account.cash = -50
    e._risk_mark(0)
    assert e.halted and not e.live
    e._deliver(0, 0, 0, e.mid)
    assert not e.live
