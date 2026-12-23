"""D3: WAIT without an edge, costs counted once, point-in-time inputs, goal odds."""

import json
import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.config import settings
from apex_mm.core.registry import reproduce
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision import decide as decide_module
from apex_mm.decision.costs import CostModel, cost_model, total
from apex_mm.decision.engine import Market, Policy, evaluate, limit_ev, limit_ev_grid
from apex_mm.decision.goal import simulate_goal

FREE = CostModel("free")
AS_OF = datetime(2026, 6, 15, 15, 0, tzinfo=UTC)
spreads = st.floats(0, 0.02)
sigmas = st.floats(0.05, 1.5)


@given(spreads, sigmas, st.floats(0, 100))
def test_zero_drift_always_waits_even_with_zero_costs(spread, sigma, held):
    market = Market(100 * (1 - spread), 100 * (1 + spread), sigma)
    for policy in (Policy(), Policy(min_edge_bps=0, through=0.0)):
        result = evaluate(market, 0.0, 0.0, FREE, policy, 10, held)
        assert result["action"] == "WAIT"
        assert all(o.edge_bps <= 1e-6 for o in result["options"])


@given(st.floats(80, 99.99), sigmas)
def test_zero_drift_limit_has_zero_value_at_every_price(limit, sigma):
    market = Market(100, 100, sigma)
    ev, p, value = limit_ev(market, limit, 0.0, Policy(through=0.0), 0.0)
    assert value == limit and ev == 0.0 and 0 <= p <= 1
    assert limit_ev(market, limit, 0.0, Policy(), 0.0)[0] <= 0  # trade-through makes it worse


@given(st.floats(80, 125), sigmas, st.floats(-2, 2), st.sampled_from(["buy", "sell"]))
def test_grid_matches_the_scalar_formulas(limit, sigma, mu, side):
    market, policy = Market(99.9, 100.1, sigma), Policy()
    grid = limit_ev_grid(market, [limit], [mu, 0.0], policy, 12.0, side)
    for column, drift in enumerate((mu, 0.0)):
        scalar = limit_ev(market, limit, drift, policy, 12.0, side)
        for got, want in zip(grid, scalar, strict=True):
            assert got[0, column] == pytest.approx(want, rel=1e-6, abs=1e-6)


def test_entry_half_spread_is_counted_once():
    wide, tight = Market(99, 101, 0.3), Market(100, 100, 0.3)
    model = CostModel("x", fx_bps=10)
    buy = evaluate(wide, 0.05, 0.0, model, Policy(), 10)["options"][0]
    fair = 100 * math.exp(0.05)
    # Ask entry (once), one exit half-spread, and two FX conversions.
    assert buy.edge_bps == pytest.approx(1e4 * (fair / 101 - 1) - 20 - 100)
    assert set(buy.costs) >= {"entry_fx", "exit_fx", "exit_half_spread"}
    assert not [k for k in buy.costs if k.startswith("entry") and "spread" in k]
    base = evaluate(tight, 0.05, 0.0, model, Policy(), 10)["options"][0]
    assert base.edge_bps == pytest.approx(1e4 * (fair / 100 - 1) - 20)


def test_cost_components_minimums_caps_and_doubling():
    model = CostModel("x", commission_per_order=1, sec_per_million=20.6, taf_per_share=0.000166,
                      taf_cap=8.30)
    assert model.order("buy", 50, 10)["commission"] == pytest.approx(20)  # $1 on $500
    sell = model.order("sell", 50, 10)
    assert sell["sec_fee"] == pytest.approx(0.206)
    assert sell["finra_taf"] == pytest.approx(1e4 * 0.00166 / 500)
    assert model.order("sell", 1, 1e6)["finra_taf"] == pytest.approx(1e4 * 8.30 / 1e6)
    real = cost_model("wealthsimple_us_from_cad")
    assert real.fx_bps == 150 and cost_model("wealthsimple_ca_listed").fx_bps == 0
    trip = total(real.round_trip(50, 10, 5))
    assert trip > 300  # two conversions
    assert total(cost_model("wealthsimple_us_from_cad", multiplier=2).round_trip(
        50, 10, 5)) == pytest.approx(2 * trip)
    for name, entry in settings("costs")["schedules"].items():
        assert entry["source"].startswith("https://") and entry["checked"], name


def test_strong_validated_drift_buys_and_negative_drift_sells_only_holdings():
    market = Market(99.99, 100.01, 0.3)
    up = evaluate(market, 0.08, 0.01**2, FREE, Policy(), 10)
    assert up["action"] in ("BUY_NOW", "LIMIT_BUY")
    down = evaluate(market, -0.08, 0.01**2, FREE, Policy(), 10)
    assert down["action"] == "WAIT"  # no short selling
    assert evaluate(market, -0.08, 0.01**2, FREE, Policy(), 10, 5)["action"] in (
        "SELL_NOW", "LIMIT_SELL")
    noisy = evaluate(market, 0.08, 0.08**2, FREE, Policy(), 10)
    assert noisy["action"] == "WAIT"  # uncertainty margin


@given(st.floats(0, 0.1), st.floats(0.5, 3), st.floats(0.1, 0.8))
def test_limit_uncertainty_never_vanishes(drift, noise, sigma):
    """A linearized standard error is zero where dEV/dmu = 0; the optimizer would pick it."""
    result = evaluate(Market(99.99, 100.01, sigma), drift, (max(drift, 0.01) * noise) ** 2, FREE,
                      Policy(z=2.5), 10)
    assert result["action"] == "WAIT" or drift / (max(drift, 0.01) * noise) > 1


def test_flip_drift_is_the_threshold():
    market, model = Market(99.95, 100.05, 0.3), cost_model("wealthsimple_us_from_cad")
    needed = evaluate(market, 0.0, 0.0, model, Policy(), 10)["flip"]["needed_drift_bps"] / 1e4
    assert evaluate(market, needed - 1e-5, 0.0, model, Policy(), 10)["action"] == "WAIT"
    assert evaluate(market, needed + 1e-5, 0.0, model, Policy(), 10)["action"] != "WAIT"


def bars(folder, days=120, end="2026-06-12", seed=0, jump_last=False):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=days)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, days)))
    if jump_last:
        close[-1] *= 3
    frame = pd.DataFrame({"date": [d.date().isoformat() for d in dates], "symbol": "SYNX",
                          "open": close, "close": close, "adj_open": close, "adj_close": close,
                          "volume": 1e6})
    CSVBarStore(folder).write("SYNX", frame)
    return folder


def quote(age=5, bid=49.95, ask=50.05):
    return {"bid": bid, "ask": ask, "quoted_at": (AS_OF - timedelta(seconds=age)).isoformat(),
            "currency": "USD", "feed": "synthetic"}


def gather(tmp_path, **changes):
    args = {"quote": quote(), "account_path": None, "evidence_db": None} | changes
    return decide_module.gather("SYNX", AS_OF, settings("decision"), args["quote"],
                                tmp_path / "bars", args["account_path"], args["evidence_db"], True)


def test_ticket_waits_records_and_reproduces(tmp_path):
    bars(tmp_path / "bars")
    result = decide_module.decide(tmp_path / "d.sqlite", gather(tmp_path))
    ticket = result["ticket"]
    assert ticket["action"] == "WAIT" and "no validated signal" in ticket["reason"]
    assert ticket["expected"]["edge_bps"] < 0 and ticket["expected"]["drift_bps"] == 0
    for word in ("Action:", "Price:", "Size:", "Expected:", "Costs:", "Fill:", "Evidence:",
                 "Would change:", "No order has been placed", "SYNTHETIC"):
        assert word in result["text"]
    assert reproduce(tmp_path / "d.sqlite", result["run_id"])["identical"]


@pytest.mark.parametrize("age, word", [(61, "stale"), (0, "not from before"), (-5, "not from")])
def test_stale_and_future_quotes_are_rejected(tmp_path, age, word):
    bars(tmp_path / "bars")
    ticket = decide_module.compute(gather(tmp_path, quote=quote(age)))
    assert ticket["action"] == "WAIT" and word in ticket["reason"] and not ticket["options"]
    assert decide_module.compute(gather(tmp_path, quote=None))["reason"] == "no quote supplied"


def test_same_day_close_is_invisible(tmp_path):
    bars(tmp_path / "a", end="2026-06-12")
    bars(tmp_path / "b", days=121, end="2026-06-15", jump_last=True)
    a = decide_module.volatility(tmp_path / "a", "SYNX", AS_OF, 63, 40)
    b = decide_module.volatility(tmp_path / "b", "SYNX", AS_OF, 63, 40)
    assert b["last_bar"] == a["last_bar"] == "2026-06-12"  # 11:00 New York on the 15th
    later = decide_module.volatility(tmp_path / "b", "SYNX", AS_OF + timedelta(hours=6), 63, 40)
    assert later["sigma"] > 2 * b["sigma"]
    assert decide_module.volatility(tmp_path / "a", "NONE", AS_OF, 63, 40)["sigma"] is None


def test_validated_signal_reaches_a_sized_ticket_and_limits_bind(tmp_path):
    bars(tmp_path / "bars")
    (tmp_path / "account.yaml").write_text(
        "equity: 6000\ncash: 6000\nfx_to_base: 1.4\npositions: {SYNX: 0}\n", encoding="utf-8")
    inputs = gather(tmp_path, account_path=tmp_path / "account.yaml")
    inputs["evidence"] = [{"signal": "test", "status": "validated", "holdout_run_id": "r", "n": 99,
                           "mu_hat": 0.2, "se": 0.01, "tau": 0.2, "active": True}]
    ticket = decide_module.compute(inputs)
    assert ticket["action"] in ("BUY_NOW", "LIMIT_BUY")
    assert ticket["size"]["binding"] == "position cap"
    assert Decimal(ticket["size"]["notional"]) * Decimal("1.4") <= 600
    inputs["account"]["history"] = ["8000"]
    stopped = decide_module.compute(inputs)
    assert stopped["action"] == "WAIT" and "drawdown stop" in stopped["reason"]
    inputs["evidence"][0].update(status="unvalidated")
    assert "no validated signal" in decide_module.compute(inputs)["reason"]


def test_goal_calculator_known_answers_and_wording():
    for sharpe, vol, expected in [(0, 0.4, 0.0643), (1, 0.4, 0.1651), (1, 0.8, 0.5004)]:
        out = simulate_goal(1000, 1500, 4, sharpe, vol, paths=20000)
        assert out["probability_reach_target"] == pytest.approx(expected, abs=5e-5)
        mc = out["monte_carlo"]
        assert abs(mc["estimate"] - expected) < 3 * mc["standard_error"]
    zero = simulate_goal(1000, 1500, 4, monthly_contribution=0)
    assert zero["monthly_contribution_needed_without_return"] == pytest.approx(125)
    # Driftless log wealth is lognormal: check the quantiles in closed form.
    s = 0.4 * math.sqrt(4 / 12)
    assert zero["final_value"]["median"] == pytest.approx(1000 * math.exp(-s * s / 2), rel=0.01)
    saver = simulate_goal(1000, 1500, 4, monthly_contribution=125)
    assert saver["probability_reach_target"] > zero["probability_reach_target"]
    assert "does not recommend" in zero["note"]


def test_drawdown_probability_matches_fine_simulation():
    out = simulate_goal(1000, 5000, 4, 0.0, 0.4, drawdown=0.2)["probability_drawdown"]
    rng = np.random.default_rng(1)
    steps, paths = 4000, 4000
    dt = 4 / 12 / steps
    x, peak, hit = np.zeros(paths), np.zeros(paths), np.zeros(paths, bool)
    # Discrete monitoring understates extremes; shift the barrier by the standard correction.
    barrier = math.log(0.8) + 2 * 0.5826 * 0.4 * math.sqrt(dt)
    for _ in range(steps):
        x += rng.normal(-0.08 * dt, 0.4 * math.sqrt(dt), paths)
        peak = np.maximum(peak, x)
        hit |= x - peak <= barrier
    assert abs(out - hit.mean()) < 4 * math.sqrt(0.25 / paths)


def test_cli_decide_and_goal(tmp_path):
    bars(tmp_path / "bars")
    runner, db = CliRunner(), str(tmp_path / "p.sqlite")
    args = ["decide", "--symbol", "SYNX", "--as-of", AS_OF.isoformat(), "--bid", "49.95", "--ask",
            "50.05", "--quoted-at", quote()["quoted_at"], "--bars", str(tmp_path / "bars"),
            "--evidence-db", str(tmp_path / "none.sqlite"), "--synthetic", "--db", db]
    out = runner.invoke(app, args)
    assert out.exit_code == 0 and "WAIT" in out.output
    path = tmp_path / "quotes.csv"
    path.write_text("symbol,listing,currency,quoted_at,bid,ask,feed\n"
                    f"SYNX,XNAS,USD,{quote()['quoted_at']},49.95,50.05,synthetic\n"
                    "SYNX,XNAS,USD,2026-06-15T15:00:01+00:00,1,2,synthetic\n", encoding="utf-8")
    out = runner.invoke(app, [*args[:5], "--quotes", str(path), *args[11:]])
    assert out.exit_code == 0 and "bid 49.95" in out.output
    goal = runner.invoke(app, ["simulate-goal", "--start", "1000", "--target", "1500",
                               "--months", "4", "--db", db])
    body = json.loads(goal.output)
    assert body["probability_reach_target"] == pytest.approx(0.0643, abs=5e-5)
    assert reproduce(tmp_path / "p.sqlite", body["run_id"])["identical"]
