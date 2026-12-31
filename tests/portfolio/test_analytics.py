"""M7: portfolio analytics with analytic truth. All prices and holdings are SYNTHETIC."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.core.registry import reproduce
from apex_mm.portfolio import optimize as opt
from apex_mm.portfolio.analytics_run import run_analysis, signal_gate
from apex_mm.portfolio.returns import base_returns, complete_rows, positions
from apex_mm.portfolio.risk import (
    covariance,
    ewma,
    ledoit_wolf,
    risk_contributions,
    var_cvar_from_sample,
    var_cvar_monte_carlo,
    var_cvar_normal,
)
from apex_mm.portfolio.snapshot import account_type, record_snapshot, rows_from_positions
from apex_mm.portfolio.synthetic import write_world
from apex_mm.portfolio.walkforward import walk_forward
from apex_mm.signals.synthetic_world import FrameBars

OVERRIDES = {"benchmark": "SYNMID", "calendar": "SYNMID", "monte_carlo_draws": 20000}


def random_cov(rng, n):
    a = rng.normal(size=(n, n))
    return a @ a.T / n + np.eye(n) * 0.1


# --- optimizers ------------------------------------------------------------------------------

def test_two_asset_minimum_variance_matches_closed_form():
    s1, s2, rho = 0.2, 0.3, 0.25
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w1 = (s2**2 - cov[0, 1]) / (s1**2 + s2**2 - 2 * cov[0, 1])
    assert opt.minimum_variance(cov) == pytest.approx([w1, 1 - w1], abs=1e-7)


def test_risk_parity_equalises_contributions():
    cov = random_cov(np.random.default_rng(3), 6)
    w, capped = opt.risk_parity(cov)
    vol, rc = risk_contributions(w, cov)
    assert not capped and w.sum() == pytest.approx(1)
    assert rc == pytest.approx(np.full(6, vol / 6), rel=1e-6)


def test_caps_are_respected_and_infeasible_caps_rejected():
    cov = random_cov(np.random.default_rng(4), 5)
    for weights in (opt.minimum_variance(cov, 0.25), opt.risk_parity(cov, 0.21)[0],
                    opt.mean_variance(np.linspace(0.02, 0.2, 5), cov, 2.0, 0.3)):
        assert weights.min() >= 0 and weights.max() <= 0.3 + 1e-9
        assert weights.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="infeasible"):
        opt.minimum_variance(cov, 0.15)


def test_bayes_stein_shrinkage_is_a_convex_combination():
    rng = np.random.default_rng(5)
    x = rng.normal(0.001, 0.01, size=(250, 4))
    cov = np.cov(x, rowvar=False)
    mu, weight = opt.shrunk_means(x, cov)
    assert 0 <= weight <= 1
    assert mu.min() >= min(x.mean(0).min(), mu.mean()) - 1e-12


def test_black_litterman_without_views_is_the_prior_and_views_pull_toward_q():
    cov = random_cov(np.random.default_rng(6), 3) * 0.04
    w = np.array([0.5, 0.3, 0.2])
    prior, _ = opt.black_litterman_posterior(cov, w, {}, 0.05, 2.5, 0.5, 0.08)
    assert prior == pytest.approx(2.5 * cov @ w)
    posterior, detail = opt.black_litterman_posterior(cov, w, {1: 0.5}, 0.05, 2.5, 0.5, 0.08)
    assert detail["views"] == {1: 0.08}  # the view is capped
    assert prior[1] < posterior[1] < 0.08 or prior[1] > posterior[1] > 0.08


def test_trade_summary_counts_turnover_and_cost():
    out = opt.trade_summary(np.array([0.5, 0.5]), np.array([0.8, 0.2]), 10000, 10)
    assert out == {"one_way_turnover": pytest.approx(0.3), "traded_fraction": pytest.approx(0.6),
                   "estimated_cost": pytest.approx(6.0), "cost_bps": 10}


# --- risk ------------------------------------------------------------------------------------

@given(st.integers(2, 8), st.integers(0, 10**6))
def test_component_contributions_sum_to_portfolio_volatility(n, seed):
    rng = np.random.default_rng(seed)
    cov = random_cov(rng, n)
    w = rng.dirichlet(np.ones(n))
    vol, rc = risk_contributions(w, cov)
    assert rc.sum() == pytest.approx(vol, rel=1e-10)
    assert vol == pytest.approx(np.sqrt(w @ cov @ w))


def _ledoit_wolf_reference(x):
    """Ledoit and Wolf (2004), Lemma 3.2-3.4, written with explicit loops."""
    n, p = x.shape
    x = x - x.mean(0)
    s = x.T @ x / n
    m = np.trace(s) / p
    d2 = np.linalg.norm(s - m * np.eye(p), "fro") ** 2 / p
    b2 = sum(np.linalg.norm(np.outer(row, row) - s, "fro") ** 2 for row in x) / n**2 / p
    b2 = min(b2, d2)
    return b2 / d2


def test_ledoit_wolf_matches_reference_formula_and_is_psd():
    rng = np.random.default_rng(8)
    x = rng.multivariate_normal(np.zeros(5), random_cov(rng, 5), size=60)
    cov, shrinkage = ledoit_wolf(x)
    assert shrinkage == pytest.approx(_ledoit_wolf_reference(x), rel=1e-9)
    assert 0 <= shrinkage <= 1 and np.linalg.eigvalsh(cov).min() > 0
    target = np.trace(np.cov(x, rowvar=False, ddof=0)) / 5
    expected = (1 - shrinkage) * np.cov(x, rowvar=False, ddof=0) + shrinkage * target * np.eye(5)
    assert cov == pytest.approx(expected)


def test_ewma_tends_to_the_equal_weight_covariance():
    x = np.random.default_rng(9).normal(size=(300, 3))
    assert ewma(x, 0.999999999) == pytest.approx(np.cov(x, rowvar=False, ddof=0), rel=1e-5)
    assert covariance(x, "ewma", 0.94)[1] == {"method": "ewma", "lambda": 0.94}


def test_var_on_a_normal_sample_matches_the_theoretical_quantile():
    mean, sd = 0.0004, 0.012
    sample = np.random.default_rng(10).normal(mean, sd, 400000)
    for confidence in (0.95, 0.99):
        z = stats.norm.ppf(confidence)
        var, cvar = -mean + sd * z, -mean + sd * stats.norm.pdf(z) / (1 - confidence)
        historical = var_cvar_from_sample(sample, confidence)
        assert historical == pytest.approx((var, cvar), rel=0.01)
        assert var_cvar_normal(mean, sd, confidence) == pytest.approx((var, cvar), rel=1e-12)
        mc = var_cvar_monte_carlo(np.array([mean]), np.array([[sd**2]]), np.array([1.0]),
                                  confidence, 200000, 1)
        assert mc == pytest.approx((var, cvar), rel=0.02)


# --- returns, FX, missing data ----------------------------------------------------------------

def _bars(series: dict[str, list[float]], days: list[date]):
    return FrameBars({s: pd.DataFrame({"symbol": s, "open": v, "close": v, "adj_open": v,
                                       "adj_close": v, "volume": 1.0},
                                      index=pd.Index(days[:len(v)], name="date"))
                      for s, v in series.items()})


DAYS = [date(2026, 1, d) for d in (5, 6, 7, 8, 9)]


def test_usd_returns_are_converted_through_fx():
    bars = _bars({"AAA": [10, 11, 11, 12.1, 12.1], "USDCAD": [1.3, 1.3, 1.43, 1.43, 1.3]}, DAYS)
    returns, _ = base_returns(bars, {"AAA": "USD"}, "CAD", DAYS)
    expected = [0.1, 0.1, 0.1, (1.0) * (1.3 / 1.43) - 1]
    assert returns["AAA"].tolist() == pytest.approx(expected)
    in_usd, _ = base_returns(bars, {"AAA": "USD"}, "USD", DAYS)
    assert in_usd["AAA"].tolist() == pytest.approx([0.1, 0.0, 0.1, 0.0])


def test_missing_days_span_the_gap_and_are_counted():
    frames = _bars({"AAA": [10, 11, 12, 13, 14], "BBB": [20, 20, 20, 20, 20]}, DAYS).frames
    frames["AAA"] = frames["AAA"].drop(date(2026, 1, 7))
    returns, report = base_returns(FrameBars(frames), {"AAA": "CAD", "BBB": "CAD"}, "CAD", DAYS)
    assert np.isnan(returns.loc[date(2026, 1, 7), "AAA"])
    assert returns.loc[date(2026, 1, 8), "AAA"] == pytest.approx(13 / 11 - 1)
    assert report["AAA"]["missing_days"] == 1
    _, rows = complete_rows(returns, 0.7)
    assert rows == {"rows": 4, "complete_rows": 3, "dropped_rows": 1}
    with pytest.raises(ValueError, match="coverage"):
        complete_rows(returns, 0.9)


def test_suspected_corporate_actions_are_flagged():
    bars = _bars({"AAA": [10, 10, 5, 5, 5]}, DAYS)
    _, report = base_returns(bars, {"AAA": "CAD"}, "CAD", DAYS)
    assert report["AAA"]["suspect_corporate_actions"] == []  # -50% is at, not beyond, the limit
    bars = _bars({"AAA": [10, 10, 4, 4, 4]}, DAYS)
    _, report = base_returns(bars, {"AAA": "CAD"}, "CAD", DAYS)
    assert report["AAA"]["suspect_corporate_actions"] == ["2026-01-07"]


def test_positions_value_with_fx_and_never_assume_parity():
    bars = _bars({"AAA": [10, 10, 10, 10, 20], "USDCAD": [1.25] * 5}, DAYS)
    rows = [{"symbol": "AAA", "quantity": "3", "currency": "USD"},
            {"symbol": "AAA", "quantity": "1", "currency": "USD"}]
    held = positions(rows, bars, date(2026, 1, 8), "CAD")  # the 20.0 close is in the future
    assert held == [{"symbol": "AAA", "currency": "USD", "quantity": 4.0, "price": 10.0,
                     "price_date": "2026-01-08", "fx": 1.25, "value": 50.0, "weight": 1.0}]
    with pytest.raises(ValueError, match="parity is never assumed"):
        positions(rows, _bars({"AAA": [10] * 5}, DAYS), date(2026, 1, 8), "CAD")


# --- walk-forward ----------------------------------------------------------------------------

def test_walk_forward_has_no_look_ahead_and_matches_hand_equal_weight():
    rng = np.random.default_rng(11)
    index = pd.Index(pd.bdate_range("2024-01-01", periods=80).date, name="date")
    data = pd.DataFrame(rng.normal(0, 0.01, (80, 3)), index=index, columns=list("ABC"))
    bench = pd.Series(rng.normal(0, 0.01, 80), index=index)
    rule = {"mv": lambda r: opt.minimum_variance(np.cov(r, rowvar=False), 0.6)}
    base = walk_forward(data, bench, rule, 40, 20, 0)
    changed = data.copy()
    changed.iloc[60:] *= -3  # only rows from the third rebalance onward
    later = walk_forward(changed, bench, rule, 40, 20, 0)
    first = lambda r: r["strategies"]["mv"]["schedule"][:2]
    assert first(base) == first(later)  # weights at t=40 and t=60 use rows before t only
    # Equal weight with no cost: rebalanced to 1/3 at t=40 and t=60, drifting between.
    x = data.to_numpy()
    daily = []
    for start, stop in ((40, 60), (60, 80)):
        w = np.full(3, 1 / 3)
        for t in range(start, stop):
            day = w @ x[t]
            daily.append(day)
            w = w * (1 + x[t]) / (1 + day)
    assert base["strategies"]["equal_weight"]["total_return"] == pytest.approx(
        np.prod(1 + np.array(daily)) - 1)


def test_walk_forward_charges_costs_on_traded_fraction():
    index = pd.Index(pd.bdate_range("2024-01-01", periods=30).date, name="date")
    data = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    out = walk_forward(data, pd.Series(0.0, index=index), {}, 10, 100, 50)
    # One rebalance from cash to 50/50: traded fraction 1, cost 50 bps once.
    assert out["strategies"]["equal_weight"]["total_return"] == pytest.approx(-0.005)


# --- snapshots, gate, runs and reproduction -----------------------------------------------------

def test_snaptrade_positions_become_canonical_holdings():
    rows, skipped = rows_from_positions([
        {"symbol": "aaa", "units": "10", "unit_cost": "12.5", "currency": "USD", "kind": "stock"},
        {"symbol": "MMF", "units": "100", "unit_cost": "1", "currency": "CAD",
         "cash_equivalent": True},
        {"symbol": "OPT", "units": "1", "unit_cost": "2", "currency": "USD", "kind": "option"},
        {"symbol": "SHORT", "units": "-5", "unit_cost": "3", "currency": "USD", "kind": "stock"},
    ], "TFSA")
    assert rows == [{"symbol": "AAA", "quantity": "10", "cost_basis": "125.0", "currency": "USD",
                     "account_type": "TFSA"}]
    assert len(skipped) == 3
    assert account_type("Wealthsimple · TFSA · 123456") == "TFSA"
    assert account_type("Questrade · Margin · 1") == "taxable"
    assert account_type("Broker · LIRA · 9") == "LIRA"


class _Response:
    def __init__(self, body):
        self.response = self
        self._body = body

    def json(self):
        return self._body


class _FakeSnapTrade:
    class account_information:
        @staticmethod
        def get_all_account_positions(account_id, timeout):
            return _Response({"results": [{"instrument": {"raw_symbol": "SYNAA", "kind": "stock",
                                                          "currency": "USD"},
                                           "units": "5", "cost_basis": "20", "currency": "USD"}],
                              "data_freshness": {"as_of": "2026-10-30T20:00:00Z"}})


def test_snaptrade_snapshot_uses_the_same_table_as_csv(tmp_path):
    from apex_mm.portfolio.snapshot import snapshot_from_snaptrade

    db = tmp_path / "apex.sqlite"
    pulled = snapshot_from_snaptrade(db, _FakeSnapTrade(), [("acct-0001", "Broker · RRSP · 0001")],
                                     date(2026, 10, 30), "CAD", tmp_path / "scratch")
    world = write_world(tmp_path / "world")
    csv = record_snapshot(db, world["holdings"], world["as_of"], "CAD", {"kind": "csv"})
    with connect(db) as connection:
        rows = connection.execute("SELECT id, holdings FROM holdings_snapshots").fetchall()
    assert {r["id"] for r in rows} == {pulled["snapshot_id"], csv["snapshot_id"]}
    stored = json.loads(next(r["holdings"] for r in rows if r["id"] == pulled["snapshot_id"]))
    assert stored == [{"symbol": "SYNAA", "quantity": "5", "cost_basis": "100",
                       "currency": "USD", "account_type": "RRSP"}]


@pytest.fixture
def portfolio_db(tmp_path):
    world = write_world(tmp_path / "world")
    db = tmp_path / "apex.sqlite"
    snapshot = record_snapshot(db, world["holdings"], world["as_of"], "CAD", {"kind": "csv"})
    return db, world, snapshot["snapshot_id"]


def test_risk_run_reports_consistent_measures_and_reproduces(portfolio_db):
    db, world, snapshot = portfolio_db
    out = run_analysis(db, "portfolio.risk", snapshot, OVERRIDES, world["bars"],
                       world["securities"])
    result = out["result"]
    assert sum(result["risk_contributions_annual"].values()) == pytest.approx(
        result["volatility_annual"], rel=1e-10)
    assert sum(p["weight"] for p in result["positions"]) == pytest.approx(1)
    assert sum(result["sector_exposure"].values()) == pytest.approx(1)
    assert result["estimation"]["dropped_rows"] == 3  # SYNCC's missing days
    assert result["value"] == pytest.approx(sum(p["quantity"] * p["price"] * p["fx"]
                                                for p in result["positions"]))
    for levels in result["var_cvar_one_day"].values():
        for method in levels.values():
            assert method["cvar"] >= method["var"] > 0
    assert reproduce(db, out["run_id"])["identical"] is True
    path = Path(world["bars"]) / "SYNAA.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("\n2026-10-30", "\n2026-10-30",
                                                             1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bars snapshot changed"):
        reproduce(db, out["run_id"])


def test_optimize_disables_black_litterman_without_supported_holdout(portfolio_db):
    db, world, snapshot = portfolio_db
    out = run_analysis(db, "portfolio.optimize", snapshot, OVERRIDES, world["bars"],
                       world["securities"])["result"]
    assert out["black_litterman"]["enabled"] is False
    assert "M6 pending" in out["black_litterman"]["reason"]
    assert "black_litterman" not in out["optimizers"]
    assert set(out["optimizers"]) == {"minimum_variance", "risk_parity", "mean_variance"}
    assert "not investment advice" in out["notice"]


def _fake_real_backtest(db, supports: bool):
    artifact = db.parent / f"bt-{supports}.json"
    run_id = registry.start_run(db, "signals.backtest", {}, {}, [artifact])
    held = {"mean": 0.03, "ci_lo": 0.01, "ci_hi": 0.05, "p_value": 0.01, "n": 80}
    result = {"primary": {"supports_signal": supports, "holdout": held,
                          "statement": "Holdout supports" if supports else "Holdout does NOT",
                          "definition": {"horizon": 63}}}
    artifact.write_text(json.dumps(result), encoding="utf-8")
    registry.finish_run(db, run_id, {"synthetic": False, "holdout_evaluated": True})
    return run_id


def test_signal_gate_reads_only_real_holdout_evidence(tmp_path):
    db = tmp_path / "apex.sqlite"
    assert signal_gate(db)["enabled"] is False
    _fake_real_backtest(db, supports=False)
    assert "does not support" in signal_gate(db)["reason"]
    run = _fake_real_backtest(db, supports=True)
    gate = signal_gate(db)
    assert gate["enabled"] and gate["run_id"] == run
    assert gate["view_annual"] == pytest.approx(0.03 * 252 / 63)


def test_walk_forward_run_compares_against_baselines_and_reproduces(portfolio_db):
    db, world, snapshot = portfolio_db
    out = run_analysis(db, "portfolio.backtest", snapshot,
                       {**OVERRIDES, "walk_forward": {"history_days": 600}}, world["bars"],
                       world["securities"])
    strategies = out["result"]["strategies"]
    assert set(strategies) == {"minimum_variance", "risk_parity", "mean_variance",
                               "equal_weight", "benchmark"}
    assert all(s["days"] == strategies["benchmark"]["days"] for s in strategies.values())
    assert reproduce(db, out["run_id"])["identical"] is True
