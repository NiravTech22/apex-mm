"""W2 portfolio engine: analytic truths, no look-ahead and the portfolio challenge domain.

All returns here are SYNTHETIC.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from apex_mm.challenge.harness import run_challenge
from apex_mm.cli import app
from apex_mm.core.config import load_config
from apex_mm.core.registry import reproduce
from apex_mm.portfolio import optimize as opt
from apex_mm.portfolio import robust
from apex_mm.portfolio.compare import DEFAULT_COMPARE, simulate
from apex_mm.portfolio.compare_run import run_compare
from apex_mm.portfolio.universe import make_universe

ROOT = Path(__file__).parents[2]
SMALL = {"assets": 12, "sectors": 3, "days": 900, "start": "2015-01-01"}
FAST = {"window": 120, "rebalance_days": 21, "cost_bps": 10, "max_weight": 0.25,
        "max_turnover": 0.5, "perturbation_draws": 5}


def test_hrp_on_diagonal_covariance_is_inverse_variance():
    cov = np.diag([0.01, 0.04, 0.02, 0.09, 0.03])
    assert np.allclose(robust.hrp(cov), robust.inverse_variance(cov))


def test_hrp_splits_two_identical_uncorrelated_blocks_equally():
    block = np.array([[0.04, 0.03], [0.03, 0.04]])
    cov = np.block([[block, np.zeros((2, 2))], [np.zeros((2, 2)), block]])
    w = robust.hrp(cov)
    assert np.isclose(w.sum(), 1) and np.allclose(w, 0.25)


def test_cap_is_respected_and_weights_stay_normalised():
    w = robust.apply_cap(np.array([0.7, 0.2, 0.05, 0.05]), 0.4)
    assert w.max() <= 0.4 + 1e-12 and np.isclose(w.sum(), 1)
    assert np.isclose(w[1] / w[2], 4.0)  # excess goes pro rata to uncapped names
    with pytest.raises(ValueError, match="infeasible"):
        robust.apply_cap(np.array([0.5, 0.5]), 0.3)


def test_denoising_pure_noise_gives_identity_correlation_and_keeps_strong_factor():
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(2000, 20))
    cov = np.cov(noise, rowvar=False)
    clean, info = robust.denoise(cov, len(noise))
    corr, _ = robust.correlation_from(clean)
    assert info["signal_eigenvalues"] == 0 and np.allclose(corr, np.eye(20), atol=1e-12)
    assert np.allclose(np.diag(clean), np.diag(cov))
    factor = rng.normal(size=(2000, 1))
    loaded = noise + 2.0 * factor
    clean, info = robust.denoise(np.cov(loaded, rowvar=False), len(loaded))
    assert info["signal_eigenvalues"] == 1
    corr, _ = robust.correlation_from(clean)
    assert corr[np.triu_indices(20, 1)].min() > 0.6  # the common factor survives


def test_calibrated_views_need_skill_and_are_capped():
    bins = [{"lo": 0.0, "hi": 0.5, "mean_abnormal": -0.02},
            {"lo": 0.5, "hi": 1.0, "mean_abnormal": 0.10}]
    assert robust.calibrated_views({0: 0.9}, bins, skill=0.0, horizon_days=63, view_cap=0.08,
                                   max_confidence=0.5) == ({}, 0.0)
    views, confidence = robust.calibrated_views({0: 0.9, 1: 0.2}, bins, skill=0.9,
                                                horizon_days=63, view_cap=0.08,
                                                max_confidence=0.5)
    assert confidence == 0.5 and views[0] == 0.08 and views[1] == pytest.approx(
        (1 - 0.02) ** 4 - 1)
    cov = np.diag([0.04, 0.09])
    reference = np.array([0.6, 0.4])
    prior, _ = opt.black_litterman_posterior(cov, reference, {}, 0.05, 2.5, 0.5, 0.08)
    assert np.allclose(prior, 2.5 * cov @ reference)  # no views: posterior is the prior


def test_weight_instability_is_zero_for_unchanged_weights():
    w = np.array([0.5, 0.5])
    assert robust.weight_instability(w, [w, w]) == 0.0
    assert robust.weight_instability(w, [np.array([1.0, 0.0])]) == pytest.approx(1.0)


def test_simulation_uses_only_past_rows_and_respects_turnover_limit():
    universe = make_universe(1, **SMALL)
    returns = universe.returns
    seen = []

    def rule(window):
        seen.append(window[-1].copy())
        target = np.zeros(window.shape[1])
        target[len(seen) % window.shape[1]] = 1.0  # jumps every rebalance: turnover 1
        return target

    config = {**DEFAULT_COMPARE, **FAST}
    run = simulate(returns, rule, config)
    rows = returns.to_numpy()
    starts = range(config["window"], len(rows), config["rebalance_days"])
    assert all(np.array_equal(s, rows[t - 1]) for s, t in zip(seen, starts, strict=True))
    assert run["max_one_way_turnover"] <= config["max_turnover"] + 1e-12
    later = returns.copy()
    later.iloc[500:] *= -3  # scrambling the future leaves earlier decisions unchanged
    seen.clear()
    again = simulate(later, rule, config)
    assert np.allclose(again["daily"][: 500 - config["window"]],
                       run["daily"][: 500 - config["window"]])


def test_universe_true_covariance_matches_calm_sample():
    universe = make_universe(2, assets=6, sectors=2, days=40000, p_enter_stress=0.0)
    sample = np.cov(universe.returns.to_numpy(), rowvar=False)
    assert np.allclose(sample, universe.true_covariance(0), rtol=0.08, atol=2e-6)


def _settings():
    settings = load_config(ROOT / "configs" / "challenge.yaml")
    settings["portfolio"]["universe"] = dict(SMALL)
    settings["portfolio"]["compare"] = dict(FAST)
    settings["portfolio"]["holdout_start"] = "2017-06-01"
    settings["rule"]["bootstrap"] = 500
    return settings


def test_portfolio_challenges(tmp_path):
    db = tmp_path / "a.sqlite"
    same = run_challenge(db, _settings(), "portfolio", "identity", {"synthetic_world": 5})
    assert same["record"]["stats"]["mean_diff"] == 0.0
    assert same["record"]["decision"] == "pending-real-data"
    equal = run_challenge(db, _settings(), "portfolio", "equal_weight", {"synthetic_world": 5})
    stats = equal["record"]["stats"]
    assert stats["rule_outcome"] == "reject" and stats["mean_diff"] < 0  # 1/N is riskier
    assert reproduce(db, equal["run_id"])["identical"] is True
    with pytest.raises(ValueError, match="disabled"):
        run_challenge(db, _settings(), "portfolio", "black_litterman_calibrated",
                      {"synthetic_world": 5})
    with pytest.raises(ValueError, match="real-data portfolio challenge blocked"):
        run_challenge(db, _settings(), "portfolio", "hrp", {})


def test_compare_run_reproduces_and_cli_blocks_real_data(tmp_path):
    result = run_compare(tmp_path / "a.sqlite", {**SMALL, "seed": 3}, FAST)
    r = result["result"]
    assert set(r["strategies"]) >= {"hrp", "min_variance_denoised", "benchmark"}
    assert r["perturbation"]["equal_weight"]["instability_l1"] == 0.0
    assert all(p["ci_lo"] <= p["mean_diff"] <= p["ci_hi"] for p in r["paired"])
    assert reproduce(tmp_path / "a.sqlite", result["run_id"])["identical"] is True
    blocked = CliRunner().invoke(app, ["portfolio", "compare", "--db",
                                       str(tmp_path / "b.sqlite")])
    assert blocked.exit_code == 2 and "blocked" in blocked.output
    assert isinstance(json.dumps(r["strategies"], default=float), str)
    assert isinstance(pd.Timestamp(r["start"]), pd.Timestamp)
