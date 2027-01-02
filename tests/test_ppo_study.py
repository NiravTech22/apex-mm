"""Calibrated simulator settings and fairness rules of the PPO study. SYNTHETIC."""

import numpy as np
import pytest

from apex_mm.environments.market_making_env import CANCEL, Quote
from apex_mm.training import ppo_study as study

FIT = {"volatility_per_sqrt_second": {"train": 40.0}, 
       "intensity": {"k": 0.02, "A": 0.75, "d0": 0.5, "touch": 0.75, "orders": 3000},
       "train_seconds": 2000.0, "mean_price": 475000.0, "median_spread": {"train": 1.0}}


def test_simulator_matches_calibrated_volatility_rate_and_fees():
    sim = study.simulator(FIT, 40, 80)
    env = study.make_env(sim, 250)
    moves, orders = [], 0
    for seed in range(60):
        env.reset(seed=seed)
        orders += sum(len(f.flow) for f in env.frames)
        while env.t < env.steps:
            env.step(CANCEL)
        moves += list(np.diff(env.mids))
    assert np.std(moves) == pytest.approx(study.TARGET_VOL, rel=0.05)
    assert orders / (60 * 64) == pytest.approx(1.5, rel=0.05)
    # 40 bps of 475,000 price units, at 50 units per simulator tick.
    assert sim["maker_fee"] == pytest.approx(38) and sim["taker_fee"] == pytest.approx(76)


@pytest.mark.parametrize("bps", [(40, 80), (0, 0)])
def test_equal_budgets_and_matched_size(bps):
    sim = study.simulator(FIT, *bps)
    for name in study.METHODS:
        candidates = [tuple(p.items()) for p in study.grid(name, sim)]
        assert len(set(candidates)) == len(study.PPO_GRID) == 4
    env = study.QuoteGrid(study.make_env(sim, 250))
    assert {a.size for a in env.actions if isinstance(a, Quote)} == {1}
    assert not set(study.VALIDATION) & set(range(95000, 95200))


def test_study_is_deterministic_and_reports_against_the_best_classical():
    sim = study.simulator(FIT, 0, 0)
    config = {"steps": 1024, "latency_ms": 250, "validation_seeds": [31000, 31001],
              "evaluation_seeds": [95000 + i for i in range(8)], "tuning_seed": 1,
              "training_seeds": [1, 2], "scenarios": {"zero": sim}}
    first, second = study.compute(config, workers=4), study.compute(config, workers=2)
    assert first == second
    result = first["scenarios"]["zero"]
    best = result["best_classical"]
    scores = {t["method"]: [] for t in result["trials"]}
    for t in result["trials"]:
        scores[t["method"]].append(t["validation_pnl"])
    assert max(scores[best]) == max(max(scores[m]) for m in study.METHODS)
    assert result["ppo_vs_best_classical"] == result["ppo_minus"][best]
    hashes = [r["policy_sha256"] for r in result["ppo_by_training_seed"]]
    assert len(set(hashes)) == 2
    assert result["table"]["no-quotes"]["mean_pnl"] == 0
