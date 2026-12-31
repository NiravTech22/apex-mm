"""W1 layer L2: purged training, calibration, registry artifacts and known answers.

All data here is SYNTHETIC (generated insider worlds).
"""

import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from apex_mm.challenge.harness import run_challenge
from apex_mm.cli import app
from apex_mm.core.config import load_config
from apex_mm.core.registry import load_run, reproduce, resolve
from apex_mm.signals import l2
from apex_mm.signals.l2_run import evaluate_run, render_card, score_run, train_run
from apex_mm.signals.walkforward import folds

ROOT = Path(__file__).parents[2]
BACKTEST = load_config(ROOT / "configs" / "backtest.yaml")
LAYERS = str(ROOT / "configs" / "layers.yaml")
MEDIUM = {"days": 2600, "events": 900, "tickers": 160, "start": "2008-01-01",
          "holdout_start": "2014-01-01"}
PLANTED = {"skill_effect": 0.3, "lone_skill_effect": 0.15, "distance_effect": 0.6}
BALANCED = {"effect": -0.12, **PLANTED}  # labels depend on features; base rate nearer 1/2


def _db():
    return Path(tempfile.mkdtemp(dir=ROOT / "artifacts" / "pytest-temp")) / "a.sqlite"


def test_metrics_and_reliability_have_known_values():
    y = np.array([0, 0, 1, 1], float)
    p = np.array([0.1, 0.3, 0.6, 0.9])
    assert l2.brier(p, y) == pytest.approx((0.01 + 0.09 + 0.16 + 0.01) / 4)
    assert l2.log_loss(np.array([0.5, 0.5]), np.array([0.0, 1.0])) == pytest.approx(np.log(2))
    table = l2.reliability(p, y, 2)
    assert [b["n"] for b in table["bins"]] == [2, 2]
    assert table["ece"] == pytest.approx(0.5 * abs(0.2 - 0) + 0.5 * abs(0.75 - 1))


def test_calibration_choice_prefers_identity_for_calibrated_inputs():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p).astype(float)  # already calibrated
    splits = [(np.arange(0), np.arange(i, i + 800)) for i in range(0, 4000, 800)]
    _, scores = l2.choose_calibration(p, y, splits)
    assert scores["none"] <= min(scores.values()) + 1e-3  # identity is (near) optimal
    method, scores = l2.choose_calibration(p ** 3, y, splits)  # distorted
    assert method in ("sigmoid", "isotonic") and scores[method] < scores["none"]
    with pytest.raises(ValueError, match="unknown calibration"):
        l2.make_calibrator("beta")


def test_oof_predictions_only_use_fold_training_data():
    rng = np.random.default_rng(0)
    n = 300
    origin = datetime(2010, 1, 1, tzinfo=UTC)
    times = [origin + timedelta(days=3 * i) for i in range(n)]
    ends = [t + timedelta(days=30) for t in times]
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(float)
    splits = folds(times, ends, {"folds": 4, "min_train_share": 0.4})
    config = l2.merged({})
    base, mask = l2.oof("logistic", {"C": 1.0}, x, y, splits, config)
    # Changing labels of test samples cannot change any OOF prediction.
    flipped = y.copy()
    flipped[mask] = 1 - flipped[mask]
    again, _ = l2.oof("logistic", {"C": 1.0}, x, flipped, splits, config)
    for train, test in splits:
        retrained, _ = l2.oof("logistic", {"C": 1.0}, x, np.where(np.isin(np.arange(n), train),
                                                                    y, flipped), [(train, test)],
                              config)
        assert np.allclose(retrained[test], base[test])
    assert not np.allclose(again[mask], base[mask])  # sanity: later folds train on flipped
    assert l2.brier(base[mask], y[mask]) < l2.brier(np.full(mask.sum(), y.mean()), y[mask])


def test_train_score_evaluate_card_and_reproduce():
    db = _db()
    options = {"synthetic_world": 41, "world_params": {**MEDIUM, **BALANCED}}
    result = train_run(db, BACKTEST, LAYERS, options)
    metrics = result["metrics"]
    assert metrics["synthetic"] is True and len(result["result"]["tried"]) == 6
    assert metrics["calibration"] in ("none", "sigmoid", "isotonic")
    assert metrics["oof_brier_raw"] < metrics["oof_brier_base_rate"]
    assert result["result"]["ablations"]["distance_from_high"]["delta_vs_full"] > 0
    assert reproduce(db, result["run_id"])["identical"] is True
    scored = score_run(db, result["run_id"], top=5)
    assert scored["events"] > 50 and len(scored["top"]) == 5
    assert all(0 <= r["probability"] <= 1 for r in scored["top"])
    holdout = evaluate_run(db, result["run_id"])
    every = holdout["buckets"]["all"]
    assert every["brier"] < every["brier_train_base_rate"]
    with pytest.raises(ValueError, match="already evaluated"):
        evaluate_run(db, result["run_id"])
    run = load_run(db, result["run_id"])
    card = render_card(result["run_id"], run, result["result"], holdout, "reliability.png")
    assert "SYNTHETIC" in card and f"{metrics['oof_brier_raw']:.5f}" in card
    assert "Holdout calibration" in card and "distance_from_high" in card
    model_path = resolve(db, run["artifacts"][0])
    model_path.write_bytes(model_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="hash does not match"):
        score_run(db, result["run_id"])


def test_null_world_l2_has_no_skill_out_of_fold():
    result = train_run(_db(), BACKTEST, LAYERS, {"synthetic_world": 42,
                                                  "world_params": MEDIUM})
    metrics = result["metrics"]
    # No planted structure: the OOF Brier cannot beat the base-rate forecast by much.
    assert metrics["oof_brier_raw"] > metrics["oof_brier_base_rate"] - 0.005


def test_l2_challenger_runs_through_the_harness():
    settings = load_config(ROOT / "configs" / "challenge.yaml")
    settings["signals"]["backtest_config"] = str(ROOT / "configs" / "backtest.yaml")
    settings["signals"]["layers_config"] = LAYERS
    settings["rule"]["bootstrap"] = 500
    db = _db()
    result = run_challenge(db, settings, "signals", "l2",
                           {"synthetic_world": 43, "world": "insider",
                            "world_params": {**MEDIUM, **PLANTED}}, None, "l1")
    record = result["record"]
    assert record["decision"] == "pending-real-data"
    assert record["stats"]["rule_outcome"] in ("adopt", "reject")
    assert reproduce(db, result["run_id"])["identical"] is True


def test_cli_train_and_blocked_real_data(tmp_path):
    runner = CliRunner()
    db = tmp_path / "a.sqlite"
    out = runner.invoke(app, ["signals", "train", "--synthetic-world", "44", "--world-param",
                              "events=500", "--world-param", "tickers=120",
                              "--config", str(ROOT / "configs" / "backtest.yaml"),
                              "--layers", LAYERS, "--db", str(db),
                              "--model-card", str(tmp_path / "card.md")])
    assert out.exit_code == 0, out.output
    assert json.loads(out.output)["metrics"]["synthetic"] is True
    assert (tmp_path / "card.md").read_text(encoding="utf-8").startswith("# Signal model card")
    blocked = runner.invoke(app, ["signals", "train", "--config",
                                  str(ROOT / "configs" / "backtest.yaml"), "--layers", LAYERS,
                                  "--db", str(tmp_path / "empty.sqlite")])
    assert blocked.exit_code == 2 and "real-data L2 blocked" in blocked.output.replace("\n", " ")
