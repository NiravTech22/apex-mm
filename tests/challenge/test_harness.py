"""Champion/challenger harness: known-answer rule checks, ledger, records and reproduction."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from apex_mm.challenge.harness import (
    DECISIONS_HEADING,
    Evidence,
    cvar,
    decide,
    decisions,
    final_decision,
    run_challenge,
)
from apex_mm.cli import app
from apex_mm.core.config import load_config
from apex_mm.core.registry import reproduce

ROOT = Path(__file__).parents[2]


def evidence(champion, challenger, clusters=None, kind="simulation"):
    clusters = clusters or [str(i) for i in range(len(champion))]
    return Evidence("mm", "a", "b", "pnl", "seed", kind, clusters, list(map(float, champion)),
                    list(map(float, challenger)), "none")


def settings(**mm):
    base = load_config(ROOT / "configs" / "challenge.yaml")
    base["signals"]["backtest_config"] = str(ROOT / "configs" / "backtest.yaml")
    base["mm"].update({"holdout_seeds": 12, **mm})
    base["rule"]["bootstrap"] = 500
    return base


def test_cvar_is_mean_of_worst_tail():
    assert cvar(np.arange(100.0), 0.05) == pytest.approx(2.0)
    assert cvar([3.0, 1.0, 2.0], 0.05) == 1.0  # at least one observation


def test_identical_sides_are_rejected_with_zero_interval():
    x = np.random.default_rng(1).normal(size=40)
    stats = decide(evidence(x, x))
    assert stats["rule_outcome"] == "reject"
    assert stats["mean_diff"] == stats["ci_lo"] == stats["ci_hi"] == 0.0
    assert stats["p_underperform"] == 0.0


def test_clearly_better_challenger_is_adopted():
    x = np.random.default_rng(2).normal(size=60)
    stats = decide(evidence(x, x + 1.0))
    assert stats["rule_outcome"] == "adopt", stats["reasons"]
    assert stats["ci_lo"] > 0 and stats["p_underperform"] == 0.0


def test_better_mean_with_worse_tail_is_rejected():
    rng = np.random.default_rng(3)
    champion = rng.normal(size=200)
    challenger = champion + 0.5
    challenger[np.argsort(champion)[:5]] -= 50.0  # rare large losses
    challenger += 5 * 50.0 / 200 + 0.1  # restore a higher mean overall
    stats = decide(evidence(champion, challenger))
    assert stats["mean_diff"] > 0
    assert stats["rule_outcome"] == "reject"
    assert any("worse tail" in r for r in stats["reasons"])


def test_too_few_clusters_are_rejected_even_if_better():
    values = np.arange(20.0)
    clusters = [str(i % 3) for i in range(20)]
    stats = decide(evidence(values, values + 1, clusters))
    assert stats["clusters"] == 3 and stats["rule_outcome"] == "reject"


def test_bootstrap_resamples_clusters_not_observations():
    # Ten clusters, each a perfectly correlated block: the interval must reflect ten
    # independent draws, so duplicating every observation inside its cluster changes nothing.
    rng = np.random.default_rng(4)
    shifts = rng.normal(size=10)
    one = decide(evidence(np.zeros(10), shifts, [str(i) for i in range(10)]))
    many = decide(evidence(np.zeros(50), np.repeat(shifts, 5), [str(i) for i in range(10)
                                                              for _ in range(5)]))
    assert one["ci_lo"] == pytest.approx(many["ci_lo"])
    assert one["ci_hi"] == pytest.approx(many["ci_hi"])


def test_synthetic_evidence_never_changes_a_champion():
    assert final_decision("synthetic", "adopt") == "pending-real-data"
    assert final_decision("simulation", "adopt") == "adopt"
    assert final_decision("real", "reject") == "reject"


def test_evidence_validates_shape_and_finiteness():
    with pytest.raises(ValueError):
        Evidence("mm", "a", "b", "pnl", "seed", "simulation", ["0"], [1.0, 2.0], [1.0], "")
    with pytest.raises(ValueError):
        evidence([np.nan], [1.0])
    with pytest.raises(ValueError):
        evidence([1.0], [1.0], kind="vendor-claim")


def test_mm_trivial_challengers_records_ledger_and_reproduction(tmp_path):
    db, record_file = tmp_path / "apex.sqlite", tmp_path / "DECISIONS.md"
    same = run_challenge(db, settings(), "mm", "identity", {}, record_file)
    assert same["record"]["decision"] == "reject"
    assert same["record"]["stats"]["mean_diff"] == 0.0
    worse = run_challenge(db, settings(), "mm", "fixed", {}, record_file)
    assert worse["record"]["decision"] == "reject"
    assert worse["record"]["stats"]["ci_hi"] < 0
    assert worse["record"]["tried"]["challengers_on_this_holdout"] == 2
    with pytest.raises(ValueError, match="already evaluated"):
        run_challenge(db, settings(), "mm", "fixed", {}, record_file)
    text = record_file.read_text(encoding="utf-8")
    assert text.count(DECISIONS_HEADING) == 1 and text.count("### ") == 2
    assert [d["challenger"] for d in decisions(db, "mm")] == ["identity", "fixed"]
    assert reproduce(db, worse["run_id"])["identical"] is True


def test_mm_holdout_is_a_new_evaluation_when_seeds_change(tmp_path):
    db = tmp_path / "apex.sqlite"
    run_challenge(db, settings(), "mm", "fixed")
    other = run_challenge(db, settings(holdout_first_seed=910000), "mm", "fixed")
    assert other["record"]["tried"]["challengers_on_this_holdout"] == 1
    assert other["record"]["tried"]["evaluations_in_domain"] == 2


@pytest.mark.parametrize(("effect", "outcome"), [(-0.4, "adopt"), (0.4, "reject")])
def test_signals_cash_challenger_known_answers(tmp_path, effect, outcome):
    """A planted negative effect makes 'select nothing' better; a positive one makes it worse."""
    result = run_challenge(tmp_path / "apex.sqlite", settings(), "signals", "cash",
                           {"synthetic_world": 11, "effect": effect})
    record = result["record"]
    assert record["evidence"] == "synthetic" and record["decision"] == "pending-real-data"
    assert record["stats"]["rule_outcome"] == outcome, record["stats"]["reasons"]
    assert result["breakdown"]["mid_cap"]["challenger_mean"] == 0.0
    assert reproduce(tmp_path / "apex.sqlite", result["run_id"])["identical"] is True


def test_signals_identity_is_rejected_and_real_data_is_blocked_without_inputs(tmp_path):
    db = tmp_path / "apex.sqlite"
    result = run_challenge(db, settings(), "signals", "identity", {"synthetic_world": 5})
    assert result["record"]["stats"]["mean_diff"] == 0.0
    assert result["record"]["stats"]["rule_outcome"] == "reject"
    with pytest.raises(ValueError, match="real-data challenge blocked"):
        run_challenge(tmp_path / "empty.sqlite", settings(), "signals", "identity", {})


def test_unknown_names_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown domain"):
        run_challenge(tmp_path / "a.sqlite", settings(), "crypto", "x")
    with pytest.raises(ValueError, match="known: fixed, identity"):
        run_challenge(tmp_path / "a.sqlite", settings(), "mm", "ppo-magic")
    with pytest.raises(ValueError, match="unknown portfolio challenger"):
        run_challenge(tmp_path / "a.sqlite", settings(), "portfolio", "kelly")


def test_cli_lists_and_runs(tmp_path):
    runner = CliRunner()
    listed = runner.invoke(app, ["challenge", "--domain", "mm", "--list",
                                 "--config", str(ROOT / "configs" / "challenge.yaml")])
    assert listed.exit_code == 0, listed.output
    assert set(json.loads(listed.output)["challengers"]) >= {"identity", "fixed"}
    config = tmp_path / "challenge.yaml"
    import yaml

    config.write_text(yaml.safe_dump(settings()), encoding="utf-8")
    ran = runner.invoke(app, ["challenge", "--domain", "mm", "--challenger", "fixed",
                              "--config", str(config), "--db", str(tmp_path / "a.sqlite"),
                              "--decisions-file", str(tmp_path / "D.md")])
    assert ran.exit_code == 0, ran.output
    assert json.loads(ran.output)["decision"] == "reject"
