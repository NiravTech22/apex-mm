"""W1 layers L0/L1: point-in-time features, purged folds and known-answer comparisons.

All prices and insider data here are SYNTHETIC (generated worlds or Form 4 fixtures).
"""

import copy
import json
import math
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from apex_mm.challenge.harness import run_challenge
from apex_mm.cli import app
from apex_mm.core.config import load_config
from apex_mm.core.registry import reproduce
from apex_mm.data import insider_store
from apex_mm.data.providers.edgar import DirectorySource
from apex_mm.signals import layers
from apex_mm.signals.backtest import Panel, utc
from apex_mm.signals.events import events_from_store
from apex_mm.signals.features import TrackRecord, build_features, formula_score
from apex_mm.signals.form4_parser import EASTERN
from apex_mm.signals.insider_world import make_insider_world
from apex_mm.signals.layer_study import run_study, walk_forward_study
from apex_mm.signals.pipeline import load_settings
from apex_mm.signals.purchases import purchases_from_store
from apex_mm.signals.synthetic_world import FrameBars
from apex_mm.signals.walkforward import assert_purged, folds

ROOT = Path(__file__).parents[2]
EDGAR = ROOT / "tests" / "fixtures" / "synthetic" / "edgar"
SETTINGS = load_settings(ROOT / "configs" / "signals.yaml")
LAYERS = load_config(ROOT / "configs" / "layers.yaml")
SMALL = {"tickers": 40, "days": 900, "events": 80, "lone_rate": 8.0}
LONG = {"days": 5040, "events": 2400, "start": "2004-01-01", "holdout_start": "2014-01-01"}
PLANTED = {"skill_effect": 0.3, "lone_skill_effect": 0.15, "distance_effect": 0.6}


def features(world):
    return build_features(world.events, world.purchases, world.bars, world.benchmark,
                          world.master, SETTINGS, LAYERS["features"])


# --- no look-ahead ---------------------------------------------------------------------------

def _perturbed_after(world, moment: datetime, seed: int):
    """Scramble every price that is not public before `moment`; drop later purchases."""
    day = moment.astimezone(EASTERN).date()
    rng = np.random.default_rng(seed)
    frames = {}
    for name, frame in world.bars.frames.items():
        frame = frame.copy()
        later = np.array([d > day for d in frame.index])
        today = np.array([d >= day for d in frame.index])
        for column in ("open", "adj_open"):
            frame.loc[later, column] *= rng.uniform(0.5, 2.0, later.sum())
        for column in ("close", "adj_close", "volume"):
            frame.loc[today, column] *= rng.uniform(0.5, 2.0, today.sum())
        frames[name] = frame
    text = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    purchases = [p for p in world.purchases if p["accepted_at"] <= text]
    return FrameBars(frames), purchases


def test_features_ignore_everything_after_the_decision_moment():
    world = make_insider_world(5, **SMALL, **PLANTED)
    full = features(world)
    for event in world.events[10::15]:
        bars, purchases = _perturbed_after(world, utc(event["accepted_at"]), 7)
        alone = build_features([event], purchases, bars, world.benchmark, world.master, SETTINGS,
                               LAYERS["features"])
        assert alone[event["event_id"]] == full[event["event_id"]], event["event_id"]


def test_track_record_counts_only_realized_outcomes_and_shrinks_luck():
    world = make_insider_world(2, **SMALL)
    panel = Panel(world.bars, world.benchmark)
    purchase = world.purchases[0]
    track = TrackRecord([purchase], panel, 21)
    realized_at, value = TrackRecord.outcome(purchase, panel, 21)
    assert track.owner(purchase["owner_id"], realized_at) == []  # not strictly before
    assert track.owner(purchase["owner_id"], realized_at + timedelta(seconds=1)) == [value]
    # One huge winner among a flat population: shrinkage k=5 keeps the insider near the prior.
    lucky = dict(purchase, owner_id="LUCKY")
    others = [dict(p, owner_id=f"O{i}") for i, p in enumerate(world.purchases[1:200])]
    world_track = TrackRecord([lucky, *others], panel, 21)
    moment = max(t for t in world_track.times) + timedelta(days=1)
    n, pop_mean, _ = world_track.population(moment)
    own = world_track.owner("LUCKY", moment)
    shrunk = (len(own) * np.mean(own) + 5 * pop_mean) / (len(own) + 5)
    assert n > 100 and len(own) == 1
    assert abs(shrunk - pop_mean) == pytest.approx(abs(own[0] - pop_mean) / 6)


def test_formula_score_halves_over_the_half_life():
    moment = datetime(2020, 6, 1, 20, tzinfo=UTC)
    purchase = {"owner_id": "A", "roles": ["ceo"], "value": 100.0, "code": "P",
                "accepted_at": (moment - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    config = {"formula": {"half_life_days": 90.0, "size_cap": 5.0,
                          "transaction_weights": {"P": 1.0}}}
    weights = SETTINGS["scoring"]["role_weights"]
    assert formula_score([purchase], {}, moment, weights, config) == pytest.approx(0.5)
    earlier = dict(purchase, value=20.0, accepted_at="2019-01-01T20:00:00Z")
    assert formula_score([purchase], {"A": [earlier, purchase]}, moment, weights,
                         config) == pytest.approx(0.5 * 5.0)  # size ratio 5, at the cap


def test_walk_forward_study_never_reads_the_holdout():
    world_params = {**SMALL, "events": 120, "days": 1400, **PLANTED}
    holdout = "2016-06-01"
    backtest = {"holdout_start": holdout, "cost_bps": 25.0}
    config = copy.deepcopy(LAYERS) | {"rule": {"bootstrap": 200}}
    config["study"] = {"bucket": "all", "horizon": 21}
    config["folds"] = {"folds": 3}
    world = make_insider_world(9, **world_params)

    def inputs(bars, events, purchases):
        return {"events": events, "purchases": purchases, "bars": bars,
                "benchmark": world.benchmark, "master": world.master,
                "activity": world.activity, "settings": SETTINGS, "world": world}

    base = walk_forward_study(inputs(world.bars, world.events, world.purchases), backtest, config)
    cut = datetime.combine(date.fromisoformat(holdout), datetime.min.time(), EASTERN)
    bars, purchases = _perturbed_after(world, cut.astimezone(UTC) - timedelta(seconds=1), 3)
    events = [e for e in world.events if e["accepted_at"] < "2016-06-01"]
    again = walk_forward_study(inputs(bars, events, purchases), backtest, config)
    assert base["events_pre_holdout"] > 50
    assert json.dumps(base, sort_keys=True) == json.dumps(again, sort_keys=True)


# --- purged folds ----------------------------------------------------------------------------

@given(st.lists(st.tuples(st.integers(0, 3000), st.integers(0, 90)), min_size=12, max_size=80),
       st.sampled_from(["walk_forward", "purged_kfold"]), st.integers(2, 6),
       st.integers(0, 20))
def test_folds_are_disjoint_purged_and_embargoed(samples, scheme, k, embargo):
    origin = datetime(2010, 1, 1, tzinfo=UTC)
    times = [origin + timedelta(days=t) for t, _ in samples]
    ends = [origin + timedelta(days=t + length) for t, length in samples]
    config = {"scheme": scheme, "folds": k, "embargo_days": embargo, "min_train_share": 0.3}
    seen = []
    for train, test in folds(times, ends, config):
        assert not set(train) & set(test)
        assert_purged(times, ends, train, test, embargo if scheme == "purged_kfold" else 0)
        if scheme == "walk_forward":
            start = min(times[i] for i in test)
            assert all(ends[i] < start for i in train)
        seen.extend(test.tolist())
    assert len(seen) == len(set(seen))


def test_fold_inputs_are_validated():
    now = datetime(2020, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="ends before"):
        folds([now], [now - timedelta(days=1)])
    with pytest.raises(ValueError, match="unknown fold scheme"):
        folds([now], [now], {"scheme": "random"})


# --- layers ----------------------------------------------------------------------------------

def test_l1_is_an_exact_decomposition_fitted_on_training_features_only():
    world = make_insider_world(4, **SMALL)
    feats = features(world)
    ids = sorted(feats)
    train, test = ids[: len(ids) // 2], ids[len(ids) // 2:]
    scorer = layers.fit("l1", [feats[i] for i in train], LAYERS["layers"])
    for i in test:
        terms = scorer.decompose(feats[i])
        assert math.isclose(sum(terms.values()), scorer.score(feats[i]))
    changed = {i: {k: (v * 100 if v is not None else v) for k, v in feats[i].items()}
               for i in test}
    refit = layers.fit("l1", [feats[i] for i in train], LAYERS["layers"])
    assert refit.to_dict() == scorer.to_dict()  # test-set features never enter the fit
    assert layers.select(scorer, {**feats, **changed}, train) == layers.select(scorer, feats,
                                                                                 train)
    with pytest.raises(ValueError, match="unknown layer"):
        layers.spec("l9")


def test_store_purchases_and_event_members_line_up(tmp_path):
    db = tmp_path / "apex.sqlite"
    for folder in ("submissions", "extra"):
        insider_store.ingest(db, DirectorySource(EDGAR / folder).filings(date(2026, 1, 1)))
    end = datetime(2026, 12, 31, tzinfo=UTC)
    with insider_store.open_store(db) as connection:
        events = events_from_store(connection, SETTINGS, datetime(2026, 1, 1, tzinfo=UTC), end)
        purchases = purchases_from_store(connection, SETTINGS, end)
    ids = {p["id"] for p in purchases}
    assert events and all(set(e["members"]) <= ids for e in events)
    members = [p for p in purchases if p["id"] in set(events[0]["members"])]
    assert len({p["owner_id"] for p in members}) == events[0]["insiders"]
    assert all(p["accepted_at"] <= events[0]["accepted_at"] for p in members)
    assert {p["status"] for p in purchases} <= {"routine", "opportunistic"}


@pytest.mark.parametrize(("params", "outcome"), [({}, "reject"), (PLANTED, "adopt")])
def test_l1_against_l0_known_answers(params, outcome):
    """Null world: L1 does not beat L0. Feature world (planted skill, routine dilution and
    52-week-high depth): L1 does. One fixed seed each; rates are in docs/PROGRESS.md."""
    settings = load_config(ROOT / "configs" / "challenge.yaml")
    settings["signals"]["backtest_config"] = str(ROOT / "configs" / "backtest.yaml")
    settings["signals"]["layers_config"] = str(ROOT / "configs" / "layers.yaml")
    settings["rule"]["bootstrap"] = 1000
    db = Path(tempfile.mkdtemp(dir=ROOT / "artifacts" / "pytest-temp")) / "a.sqlite"
    result = run_challenge(db, settings, "signals", "l1",
                           {"synthetic_world": 1000, "world": "insider",
                            "world_params": {**LONG, **params}}, None, "l0_cluster")
    record = result["record"]
    assert record["decision"] == "pending-real-data" and not record["baseline_is_champion"]
    assert record["stats"]["rule_outcome"] == outcome, record["stats"]["reasons"]
    assert reproduce(db, result["run_id"])["identical"] is True


def test_layer_challengers_need_transaction_level_data(tmp_path):
    settings = load_config(ROOT / "configs" / "challenge.yaml")
    with pytest.raises(ValueError, match="transaction-level"):
        run_challenge(tmp_path / "a.sqlite", settings, "signals", "l1",
                      {"synthetic_world": 1, "world": "clusters"})


def test_walkforward_cli_and_reproduction(tmp_path):
    runner = CliRunner()
    out = runner.invoke(app, ["signals", "walkforward", "--synthetic-world", "4",
                              "--world-param", "events=300", "--world-param", "tickers=80",
                              "--config", str(ROOT / "configs" / "backtest.yaml"),
                              "--layers", str(ROOT / "configs" / "layers.yaml"),
                              "--db", str(tmp_path / "a.sqlite")])
    assert out.exit_code == 0, out.output
    result = json.loads(out.output)
    assert result["synthetic"] is True and result["chosen_l0"] in ("l0_cluster", "l0_formula")
    assert {c["challenger"] for c in result["comparisons"]} == {"l0_cluster", "l0_formula", "l1",
                                                                 "l2"}
    assert result["better_of_l0_l1"] in ("l0_cluster", "l0_formula", "l1")
    assert reproduce(tmp_path / "a.sqlite", result["run_id"])["identical"] is True


def test_real_data_layer_study_names_its_blockers(tmp_path):
    with pytest.raises(ValueError, match="real-data layers blocked"):
        run_study(tmp_path / "empty.sqlite", load_config(ROOT / "configs" / "backtest.yaml"),
                  str(ROOT / "configs" / "layers.yaml"), {})
