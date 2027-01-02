"""Walk-forward signal evaluation: planted effect, no effect, look-ahead trap. SYNTHETIC."""

import json
import math
from datetime import UTC, date, datetime

import numpy as np
import pytest

from apex_mm.analytics import evidence as ev
from apex_mm.core import registry
from apex_mm.decision import backtest as bt
from apex_mm.decision.evidence import signal_evidence
from apex_mm.decision.signals import (
    GRIDS,
    LookAheadError,
    Panel,
    check_causal,
    insider_cluster,
    momentum,
)
from apex_mm.signals.synthetic_world import make_world


@pytest.fixture(scope="module")
def config():
    return {**bt.load_config(), "holdout_start": "2018-01-01"}


def small(config, seed, effect, **world):
    source = {"kind": "synthetic", "world": {"seed": seed, "effect": effect, "tickers": 120,
                                             "events": 300, **world}}
    return source


def panel_of(world):
    return Panel.build(world.bars, sorted(world.bars.frames), world.benchmark, world.events)


def flat_panel(days=200, symbols=("AAA", "BBB")):
    """Constant prices, so every change in value is a cost."""
    from apex_mm.signals.synthetic_world import _weekdays

    shape = (days, len(symbols))
    return Panel(_weekdays(date(2020, 1, 1), days), list(symbols), np.full(shape, 50.0),
                 np.full(shape, 50.0), np.full(shape, 50.0), np.full(shape, 1e9),
                 np.full(days, 100.0), [], [])


def test_planted_effect_is_validated_and_reproduces(tmp_path, config):
    db = tmp_path / "apex.sqlite"
    chosen = bt.run_select(db, "insider-cluster", config, small(config, 1, 0.12))
    result = bt.run_holdout(db, chosen["run_id"])
    assert result["verdict"] == "validated" and result["synthetic"]
    # Acceptance after the open loses the first day of the 21-day effect.
    assert abs(result["drift"]["mu_hat"] - 0.12 * 20.5 / 21) < 4 * result["drift"]["se"]
    for run_id in (chosen["run_id"], result["run_id"]):
        registry.reproduce(db, run_id)
    # Synthetic evidence never reaches a real decision.
    assert signal_evidence(db, "insider-cluster")["status"] == "unvalidated"
    with pytest.raises(ValueError, match="already used"):
        bt.run_holdout(db, chosen["run_id"])
    # A different frozen choice on the same holdout is a second look: recorded and tainted.
    other = bt.run_select(db, "insider-cluster", {**config, "slots": 8}, small(config, 1, 0.12))
    again = bt.run_holdout(db, other["run_id"])
    assert again["passes"] and again["contaminated"] and again["verdict"] == "unvalidated"
    assert again["trials"] == 2 * len(GRIDS["insider-cluster"])


@pytest.mark.parametrize("seed", [2, 3])
def test_no_effect_world_is_not_validated(tmp_path, config, seed):
    db = tmp_path / "apex.sqlite"
    chosen = bt.run_select(db, "insider-cluster", config, small(config, seed, 0.0))
    result = bt.run_holdout(db, chosen["run_id"])
    assert result["verdict"] == "unvalidated"
    assert abs(result["drift"]["mu_hat"]) < 4 * result["drift"]["se"]


def test_look_ahead_trap_is_caught():
    world = make_world(5, tickers=60, events=100, days=900, trade_lag_days=10,
                       pre_filing_move=0.3)
    panel = panel_of(world)

    def by_trade_date(p, params):
        scores = np.full(p.adj_open.shape, np.nan)
        for e in p.events:
            day = p.calendar.index(date.fromisoformat(e["trade_date"]))
            scores[day, p.symbols.index(e["ticker"])] = 1.0
        return scores

    def tomorrow(p, params):
        change = np.full(p.adj_open.shape, np.nan)
        change[:-1] = p.adj_close[1:] / p.adj_close[:-1]
        return change

    for cheat in (by_trade_date, tomorrow):
        with pytest.raises(LookAheadError):
            check_causal(cheat, panel, {}, cheat(panel, {}))
    honest = insider_cluster(panel, GRIDS["insider-cluster"][0])
    assert check_causal(insider_cluster, panel, GRIDS["insider-cluster"][0], honest) > 20
    # The trap is real: the cheating signal looks excellent, the honest one does not.
    fake = bt.drift(bt.labels(panel, by_trade_date(panel, {}), 0, 900, 21))
    true = bt.drift(bt.labels(panel, honest, 0, 900, 21))
    assert fake["mu_hat"] > 0.2 > 4 * true["se"] > abs(true["mu_hat"])


def test_signals_are_causal():
    panel = Panel.build(bt.momentum_world(4, 40, 700, 0.8), [f"SYN{j:03d}" for j in range(40)],
                        "SYNBENCH")
    for params in GRIDS["momentum-12-1"]:
        check_causal(momentum, panel, params, momentum(panel, params))


def test_an_event_accepted_exactly_at_the_close_waits_for_the_next_one():
    world = make_world(5, tickers=5, events=3, days=600)
    panel = panel_of(world)
    event = {"ticker": panel.symbols[0], "insiders": 5, "ceo_cfo": True}
    stamp = panel.closes[300].strftime("%Y-%m-%dT%H:%M:%SZ")
    panel.events = [{**event, "accepted_at": stamp}]
    rows = np.nonzero(np.isfinite(insider_cluster(panel, GRIDS["insider-cluster"][0])))[0]
    assert rows.tolist() == [301]


def test_costs_are_charged_once_per_leg(config):
    panel = flat_panel()
    scores = np.full(panel.adj_open.shape, np.nan)
    scores[10, 0] = 1.0
    run = bt.simulate(panel, scores, 0, 200, config)
    costs = bt.Costs(config, 1.0)
    buy, sell = costs.rate("buy", 50.0), costs.rate("sell", 50.0)
    lost = 0.1 * buy + 0.1 * (1 - buy) * sell
    assert run["trades"] == 1
    assert np.prod(1 + run["returns"]) == pytest.approx(1 - lost, abs=1e-12)
    # FX 150 + slippage 5 + half-spread 10, plus the ETF leg at 2 + 2, on the buy.
    assert buy == pytest.approx(169e-4)
    double = bt.simulate(panel, scores, 0, 200, config, 2.0)
    assert double["costs_paid"] / run["costs_paid"] == pytest.approx(2, rel=0.02)


def test_trade_happens_at_the_next_open_and_never_before(config):
    panel = flat_panel()
    panel.adj_open[11:, 0] *= 2  # doubles between the open of day 10 and day 11
    scores = np.full(panel.adj_open.shape, np.nan)
    scores[10, 0] = 1.0  # decided at the close of day 10: buys at the doubled price
    run = bt.simulate(panel, scores, 0, 200, config, multiplier=0.0)
    assert np.prod(1 + run["returns"]) == pytest.approx(1.0)
    early = np.full(scores.shape, np.nan)
    early[9, 0] = 1.0
    gain = bt.simulate(panel, early, 0, 200, config, multiplier=0.0)
    assert np.prod(1 + gain["returns"]) == pytest.approx(1.1)


def test_delisting_is_a_loss_and_not_a_dropped_trade(config):
    panel = flat_panel()
    panel.adj_open[20:, 0] = np.nan
    scores = np.full(panel.adj_open.shape, np.nan)
    scores[10, 0] = 1.0
    run = bt.simulate(panel, scores, 0, 200, config, multiplier=0.0)
    assert np.prod(1 + run["returns"]) == pytest.approx(1 - 0.1 * 0.3)


def test_positions_are_long_only_unlevered_and_closed_inside_the_block(config):
    panel = flat_panel(120, [f"S{i}" for i in range(30)])
    run = bt.simulate(panel, np.ones(panel.adj_open.shape), 0, 120, config)
    assert run["trades"] <= 40 and 0 <= run["exposure"] <= 1
    late = np.full(panel.adj_open.shape, np.nan)
    late[98:] = 1.0  # 120 - 1 - 21 = 98: an exit would fall outside
    assert bt.simulate(panel, late, 0, 120, config)["trades"] == 0
    with pytest.raises(ValueError, match="leverage"):
        import tempfile
        from pathlib import Path

        import yaml

        raw = yaml.safe_load(Path("configs/decision.yaml").read_text(encoding="utf-8"))
        raw["backtest"]["slots"] = 11
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "c.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            bt.load_config(path)


def test_selection_does_not_depend_on_holdout_prices(config):
    source = small(config, 7, 0.05)
    panel, _ = bt.inputs(None, "insider-cluster", source)
    split = bt._split(panel, config)
    before = bt.select("insider-cluster", panel, config)
    panel.adj_open[split:] *= 7
    panel.adj_close[split:] *= 0.1
    panel.bench_open = np.append(panel.bench_open[:split], 3 * panel.bench_open[split:])
    assert json.dumps(bt.select("insider-cluster", panel, config)) == json.dumps(before)


def test_real_data_run_names_every_missing_input(tmp_path, config):
    source = {"kind": "store", "bars": str(tmp_path / "none"), "benchmark": "VTI",
              "start": "2006-01-01", "end": "2026-09-30", "signals_config": "configs/signals.yaml"}
    with pytest.raises(ValueError, match="pending.*VTI.*Form 4"):
        bt.run_select(tmp_path / "a.sqlite", "insider-cluster", config, source)


# --- statistics --------------------------------------------------------------------------

def test_newey_west_matches_hand_calculation():
    x = np.array([1.0, 2.0, 4.0, 3.0])
    e = x - 2.5
    expected = math.sqrt(e @ e + 2 * 0.5 * (e[1:] @ e[:-1])) / 4
    assert ev.newey_west_se(x, 1) == pytest.approx(expected)
    assert ev.newey_west_se(x, 0) == pytest.approx(x.std() / 2)


def test_block_bootstrap_covers_the_mean_of_dependent_data():
    rng, hits = np.random.default_rng(0), 0
    for seed in range(200):
        noise = rng.normal(size=520)
        x = np.convolve(noise, np.ones(21) / 21, "valid")  # 21-day overlap
        interval = ev.mean_interval(x, 42, 400, seed)
        hits += interval["lo"] <= 0 <= interval["hi"]
    assert 0.84 <= hits / 200 <= 0.98


def test_deflated_sharpe_falls_with_more_trials():
    rng = np.random.default_rng(0)
    trials = rng.normal(0, 0.05, 100)
    few = ev.deflated_sharpe(0.1, 1000, 0, 3, trials[:5])
    many = ev.deflated_sharpe(0.1, 1000, 0, 3, trials)
    single = ev.deflated_sharpe(0.1, 1000, 0, 3, [0.1])
    assert single > few > many
    # One trial and normal returns: the usual one-sided test of a Sharpe ratio.
    assert single == pytest.approx(0.99920, abs=2e-4)


def test_expected_maximum_of_noise_trials():
    rng = np.random.default_rng(1)
    draws = rng.normal(0, 1, (4000, 50))
    simulated = draws.max(axis=1).mean()
    assert ev.expected_max_sharpe(draws[0] / draws[0].std(ddof=1)) == pytest.approx(simulated,
                                                                                    rel=0.02)


def test_minimum_track_record_known_value():
    # Bailey-Lopez de Prado: (1 + SR^2/2) (z/SR)^2 + 1 for normal returns.
    assert ev.minimum_track_record(0.1, 0, 3) == pytest.approx(1 + 1.005 * (1.6448536 / 0.1) ** 2)
    assert ev.minimum_track_record(-0.1, 0, 3) == math.inf


def test_brier_and_coverage():
    out = ev.brier([0.1, 0.1, 0.9, 1.0], [0, 0, 1, 1])
    assert out["brier"] == pytest.approx((0.01 * 3) / 4)
    assert [r["n"] for r in out["reliability"]] == [2, 2]
    assert ev.interval_coverage([0, 0], [1, 1], [0.5, 2])["coverage"] == 0.5
    assert ev.max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(0.5)


def test_mark_active_needs_a_fresh_signal(tmp_path, monkeypatch):
    from apex_mm.decision import signals

    world = make_world(5, tickers=20, events=30, days=600)
    panel = panel_of(world)
    params = GRIDS["insider-cluster"][0]
    row, j = (int(x[0]) for x in np.nonzero(np.isfinite(insider_cluster(panel, params))))
    monkeypatch.setattr(bt, "inputs", lambda *a: (panel, {}))
    monkeypatch.setattr(registry, "load_run", lambda *a: {
        "config": {"source": {}, "frozen": params}})
    entry = {"signal": "insider-cluster", "status": "validated", "holdout_run_id": "x"}

    def active(moment):
        return signals.mark_active([entry], panel.symbols[j], moment, tmp_path, tmp_path)[0][
            "active"]

    after = panel.closes[row].replace(minute=30)
    assert active(after) and not active(panel.closes[row])
    assert not active(panel.closes[row + 1].replace(minute=30))
    assert not active(datetime(2030, 1, 1, tzinfo=UTC))
