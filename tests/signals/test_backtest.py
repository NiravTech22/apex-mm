"""M6: signal backtest engine. All price data here is SYNTHETIC (generated or hand-built).

Known-answer gates: a planted effect is recovered inside its interval; null
worlds reject at about the nominal rate; the look-ahead trap separates trade-date
dating (fake edge) from acceptance dating (none).
"""

import json
import math
import os
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sstats
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.core.registry import reproduce
from apex_mm.data import insider_store
from apex_mm.data.providers.bars import AlpacaDailyBars, BarsError, CSVBarStore
from apex_mm.data.providers.edgar import DirectorySource
from apex_mm.data.reference import SecurityMaster, shares_from_companyfacts
from apex_mm.signals.backtest import Backtest, clustered_stats, find, merged_config
from apex_mm.signals.backtest_run import latest_backtest, run_backtest
from apex_mm.signals.events import events_from_store, purchase_activity
from apex_mm.signals.pipeline import load_settings
from apex_mm.signals.synthetic_world import FrameBars, make_world

ROOT = Path(__file__).parents[2]
EDGAR = ROOT / "tests" / "fixtures" / "synthetic" / "edgar"
GATE = os.environ.get("APEX_HYPOTHESIS_PROFILE") == "gate"
COST = 0.0025
ONE_HORIZON = {"horizon": 21, "reference": "benchmark", "bucket": "all", "alpha": 0.05}


def run(world, **config):
    base = {"holdout_start": world.calendar[int(len(world.calendar) * 0.72)].isoformat()}
    return Backtest(world.events, world.bars, world.benchmark, world.master, world.activity,
                    {**base, **config}).run()


def stat(result, split="pre_holdout", horizon=21, reference="benchmark", bucket="all", delay=0):
    return find(result["results"], split=split, horizon=horizon, reference=reference,
                bucket=bucket, delay=delay)


# --- statistics with analytic answers -------------------------------------------------------

def test_clustered_t_matches_hand_computation():
    x = [1.0, 2.0, 3.0, 4.0]
    out = clustered_stats(x, ["a", "a", "b", "b"], 0, np.random.default_rng(0))
    # mean 2.5; month residual sums -2 and +2; V = G/(G-1) * 8 / n^2 = 2 * 8 / 16 = 1.
    assert out["mean"] == 2.5 and out["median"] == 2.5 and out["hit_rate"] == 1.0
    assert out["t_clustered"] == pytest.approx(2.5)
    assert out["p_value"] == pytest.approx(2 * sstats.t.sf(2.5, 1))
    assert (out["n"], out["months"]) == (4, 2)


def test_bootstrap_resamples_whole_months():
    # Two months with constant values: every resample mean is a mix of 0 and 10 by month.
    out = clustered_stats([0.0] * 5 + [10.0] * 5, ["m1"] * 5 + ["m2"] * 5, 500,
                          np.random.default_rng(1))
    assert out["ci_lo"] == 0.0 and out["ci_hi"] == 10.0


def test_degenerate_samples_report_no_inference():
    out = clustered_stats([0.01], ["m"], 100, np.random.default_rng(0))
    assert out["mean"] == 0.01 and out["p_value"] is None and out["ci_lo"] is None


# --- timing ------------------------------------------------------------------------------

def _hand_world():
    calendar = [date(2024, 1, d) for d in (2, 3, 4, 5, 8, 9, 10, 11, 12, 16, 17, 18)]
    n = len(calendar)
    opens = 100 * 1.01 ** np.arange(n)
    frames = {
        "BENCH": pd.DataFrame({"symbol": "BENCH", "open": 100.0, "close": 100.0,
                               "adj_open": 100.0, "adj_close": 100.0, "volume": 1.0},
                              index=pd.Index(calendar, name="date")),
        "AAA": pd.DataFrame({"symbol": "AAA", "open": opens, "close": opens, "adj_open": opens,
                             "adj_close": opens, "volume": 1.0},
                            index=pd.Index(calendar, name="date")),
    }
    # AAA has no bar on 2024-01-09 (a halt): entry falls through to the next bar.
    frames["AAA"] = frames["AAA"].drop(date(2024, 1, 9))
    master = SecurityMaster(static={"AAA": {"sector": "X", "exchange": "T"}})
    master.add_shares("AAA", calendar[0], 1e8)
    return FrameBars(frames), master, calendar, opens


def _event(accepted, ticker="AAA", event_id="e1"):
    return {"event_id": event_id, "ticker": ticker, "accepted_at": accepted,
            "trade_date": "2024-01-02", "insiders": 3, "ceo_cfo": True,
            "opportunistic_only": False}


CONFIG = {"horizons": [2], "delays": [0, 1], "holdout_start": "2025-01-01", "bootstrap": 0,
          "permutations": 0, "placebo_peers": 0, "cost_bps": 0,
          "primary": {"horizon": 2, "reference": "benchmark", "bucket": "all", "alpha": 0.05}}


@pytest.mark.parametrize("accepted, delay, entry, exit_", [
    ("2024-01-03T14:29:00Z", 0, "2024-01-03", "2024-01-05"),  # 09:29 ET: that morning's open
    ("2024-01-03T14:30:00Z", 0, "2024-01-04", "2024-01-08"),  # exactly 09:30 ET: next open
    ("2024-01-03T23:00:00Z", 0, "2024-01-04", "2024-01-08"),  # after the close
    ("2024-01-03T23:00:00Z", 1, "2024-01-05", "2024-01-10"),  # +1 day; exit skips the halt
    ("2024-01-06T15:00:00Z", 0, "2024-01-08", "2024-01-10"),  # weekend: Monday open; skip halt
])
def test_entry_is_first_open_strictly_after_acceptance(accepted, delay, entry, exit_):
    bars, master, _, _ = _hand_world()
    result = Backtest([_event(accepted)], bars, "BENCH", master, {}, CONFIG).run()
    row = next(r for r in result["event_returns"] if r["delay"] == delay)
    assert (row["entry_date"], row["exit_date"]) == (entry, exit_)
    opens = bars.bars("AAA")["adj_open"]
    expected = opens[date.fromisoformat(exit_)] / opens[date.fromisoformat(entry)] - 1
    assert row["gross_return"] == pytest.approx(expected)
    assert row["abnormal_benchmark"] == pytest.approx(expected)  # flat benchmark, zero cost


def test_costs_are_charged_once_per_event():
    bars, master, _, _ = _hand_world()
    result = Backtest([_event("2024-01-03T23:00:00Z")], bars, "BENCH", master, {},
                      {**CONFIG, "cost_bps": 25}).run()
    row = result["event_returns"][0]
    assert row["net_return"] == pytest.approx(row["gross_return"] - 0.0025)


def test_drops_are_counted_by_reason():
    bars, master, _, _ = _hand_world()
    events = [_event("2024-01-03T23:00:00Z"),
              _event("2024-01-04T23:00:00Z", event_id="e2"),          # cooldown
              _event("2024-01-03T23:00:00Z", "NOPRICE", "e3"),        # no bars
              _event("2024-01-17T23:00:00Z", event_id="e4")]          # runs off the end
    result = Backtest(events, bars, "BENCH", master, {}, CONFIG).run()
    dropped = result["dropped"]
    assert dropped["pre_holdout|h2|d0|cooldown (overlaps earlier event)"] == 1
    assert dropped["pre_holdout|h2|d0|no price data for ticker"] == 1
    assert dropped["pre_holdout|h2|d0|insufficient forward data"] == 1
    assert result["event_count"]["pre_holdout"] == 1


# --- known-answer worlds ------------------------------------------------------------------

def test_planted_effect_is_recovered_inside_its_interval():
    world = make_world(7, effect=0.04)
    truth = world.expected_abnormal(21) - COST
    result = run(world)
    for reference in ("benchmark", "placebo"):
        row = stat(result, reference=reference)
        assert row["n"] > 250
        assert row["ci_lo"] <= truth <= row["ci_hi"], (reference, row, truth)
        assert row["p_value"] < 0.001
    assert result["permutation"][0]["p_value_one_sided"] < 0.01


def test_planted_effect_interval_coverage_across_seeds():
    seeds = range(100, 140 if GATE else 112)
    covered, estimates = [], []
    for seed in seeds:
        world = make_world(seed, effect=0.04, tickers=160, days=1800, events=260)
        row = stat(run(world, permutations=0, placebo_peers=0, bootstrap=400, horizons=[21],
                       delays=[0], primary=ONE_HORIZON))
        truth = world.expected_abnormal(21) - COST
        covered.append(row["ci_lo"] <= truth <= row["ci_hi"])
        estimates.append(row["mean"] - truth)
    assert np.mean(covered) >= (0.85 if GATE else 0.75)
    assert abs(np.mean(estimates)) < 0.004  # unbiased on average


def test_null_worlds_reject_at_about_the_nominal_rate():
    seeds = range(1000, 1400 if GATE else 1080)
    rejections = []
    for seed in seeds:
        world = make_world(seed, tickers=120, days=1500, events=220, extra_buys=0)
        row = stat(run(world, permutations=0, placebo_peers=0, bootstrap=0, cost_bps=0,
                       horizons=[21], delays=[0], primary=ONE_HORIZON))
        rejections.append(row["p_value"] < 0.05)
    rate = float(np.mean(rejections))
    assert 0.01 <= rate <= 0.10, rate


def test_null_world_reports_no_significant_effect():
    result = run(make_world(3))
    for reference in ("benchmark", "placebo"):
        row = stat(result, reference=reference)
        assert row["ci_lo"] <= -COST <= row["ci_hi"]  # truth: zero gross, minus cost
    assert result["permutation"][0]["p_value_one_sided"] > 0.05


def test_look_ahead_trap():
    world = make_world(21, trade_lag_days=4, pre_filing_move=0.05)
    honest = stat(run(world))
    leaky = stat(run(world, date_by="trade_date"))
    assert honest["ci_lo"] <= -COST <= honest["ci_hi"] and honest["p_value"] > 0.05
    assert leaky["p_value"] < 0.001 and leaky["ci_lo"] > 0.02  # the fake edge
    assert leaky["ci_lo"] <= math.exp(0.05) - 1 - COST <= leaky["ci_hi"]


def test_trade_date_dating_may_not_touch_the_holdout():
    with pytest.raises(ValueError, match="look-ahead"):
        merged_config({"date_by": "trade_date", "include_holdout": True})


# --- holdout discipline --------------------------------------------------------------------

def test_pre_holdout_results_never_read_holdout_prices():
    world = make_world(5, effect=0.03, tickers=120, days=1500, events=200)
    cut = world.calendar[1100]
    clean = run(world, holdout_start=cut.isoformat())
    for frame in world.bars.frames.values():  # wreck every price on/after the cut
        later = frame.index >= cut
        frame.loc[later, ["adj_open", "open", "close", "adj_close"]] *= 7.0
    wrecked = run(world, holdout_start=cut.isoformat())
    with_holdout = run(world, holdout_start=cut.isoformat(), include_holdout=True)
    def pre(result):
        return [x for x in result["results"] if x["split"] == "pre_holdout"]

    assert pre(clean) == pre(wrecked) == pre(with_holdout)
    assert all(r["exit_date"] < cut.isoformat() for r in clean["event_returns"])
    assert not clean["primary"]["holdout_evaluated"] and clean["primary"]["supports_signal"] is None


def test_holdout_is_evaluated_once_per_frozen_configuration(tmp_path):
    db = tmp_path / "apex.sqlite"
    world = {"seed": 9, "tickers": 80, "days": 900, "events": 120, "start": "2015-01-05"}
    source = {"kind": "synthetic", "world": world}
    cheap = {"holdout_start": "2017-06-01", "bootstrap": 200, "permutations": 50,
             "placebo_peers": 2}
    first = run_backtest(db, {**cheap, "include_holdout": True}, source)
    assert first["holdout_evaluated"] and first["trials"]["holdout_evaluations_on_this_data"] == 1
    with pytest.raises(ValueError, match="already evaluated"):
        run_backtest(db, {**cheap, "include_holdout": True}, source)
    in_sample = run_backtest(db, {**cheap, "cost_bps": 50}, source)  # new config, no holdout
    assert in_sample["trials"] == {"configurations_on_this_data": 2,
                                   "backtest_runs_on_this_data": 2,  # refusal is not a run
                                   "holdout_evaluations_on_this_data": 1}
    # Synthetic runs never count as evidence for downstream consumers.
    assert latest_backtest(db) is None
    assert latest_backtest(db, real_only=False)["run"]["id"] == in_sample["run_id"]


def test_synthetic_backtest_run_reproduces(tmp_path):
    db = tmp_path / "apex.sqlite"
    source = {"kind": "synthetic", "world": {"seed": 4, "tickers": 60, "days": 700,
                                             "events": 80, "start": "2015-01-05"}}
    result = run_backtest(db, {"holdout_start": "2016-09-01", "bootstrap": 100,
                               "permutations": 20, "placebo_peers": 2}, source)
    assert reproduce(db, result["run_id"])["identical"] is True


# --- events from the insider store (synthetic Form 4 fixtures) ------------------------------

def _fixture_store(tmp_path, *folders):
    db = tmp_path / "apex.sqlite"
    for folder in folders:
        insider_store.ingest(db, DirectorySource(EDGAR / folder).filings(date(2026, 1, 1)))
    return db


def test_events_from_store_fire_at_the_completing_filing(tmp_path):
    db = _fixture_store(tmp_path, "submissions", "extra")
    settings = load_settings(ROOT / "configs" / "signals.yaml")
    with insider_store.open_store(db) as connection:
        events = events_from_store(connection, settings, datetime(2026, 1, 1, tzinfo=UTC),
                                   datetime(2026, 12, 31, tzinfo=UTC))
        before = events_from_store(connection, settings, datetime(2026, 1, 1, tzinfo=UTC),
                                   datetime(2026, 3, 11, 21, 59, 59, tzinfo=UTC))
        activity = purchase_activity(connection, settings, datetime(2026, 12, 31, tzinfo=UTC))
    # Third distinct buyer (Poe Casey, $52,000) completes 3 insiders and $404,000 >= $250,000.
    assert [(e["ticker"], e["accepted_at"], e["insiders"], e["total_value"]) for e in events] == [
        ("SYNW", "2026-03-11T22:00:00Z", 3, "404000.00")]
    assert events[0]["trade_date"] == "2026-03-10" and events[0]["ceo_cfo"] is True
    assert before == []  # one second earlier there is no event
    assert "2026-03-11T22:00:00Z" in activity["SYNW"]


def _bars_for(directory: Path, tickers: list[str], start="2026-01-02", days=400):
    store = CSVBarStore(directory)
    calendar = pd.bdate_range(start, periods=days).date
    rng = np.random.default_rng(0)
    for ticker in tickers:
        path = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        store.write(ticker, pd.DataFrame({"date": calendar, "symbol": ticker, "open": path,
                                          "close": path, "adj_open": path, "adj_close": path,
                                          "volume": 1e6}))
    return store


def test_store_backtest_reproduces_and_fails_loudly_when_inputs_change(tmp_path):
    db = _fixture_store(tmp_path, "submissions")
    _bars_for(tmp_path / "bars", ["SYNW", "PEER", "IJH"])
    (tmp_path / "securities.csv").write_text(
        "ticker,sector,exchange\nSYNW,Industrials,XNYS\nPEER,Industrials,XNYS\n", encoding="utf-8")
    (tmp_path / "shares.csv").write_text(
        "date,ticker,shares_outstanding\n2025-12-01,SYNW,100000000\n2025-12-01,PEER,90000000\n",
        encoding="utf-8")
    source = {"kind": "store", "signals_config": str(ROOT / "configs" / "signals.yaml"),
              "bars": str(tmp_path / "bars"), "benchmark": "IJH",
              "securities": str(tmp_path / "securities.csv"),
              "shares": str(tmp_path / "shares.csv"), "start": "2026-01-01", "end": "2026-06-30"}
    config = {"horizons": [21], "delays": [0], "bootstrap": 50, "permutations": 20,
              "holdout_start": "2027-06-01",
              "primary": {"horizon": 21, "reference": "benchmark", "bucket": "all"}}
    result = run_backtest(db, config, source)
    rows = result["result"]["event_returns"]
    assert [(r["ticker"], r["entry_date"], r["placebo_peers"]) for r in rows] == [
        ("SYNW", "2026-03-12", ["PEER"])]
    assert result["synthetic"] is False
    assert reproduce(db, result["run_id"])["identical"] is True
    insider_store.ingest(db, DirectorySource(EDGAR / "extra").filings(date(2026, 1, 1)))
    with pytest.raises(ValueError, match="insider_store snapshot changed"):
        reproduce(db, result["run_id"])


def test_store_backtest_without_data_names_the_blocker(tmp_path):
    db = tmp_path / "empty.sqlite"
    (tmp_path / "securities.csv").write_text("ticker,sector,exchange\n", encoding="utf-8")
    source = {"kind": "store", "signals_config": str(ROOT / "configs" / "signals.yaml"),
              "bars": str(tmp_path / "bars"), "benchmark": "IJH",
              "securities": str(tmp_path / "securities.csv"), "start": "2006-01-01",
              "end": "2026-09-30"}
    with pytest.raises(ValueError, match="blocked") as caught:
        run_backtest(db, {}, source)
    message = str(caught.value)
    assert "no Form 4 filings" in message and "benchmark IJH" in message


def test_cli_writes_a_generated_report(tmp_path):
    config = tmp_path / "backtest.yaml"
    config.write_text(json.dumps({
        "backtest": {"bootstrap": 100, "permutations": 20, "placebo_peers": 2},
        "synthetic": {"tickers": 60, "days": 700, "events": 80, "start": "2015-01-05",
                      "holdout_start": "2016-09-01"}}), encoding="utf-8")
    report = tmp_path / "SIGNAL_BACKTEST.md"
    out = CliRunner().invoke(app, ["signals", "backtest", "--config", str(config),
                                   "--synthetic-world", "8", "--effect", "0.03",
                                   "--db", str(tmp_path / "apex.sqlite"), "--report", str(report)])
    assert out.exit_code == 0, out.output
    text = report.read_text(encoding="utf-8")
    summary = json.loads(out.output)
    assert "SYNTHETIC DATA" in text and summary["run_id"] in text
    assert "Holdout not evaluated" in text and "## Limitations" in text


# --- bars and reference data ---------------------------------------------------------------

def test_bar_store_round_trip_and_validation(tmp_path):
    store = _bars_for(tmp_path, ["AAA"], days=5)
    frame = store.bars("AAA")
    assert list(frame.columns) == ["symbol", "open", "close", "adj_open", "adj_close", "volume"]
    assert isinstance(frame.index[0], date) and store.bars("ZZZ") is None
    bad = tmp_path / "BAD.csv"
    bad.write_text("date,symbol,open,close,adj_open,adj_close,volume\n"
                   "2026-01-02,BAD,1,1,-1,1,1\n", encoding="utf-8")
    with pytest.raises(BarsError, match="positive"):
        store.bars("BAD")


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout, allow_redirects, headers):
        self.calls.append((url, dict(params)))
        scale = 1.0 if params["adjustment"] == "raw" else 0.5
        if "page_token" not in params:
            return FakeResponse(200, {"bars": {"AAA": [
                {"t": "2026-01-02T05:00:00Z", "o": 10 * scale, "c": 11 * scale, "v": 100}]},
                "next_page_token": "p2"})
        return FakeResponse(200, {"bars": {"AAA": [
            {"t": "2026-01-05T05:00:00Z", "o": 12 * scale, "c": 13 * scale, "v": 200}]},
            "next_page_token": None})


def test_alpaca_daily_bars_merges_raw_and_adjusted_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    session = FakeSession()
    store = CSVBarStore(tmp_path)
    AlpacaDailyBars(store, session=session).fetch("aaa", date(2026, 1, 1), date(2026, 1, 31))
    frame = store.bars("AAA")
    assert frame["open"].tolist() == [10.0, 12.0] and frame["adj_open"].tolist() == [5.0, 6.0]
    assert {c[1]["adjustment"] for c in session.calls} == {"raw", "all"}
    assert all(c[0] == "https://data.alpaca.markets/v2/stocks/bars" for c in session.calls)


def test_alpaca_requires_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    with pytest.raises(BarsError, match="APCA_API_KEY_ID"):
        AlpacaDailyBars(CSVBarStore(tmp_path), session=FakeSession()).fetch(
            "AAA", date(2026, 1, 1), date(2026, 1, 2))


def test_companyfacts_shares_are_dated_when_filed():
    facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2025-03-31", "val": 100, "filed": "2025-05-01", "form": "10-Q"},
        {"end": "2025-06-30", "val": 120, "filed": "2025-08-01", "form": "10-Q"},
    ]}}}}}
    rows = shares_from_companyfacts(json.dumps(facts).encode(), "aaa")
    assert rows == [(date(2025, 5, 1), "AAA", 100.0), (date(2025, 8, 1), "AAA", 120.0)]
    master = SecurityMaster()
    for day, ticker, value in rows:
        master.add_shares(ticker, day, value)
    assert master.shares_on("AAA", date(2025, 7, 31)) == 100.0  # period ended, not yet filed
    assert master.shares_on("AAA", date(2025, 8, 1)) == 120.0
    assert master.shares_on("AAA", date(2025, 4, 30)) is None


def test_market_cap_is_point_in_time_and_rejects_stale_prices(tmp_path):
    store = _bars_for(tmp_path, ["AAA"], start="2026-01-02", days=10)
    master = SecurityMaster()
    master.add_shares("AAA", date(2026, 1, 1), 1000.0)
    close = store.bars("AAA")["close"]
    assert master.market_cap("AAA", date(2026, 1, 3), store) == pytest.approx(1000 * close.iloc[0])
    assert master.market_cap("AAA", date(2026, 2, 28), store) is None  # last bar > 7 days old
