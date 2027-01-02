"""Paper trading, alerts, reconciliation and the decision page. SYNTHETIC data, no network."""

import json
import math
import os
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from apex_mm.config import settings
from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision import paper as tickets
from apex_mm.market import paper, tape
from apex_mm.market.synthetic import synthetic_messages, write_synthetic
from apex_mm.signals.synthetic_world import _frame, _weekdays
from apex_mm.simulator.replay import replay

CONFIG = {"pair": "BTC/USD", "frozen": {"fixed": {"back": 0}}, "k": 0.5, "volatility": 1.0,
          "curve": {"k": 0.5, "A": 1.0, "d0": 1.0, "touch": 0.6}, "fill_model": "either",
          "depth": 100, "window_seconds": 100.0, "probe_distances": [0, 3],
          "replay": {"maker_bps": 1.0, "taker_bps": 2.0, "size": 100000, "latency_ms": 250.0,
                     "queue": "conservative"}}


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("market")
    write_synthetic(root, 4, 230)
    return sorted(root.rglob("*.parquet"))


def session(db, run_id="r", clock=lambda: 0):
    with connect(db) as c:
        c.executescript(paper.SCHEMA)
    return paper.Session(db, run_id, CONFIG, clock)


def test_live_and_replayed_decisions_are_identical(tmp_path, paths):
    db = tmp_path / "p.sqlite"
    paper.feed(session(db), paths)
    with connect(db) as c:
        rows = c.execute("SELECT * FROM paper_segments ORDER BY start_ns").fetchall()
    assert [r["status"] for r in rows] == ["complete", "complete", "interrupted"]
    _, windows = tape.walk(*tape.load(paths), 100)
    first = next(w for w in windows if w.start_ns == rows[0]["start_ns"])
    from apex_mm.market.strategies import Quoter
    from apex_mm.simulator.replay import ReplayConfig

    batch = replay(first, {"fixed": Quoter("fixed", {"back": 0}, 0.5, 1, 1.0)},
                   ReplayConfig(**CONFIG["replay"]))["fixed"]
    live = json.loads(rows[0]["results"])["fixed"]
    assert live == {k: v for k, v in batch.items() if k not in ("fills", "orders")}


def test_predictions_are_logged_before_outcomes_and_settled_from_the_book(tmp_path, paths):
    now = {"ns": 0}
    s = session(tmp_path / "p.sqlite", clock=lambda: now["ns"])
    _, columns, _ = tape.load(paths)
    names = {v: k for k, v in tape.CODE.items()}
    mids = {}
    for kind, at, price, qty in zip(*(columns[k].tolist() for k in
                                      ("kind", "receive_ns", "price", "qty")), strict=True):
        now["ns"] = at
        s(names[kind], at, price, qty)
        if s.engine:
            mids[at] = (s.engine.bid + s.engine.ask) / 2
    with connect(tmp_path / "p.sqlite") as c:
        rows = c.execute("SELECT * FROM paper_predictions").fetchall()
    settled = [r for r in rows if r["status"] == "settled"]
    assert {r["kind"] for r in settled} == {"price", "fill"}
    assert all(r["logged_ns"] < r["due_ns"] for r in rows)
    assert all(r["logged_ns"] < r["settled_ns"] for r in settled)
    for r in settled:
        if r["kind"] == "price":
            assert r["outcome"] == mids[max(t for t in mids if t < r["due_ns"])]
    out = paper.summary(tmp_path / "p.sqlite", "r")
    assert out["logged_before_due"] and out["fill_probability"]["n"] > 5
    assert out["predictions"] == out["settled"] + out["unobserved"]


def test_restart_closes_open_work_without_guessing(tmp_path, paths):
    db = tmp_path / "p.sqlite"
    s = session(db, "crashed")
    _, columns, _ = tape.load(paths)
    names = {v: k for k, v in tape.CODE.items()}
    rows = list(zip(*(columns[k].tolist() for k in ("kind", "receive_ns", "price", "qty")),
                    strict=True))
    for kind, at, price, qty in rows[:len(rows) // 5]:  # the process dies here
        s(names[kind], at, price, qty)
    recovered = paper.recover(db)
    assert recovered["segments_interrupted"] == 1 and recovered["predictions_unobserved"] > 0
    assert paper.recover(db) == {"segments_interrupted": 0, "predictions_unobserved": 0}
    paper.feed(paper.Session(db, "second", CONFIG, lambda: 0), paths)
    assert paper.summary(db, "second")["segments"]["complete"] == 2
    assert paper.summary(db, "crashed")["segments"] == {"complete": 0, "interrupted": 1, "open": 0}


def test_second_session_is_refused(tmp_path):
    db = tmp_path / "p.sqlite"
    paper.recover(db)
    with connect(db) as c:
        c.execute("UPDATE paper_lock SET pid=?", (os.getppid(),))
    original = paper._alive
    try:
        paper._alive = lambda pid: True
        with pytest.raises(ValueError, match="already running"):
            paper.recover(db)
    finally:
        paper._alive = original


def test_live_run_is_recorded_and_reproduces(tmp_path, monkeypatch):
    async def fake(root, pair, seconds, *, log, listener):
        from apex_mm.market.kraken import Recorder

        recorder = Recorder(root, pair, "fake", synthetic=True, listener=listener)
        for now, message in synthetic_messages(4, 230):
            recorder.message(message, now)
        return recorder.close(now)

    monkeypatch.setattr(paper.kraken, "record", fake)
    db = tmp_path / "p.sqlite"
    result = paper.run_live(db, CONFIG, tmp_path / "m", 1)
    assert result["segments"]["complete"] == 2
    registry.reproduce(db, result["run_id"])


# --- daily tickets -----------------------------------------------------------------------

DAYS = _weekdays(date(2026, 1, 5), 160)
NOW = datetime(DAYS[100].year, DAYS[100].month, DAYS[100].day, 15, 0, tzinfo=UTC)


@pytest.fixture
def bars(tmp_path):
    steps = np.random.default_rng(0).normal(0, 0.015, 160).cumsum()
    CSVBarStore(tmp_path / "bars").write("SYNX", _frame("SYNX", DAYS, steps, 50, 1e6).reset_index())
    return tmp_path / "bars"


class Channel:
    push = False

    def __init__(self):
        self.sent = []

    def check(self):
        pass

    def send(self, subject, text):
        self.sent.append((subject, text))


def one_pass(tmp_path, bars, channel, now=NOW):
    quote = {"bid": "50.00", "ask": "50.02", "quoted_at": (now - timedelta(seconds=5)).isoformat(),
             "currency": "USD", "feed": "test"}
    return tickets.run_pass(tmp_path / "d.sqlite", ["SYNX"], settings("decision"),
                            lambda *a: quote, bars, None, tmp_path / "none.sqlite",
                            {"stdout": channel}, {}, now=now, synthetic=True)


def test_ticket_pass_logs_once_per_day_and_settles_after_the_horizon(tmp_path, bars):
    channel = Channel()
    first = one_pass(tmp_path, bars, channel)
    assert first["tickets"][0]["action"] == "WAIT" and first["tickets"][0]["prediction_logged"]
    assert not one_pass(tmp_path, bars, channel)["tickets"][0]["prediction_logged"]
    assert channel.sent == []
    db = tmp_path / "d.sqlite"
    assert tickets.settle(db, bars, NOW + timedelta(days=20)) == 0  # horizon not reached
    assert tickets.settle(db, bars, NOW + timedelta(days=40)) == 1
    with connect(db) as c:
        row = c.execute("SELECT * FROM ticket_predictions").fetchone()
    frame = CSVBarStore(bars).bars("SYNX")
    assert row["outcome_day"] == DAYS[100 + 20].isoformat()
    assert row["outcome"] == pytest.approx(frame["close"].iloc[120])
    assert row["logged_at"] < row["settled_at"]
    p = json.loads(row["prediction"])
    assert p["lo90"] < p["lo50"] < p["hi50"] < p["hi90"]
    assert tickets.calibration(db)["coverage"]["90"]["n"] == 1


def test_new_tickets_alert_once_and_hide_account_details(tmp_path):
    channel = Channel()
    base = {"symbol": "SYNX", "synthetic": True, "reason": "edge", "note": "n",
            "size": {"shares": "12345", "notional": "98765.43"},
            "price": {"limit": None, "bid": 50.0, "ask": 50.02, "quoted_at": "t", "expiry": None}}
    fired = []
    with connect(tmp_path / "d.sqlite") as c:
        for action in ("WAIT", "BUY_NOW", "BUY_NOW", "WAIT", "BUY_NOW", "SELL_NOW"):
            fired.append(tickets.queue_alert(c, {**base, "action": action}, "f" * 32,
                                             {"stdout": channel}, NOW))
        c.commit()
        for _ in range(2):  # a restart does not send again
            tickets.deliver(c, {"stdout": channel}, {}, "live", NOW)
    assert fired == [False, True, False, False, True, True]
    assert len(channel.sent) == 3
    assert not any("12345" in text or "98765" in text for _, text in channel.sent)
    assert "SYNTHETIC" in channel.sent[0][0]


def test_reconcile_measures_slippage_and_flags_unfollowed_tickets(tmp_path, bars):
    one_pass(tmp_path, bars, Channel())
    fills = tmp_path / "fills.csv"
    at = NOW + timedelta(seconds=10)
    late = NOW + timedelta(minutes=30)
    fills.write_text("id,symbol,listing,currency,side,quantity,price,executed_at\n"
                     f"1,SYNX,XNYS,USD,buy,3,50.03,{at.isoformat()}\n"
                     f"2,SYNX,XNYS,USD,buy,3,50.03,{late.isoformat()}\n", encoding="utf-8")
    out = tickets.reconcile(tmp_path / "d.sqlite", fills, None)
    near, far = out["fills"]
    assert near["cost_bps"] == pytest.approx(1e4 * 0.02 / 50.01)
    assert near["slippage_bps"] == pytest.approx(1e4 * 0.01 / 50.01)
    assert near["ticket_action"] == "WAIT" and not near["followed_ticket"]
    assert far["status"] == "stale quote" and "cost_bps" not in far
    assert (out["matched"], out["unfollowed"]) == (1, 2)


def test_decision_page_shows_registry_records(tmp_path, bars):
    from streamlit.testing.v1 import AppTest

    from apex_mm.decision.decide import record_goal

    one_pass(tmp_path, bars, Channel())
    db = tmp_path / "d.sqlite"
    record_goal(db, {"start": 100.0, "target": 150.0, "months": 4, "sharpe": 0.0, "vol": 0.4,
                     "monthly_contribution": 0.0, "drawdown": 0.25, "seed": 1})
    script = ("import streamlit as st\nfrom pathlib import Path\n"
              "from apex_mm.dashboard.decision import page\n"
              f"page(st, Path({db.as_posix()!r}), Path({(tmp_path / 'x').as_posix()!r}))\n")
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "WAIT SYNX"
    text = " ".join(m.value for m in app.markdown)
    assert "unvalidated" in text and "SYNTHETIC" in " ".join(c.value for c in app.caption)
    assert math.isfinite(float(app.metric[4].value.rstrip("%")))
