"""Client behaviour, capture flow and calibration, with a fake transport."""

import ast
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import requests
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.kalshi import scan
from apex_mm.kalshi.calibrate import calibrate, collect
from apex_mm.kalshi.client import BASE, KalshiClient, KalshiError, in_maintenance
from apex_mm.kalshi.fees import FeeModel

ROOT = Path(__file__).parents[2]
CAPTURE = ROOT / "tests/fixtures/synthetic/kalshi/captures/1.json"


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body


class Session:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def get(self, url, params, timeout, allow_redirects):
        assert url.startswith(BASE)
        assert allow_redirects is False
        self.calls.append((url.removeprefix(BASE), params))
        return self.answer(*self.calls[-1])


def client(answer):
    session = Session(answer)
    return KalshiClient(session=session, sleep=lambda _: None), session


def test_paging_and_retries():
    pages = iter([Reply({}, 429), Reply({"events": [1], "cursor": "n"}), requests.Timeout(),
                  Reply({"events": [2], "cursor": ""})])

    def answer(path, params):
        item = next(pages)
        if isinstance(item, Exception):
            raise item
        return item

    kalshi, session = client(answer)
    assert list(kalshi.open_events()) == [1, 2]
    assert session.calls[-1][1]["cursor"] == "n"


def test_permanent_errors_are_not_retried():
    kalshi, session = client(lambda *_: Reply({}, 404))
    with pytest.raises(KalshiError, match="404"):
        kalshi.book("X")
    assert len(session.calls) == 1


def fake_exchange(path, params):
    saved = json.loads(CAPTURE.read_text(encoding="utf-8"))
    if path == "/series":
        return Reply({"series": list(saved["series"].values())})
    if path == "/events":
        return Reply({"events": saved["events"], "cursor": ""})
    if path == "/markets/orderbooks":
        return Reply({"orderbooks": [{"ticker": t, "orderbook_fp": saved["books"][t]["orderbook_fp"]}
                                     for t in params["tickers"]]})
    ticker = path.split("/")[2]
    return Reply({"orderbook_fp": saved["books"][ticker]["orderbook_fp"]})


def test_live_flow_fetches_depth_only_for_candidates(tmp_path):
    config = scan.load_settings(ROOT / "configs/kalshi.yaml")
    kalshi, session = client(fake_exchange)
    result = scan.run_scan(tmp_path / "a.sqlite", config, kalshi, sleep=lambda _: None)
    assert {x["group"] for x in result["confirmed"]} == {"SYNLADDER-26", "SYNDUTCH-26"}
    assert result["stats"] == {"events": 5, "markets": 12, "books_fetched": 5}
    assert [len(p["tickers"]) for path, p in session.calls if "orderbooks" in path] == [5, 5]


def test_batch_books_fall_back_when_a_key_is_required():
    def answer(path, params):
        return Reply({}, 401) if path == "/markets/orderbooks" else fake_exchange(path, params)

    kalshi, session = client(answer)
    tickers = ["SYNLADDER-26-T100", "SYNLADDER-26-T110"]
    assert set(kalshi.books(tickers)) == set(tickers)
    kalshi.books(tickers)
    assert [path for path, _ in session.calls].count("/markets/orderbooks") == 1


def test_pacing_charges_a_batch_for_every_market():
    clock, waits = [0.0], []

    def sleep(seconds):
        waits.append(round(seconds, 6))
        clock[0] += seconds

    kalshi = KalshiClient(max_rps=10, session=Session(lambda *_: Reply({"orderbooks": [
        {"ticker": f"T{i}", "orderbook_fp": {}} for i in range(120)]})),
        clock=lambda: clock[0], sleep=sleep)
    kalshi.books([f"T{i}" for i in range(120)])
    assert waits == [5.0, 5.0]


def test_weekly_maintenance_window():
    for text, expected in (("2026-12-31T08:30+00:00", True), ("2026-12-31T10:00+00:00", False),
                           ("2026-07-02T07:30+00:00", True), ("2026-12-30T08:30+00:00", False)):
        assert in_maintenance(datetime.fromisoformat(text)) is expected


def test_package_cannot_trade():
    """No credentials, no order or portfolio paths, and no HTTP verb except GET."""
    for path in sorted((ROOT / "src/apex_mm/kalshi").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"post", "put", "delete", "patch", "request"}, path
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "/portfolio" not in node.value, path
                assert "KALSHI-ACCESS" not in node.value, path


def settled(rng, bias, events=600, strikes=3):
    """Longshots at 10 cents that win 10% + bias of the time, clustered by event."""
    rows = []
    for e in range(events):
        won = rng.random() < 0.10 + bias
        for s in range(strikes):
            rows.append({"event": f"E{e}", "ticker": f"E{e}-{s}", "observed_at": 0,
                         "closed_at": f"20{10 + e // 336}-{e // 28 % 12 + 1:02d}-{e % 28 + 1:02d}"
                                      "T00:00:00Z",
                         "yes_bid": "0.10", "yes_ask": "0.11", "result": "yes" if won else "no"})
    return rows


def test_calibration_finds_a_planted_bias_and_not_an_absent_one():
    fee = FeeModel("kalshi")
    found = calibrate(settled(np.random.default_rng(3), 0.15), fee)["rules"]
    assert [(r["buy"], r["survives"]) for r in found] == [("yes", True)]
    false = sum(bool(calibrate(settled(np.random.default_rng(s), 0.0), fee, draws=500)["rules"])
                for s in range(20))
    assert false <= 1


def test_calibration_needs_enough_independent_events():
    with pytest.raises(ValueError, match="settled events"):
        calibrate(settled(np.random.default_rng(1), 0, events=20, strikes=50), FeeModel("x"))


def test_history_never_reads_quotes_after_the_horizon():
    close = 1_800_000_000

    def answer(path, params):
        if path == "/markets":
            base = {"event_ticker": "E", "result": "yes", "close_time": "2027-01-15T08:00:00Z"}
            return Reply({"markets": [{**base, "ticker": "A"},
                                      {**base, "ticker": "B", "can_close_early": True},
                                      {**base, "ticker": "C", "result": "scalar"}], "cursor": ""})
        assert params["end_ts"] == close - 24 * 3600
        candle = {"yes_bid": {"close_dollars": "0.4000"}, "yes_ask": {"close_dollars": "0.4200"}}
        late = {"yes_bid": {"close_dollars": "0.9800"}, "yes_ask": {"close_dollars": "0.9900"}}
        return Reply({"markets": [{"market_ticker": "A", "candlesticks": [
            {**candle, "end_period_ts": params["end_ts"]},
            {**late, "end_period_ts": params["end_ts"] + 3600}]}]})

    rows, skipped = collect(client(answer)[0], "S", 24, 10)
    assert [(r["ticker"], r["yes_bid"]) for r in rows] == [("A", "0.4000")]
    assert skipped == {"can_close_early": 1, "not_yes_no": 1, "no_quote": 0}


def test_commands_run_offline(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    run = CliRunner().invoke(app, ["kalshi", "demo", "--db", str(tmp_path / "a.sqlite")])
    assert run.exit_code == 0, run.output
    assert len(json.loads(run.output)["confirmed"]) == 3
    forecasts = tmp_path / "f.csv"
    forecasts.write_text("ticker,probability,stderr,as_of,source\n"
                         "SYNGAP-26-LOW,0.60,0.03,2026-11-01T14:00:00+00:00,me\n"
                         "SYNGAP-26-MID,0.60,0.03,2026-10-01T14:00:00+00:00,stale\n",
                         encoding="utf-8")
    run = CliRunner().invoke(app, ["kalshi", "mispricing", "--capture", str(CAPTURE),
                                   "--forecasts", str(forecasts)])
    assert run.exit_code == 0, run.output
    assert [s["ticker"] for s in json.loads(run.output)["signals"]] == ["SYNGAP-26-LOW"]
