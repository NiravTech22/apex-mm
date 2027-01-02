"""M9: recommendations. Filings, prices and holdings here are SYNTHETIC."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.core import registry
from apex_mm.core.registry import reproduce
from apex_mm.data import insider_store
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.data.reference import SecurityMaster
from apex_mm.portfolio.snapshot import record_snapshot
from apex_mm.signals.form4_parser import Filing, Owner, Transaction
from apex_mm.signals.recommend import merged, recommend, render_text, run_recommend

AS_OF = date(2026, 9, 30)
CLUSTER_TICKERS = {"MIDA": "0009700001", "MIDB": "0009700002", "BIGC": "0009700003",
                   "ILLQ": "0009700004", "OTCX": "0009700005", "HOLD1": "0009700006",
                   "LATE": "0009700007"}


def _filing(ticker, number, owner, accepted, title=None):
    cik = CLUSTER_TICKERS[ticker]
    accession = f"0009999999-26-{int(cik[-2:]) * 10 + number:06d}"
    return Filing(
        accession=accession, form_type="4", issuer_cik=cik, issuer_name=f"Synthetic {ticker}",
        issuer_ticker=ticker, period_of_report="2026-09-01", accepted_at=accepted,
        filed_date=None,
        owners=(Owner(f"00098{cik[-3:]}{number:02d}", f"Insider {ticker} {number}",
                      is_officer=title is not None, is_director=title is None,
                      officer_title=title),),
        transactions=(Transaction(0, "non_derivative", "Common Stock", "2026-09-01", "P", "A",
                                  Decimal(10000), Decimal(30), Decimal(50000), "D"),),
        source="synthetic-test", document_sha256=accession)


def build(tmp_path):
    db = tmp_path / "apex.sqlite"
    filings = []
    for ticker in CLUSTER_TICKERS:
        for number in range(3):
            accepted = datetime(2026, 9, 2 + number, 21, tzinfo=UTC)
            if ticker == "LATE":  # completes at 00:30 New York on Oct 1, after the as-of cut
                accepted = (datetime(2026, 9, 29 + number, 21, tzinfo=UTC) if number < 2
                            else datetime(2026, 10, 1, 4, 30, tzinfo=UTC))
            filings.append(_filing(ticker, number, None, accepted,
                                   "Chief Executive Officer" if number == 0 else None))
    insider_store.ingest(db, filings)

    rng = np.random.default_rng(1)
    days = pd.bdate_range(end="2026-10-15", periods=400).date
    market = rng.normal(0.0003, 0.01, len(days))
    hold1 = market + rng.normal(0, 0.004, len(days))
    series = {"IJH": market, "HOLD1": hold1, "HOLD2": rng.normal(0, 0.012, len(days)),
              "MIDA": hold1 + rng.normal(0, 0.001, len(days)),
              "MIDB": rng.normal(0, 0.012, len(days)),
              "BIGC": rng.normal(0, 0.01, len(days)), "ILLQ": rng.normal(0, 0.01, len(days)),
              "OTCX": rng.normal(0, 0.01, len(days)), "LATE": rng.normal(0, 0.01, len(days))}
    store = CSVBarStore(tmp_path / "bars")
    for ticker, returns in series.items():
        prices = 30 * np.exp(np.cumsum(returns))
        prices[np.array(days) > AS_OF] *= 100  # later prices must never be seen
        volume = 1e3 if ticker == "ILLQ" else 1e6
        store.write(ticker, pd.DataFrame({"date": days, "symbol": ticker, "open": prices,
                                          "close": prices, "adj_open": prices,
                                          "adj_close": prices, "volume": volume}))
    (tmp_path / "securities.csv").write_text(
        "ticker,sector,exchange\nMIDA,Technology,XNYS\nMIDB,Health,XNAS\nBIGC,Health,XNYS\n"
        "ILLQ,Health,XNYS\nOTCX,Health,OTC\nHOLD1,Technology,XNYS\nHOLD2,Energy,XNYS\n"
        "LATE,Health,XNYS\n", encoding="utf-8")
    shares = {"MIDA": 1.5e8, "MIDB": 1.5e8, "BIGC": 2e9, "ILLQ": 1.5e8, "OTCX": 1.5e8,
              "HOLD1": 1.5e8, "LATE": 1.5e8}
    (tmp_path / "shares.csv").write_text(
        "date,ticker,shares_outstanding\n"
        + "".join(f"2026-01-15,{t},{v:.0f}\n" for t, v in shares.items()), encoding="utf-8")
    (tmp_path / "holdings.csv").write_text(
        "symbol,quantity,cost_basis,currency,account_type\nHOLD1,2000,1,USD,TFSA\n"
        "HOLD2,800,1,USD,RRSP\n", encoding="utf-8")
    snapshot = record_snapshot(db, tmp_path / "holdings.csv", AS_OF, "USD", {"kind": "csv"})
    return db, tmp_path, snapshot["snapshot_id"]


CONFIG = {"fit": {"calendar": "IJH", "window": 200}}


def _run(db, root, snapshot=None, **overrides):
    master = SecurityMaster.from_csv(root / "securities.csv", root / "shares.csv")
    holdings = None
    if snapshot:
        from apex_mm.portfolio.analytics_run import load_snapshot

        holdings = load_snapshot(db, snapshot)["holdings"]
    return recommend(db, AS_OF, merged({**CONFIG, **overrides}), CSVBarStore(root / "bars"),
                     master, holdings, "USD")


def test_universe_filters_and_reasons(tmp_path):
    db, root, snapshot = build(tmp_path)
    result = _run(db, root, snapshot)
    assert [c["ticker"] for c in result["candidates"]] == ["MIDB", "MIDA"]
    reasons = {e["ticker"]: " ".join(e["reasons"]) for e in result["excluded"]}
    assert set(reasons) == {"BIGC", "ILLQ", "OTCX", "HOLD1"}
    assert "outside" in reasons["BIGC"] and "below" in reasons["ILLQ"]
    assert "exchange OTC" in reasons["OTCX"] and "already held" in reasons["HOLD1"]


def test_high_correlation_with_a_large_holding_is_penalised(tmp_path):
    db, root, snapshot = build(tmp_path)
    without = _run(db, root)
    with_fit = _run(db, root, snapshot)
    # Identical clusters: equal scores, ticker order without a portfolio (HOLD1 is then not
    # "held") ...
    assert [c["ticker"] for c in without["candidates"]] == ["HOLD1", "MIDA", "MIDB"]
    assert len({c["cluster_score"] for c in without["candidates"]}) == 1
    # ... and MIDA, a near copy of the largest holding HOLD1, drops below MIDB with the fit.
    by = {c["ticker"]: c for c in with_fit["candidates"]}
    fit_a, fit_b = by["MIDA"]["portfolio_fit"], by["MIDB"]["portfolio_fit"]
    assert fit_a["most_overlapping_holding"]["symbol"] == "HOLD1"
    assert fit_a["most_overlapping_holding"]["correlation"] > 0.95
    assert fit_a["penalty"] > fit_b["penalty"]
    assert by["MIDA"]["adjusted_score"] < by["MIDB"]["adjusted_score"]
    assert fit_b["volatility_annual_after"] < fit_a["volatility_annual_after"]
    assert fit_a["volatility_annual_before"] == pytest.approx(fit_b["volatility_annual_before"],
                                                              rel=1e-12)


def test_no_look_ahead_as_of_the_given_date(tmp_path):
    db, root, snapshot = build(tmp_path)
    result = _run(db, root, snapshot)
    assert "LATE" not in {c["ticker"] for c in result["candidates"]} | {
        e["ticker"] for e in result["excluded"]}  # completed after the as-of cut
    for candidate in result["candidates"]:
        context = candidate["price_context"]
        assert context["last_date"] <= AS_OF.isoformat() and context["last_close"] < 1000
        for member in candidate["members"]:
            assert all(p["accepted_at"] <= "2026-10-01T03:59:59Z" for p in member["purchases"])


def _backtest(db, *, synthetic=False, evaluated=True, supports=False):
    artifact = db.parent / f"bt-{synthetic}-{evaluated}-{supports}.json"
    run_id = registry.start_run(db, "signals.backtest", {}, {}, [artifact])
    held = {"mean": 0.004, "ci_lo": -0.02, "ci_hi": 0.03, "p_value": 0.7, "n": 41}
    artifact.write_text(json.dumps({"primary": {
        "holdout_evaluated": evaluated, "supports_signal": supports if evaluated else None,
        "statement": "Holdout does NOT show a significant effect" if evaluated else
        "Holdout not evaluated", "definition": {"horizon": 63}, "pre_holdout": held,
        "holdout": held if evaluated else None}, "limitations": ["filing lag"]}),
        encoding="utf-8")
    registry.finish_run(db, run_id, {"synthetic": synthetic, "holdout_evaluated": evaluated})
    return run_id


def test_unvalidated_and_negative_evidence_labels(tmp_path):
    db, root, snapshot = build(tmp_path)
    first = _run(db, root, snapshot)
    assert first["evidence"]["status"] == "unvalidated"
    assert {c["validation"] for c in first["candidates"]} == {"unvalidated"}
    assert first["banner"][1].startswith("UNVALIDATED")
    assert "not investment advice" in first["banner"][0]
    _backtest(db, synthetic=True, evaluated=True, supports=True)  # synthetic: not evidence
    assert _run(db, root, snapshot)["evidence"]["status"] == "unvalidated"
    run_id = _backtest(db, evaluated=True, supports=False)
    negative = _run(db, root, snapshot)
    assert negative["evidence"]["run_id"] == run_id
    assert negative["banner"][1].startswith("WARNING: the latest holdout shows no significant")
    assert {c["validation"] for c in negative["candidates"]} == {"not_supported"}
    text = render_text(negative)
    assert text.startswith("!! Research output only") and "!! WARNING" in text
    assert "Limitation: filing lag" in text and "https://www.sec.gov/Archives/" in text


def test_recommend_run_reproduces_and_fails_when_the_store_changes(tmp_path):
    db, root, snapshot = build(tmp_path)
    out = run_recommend(db, AS_OF, CONFIG, root / "bars", root / "securities.csv",
                        root / "shares.csv", snapshot)
    assert reproduce(db, out["run_id"])["identical"] is True
    _backtest(db, evaluated=True, supports=False)  # later evidence must not alter the saved run
    assert reproduce(db, out["run_id"])["identical"] is True
    insider_store.ingest(db, [_filing("MIDB", 7, None, datetime(2026, 9, 9, 21, tzinfo=UTC))])
    with pytest.raises(ValueError, match="insider_store snapshot changed"):
        reproduce(db, out["run_id"])


def test_cli_prints_labels_and_disclaimer(tmp_path):
    db, root, snapshot = build(tmp_path)
    config = tmp_path / "recommend.yaml"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    out = CliRunner().invoke(app, [
        "recommend", "--top", "1", "--as-of", AS_OF.isoformat(), "--config", str(config),
        "--snapshot", snapshot, "--bars", str(root / "bars"),
        "--securities", str(root / "securities.csv"), "--shares", str(root / "shares.csv"),
        "--db", str(db)])
    assert out.exit_code == 0, out.output
    assert out.output.startswith("!! Research output only, not investment advice")
    assert "!! UNVALIDATED" in out.output and "1. MIDB" in out.output
    assert "2. " not in out.output
