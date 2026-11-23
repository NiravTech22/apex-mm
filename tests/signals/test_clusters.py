"""M4: routine/opportunistic classification, clusters, scoring, no look-ahead, reproduction.

Fixtures are SYNTHETIC. Expected values are computed by hand in this file.
"""

import json
import math
import shutil
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.core.registry import reproduce
from apex_mm.data import insider_store
from apex_mm.data.providers.edgar import DirectorySource
from apex_mm.signals.classify import classify, classify_insider, roles
from apex_mm.signals.clusters import parse_as_of
from apex_mm.signals.form4_parser import Filing, Owner, Transaction
from apex_mm.signals.pipeline import compute_clusters, load_settings, run_clusters
from apex_mm.signals.scoring import TERMS, score_cluster

ROOT = Path(__file__).parents[2]
EDGAR = ROOT / "tests" / "fixtures" / "synthetic" / "edgar"
CONFIG = ROOT / "configs" / "signals.yaml"
SINCE = date(2026, 1, 1)
AS_OF = "2026-03-31"


def store(tmp_path, *folders, name="apex.sqlite"):
    db = tmp_path / name
    for folder in folders:
        insider_store.ingest(db, DirectorySource(EDGAR / folder).filings(SINCE))
    return db


def settings(**clusters):
    value = load_settings(CONFIG)
    value["clusters"].update(clusters)
    return value


# --- routine vs opportunistic ------------------------------------------------------------

def test_routine_requires_same_month_in_each_prior_year():
    march = [date(2023, 3, 9), date(2024, 3, 1), date(2025, 3, 30)]
    assert classify(march, date(2026, 3, 5)) == {
        "status": "routine", "insufficient_history": False,
        "years_checked": [2025, 2024, 2023], "years_with_same_month_trade": [2023, 2024, 2025],
    }
    mixed = [date(2023, 3, 9), date(2024, 4, 1), date(2025, 3, 30)]
    result = classify(mixed, date(2026, 3, 5))
    assert (result["status"], result["insufficient_history"]) == ("opportunistic", False)
    assert result["years_with_same_month_trade"] == [2023, 2025]


@pytest.mark.parametrize("history", [[], [date(2024, 3, 1), date(2025, 3, 1)],
                                     [date(2022, 3, 1), date(2024, 3, 1), date(2025, 3, 1)]])
def test_short_history_is_opportunistic_and_flagged(history):
    result = classify(history, date(2026, 3, 5))
    assert result["status"] == "opportunistic"
    assert result["insufficient_history"] is True


def synthetic_filing(accession, accepted, trade_day, owner="0009800099", code="P",
                     form="4", period=None):
    return Filing(
        accession=accession, form_type=form, issuer_cik="0009900009",
        issuer_name="Synthetic History Co", issuer_ticker="SYNH",
        period_of_report=period or trade_day, accepted_at=accepted, filed_date=None,
        owners=(Owner(owner, "History Holder", is_director=True),),
        transactions=(Transaction(0, "non_derivative", "Common Stock", trade_day, code,
                                  "A" if code == "P" else "D", Decimal(100), Decimal(10),
                                  Decimal(1000), "D"),),
        source="synthetic-test",
        document_sha256=accession,
    )


def test_classification_uses_only_filings_visible_at_as_of(tmp_path):
    db = tmp_path / "history.sqlite"
    filings = [
        synthetic_filing("0009999999-23-000001", datetime(2023, 3, 3, 21, tzinfo=UTC), "2023-03-01"),
        synthetic_filing("0009999999-24-000001", datetime(2024, 3, 4, 21, tzinfo=UTC), "2024-03-01",
                         code="S"),
        # Filed very late: accepted only in April 2026.
        synthetic_filing("0009999999-26-000901", datetime(2026, 4, 10, 21, tzinfo=UTC),
                         "2025-03-03"),
    ]
    insider_store.ingest(db, filings)
    with insider_store.open_store(db) as connection:
        before = classify_insider(connection, "0009800099", date(2026, 3, 20),
                                  "2026-03-31T00:00:00Z")
        after = classify_insider(connection, "0009800099", date(2026, 3, 20),
                                 "2026-04-30T00:00:00Z")
    assert (before["status"], before["insufficient_history"]) == ("opportunistic", True)
    assert (after["status"], after["insufficient_history"]) == ("routine", False)


def test_roles_from_relationship_and_title():
    assert roles({"officer_title": "Chief Executive Officer", "is_officer": 1}) == ["ceo", "officer"]
    assert roles({"officer_title": "EVP and CFO", "is_officer": 1}) == ["cfo", "officer"]
    assert roles({"other_text": "Chairman of the Board", "is_director": 1}) == ["chair", "director"]
    assert roles({"officer_title": "Vice President", "is_officer": 1}) == ["officer"]
    assert roles({"is_ten_percent": 1}) == ["ten_percent_owner"]
    assert roles({}) == ["other"]


# --- clusters on fixtures ----------------------------------------------------------------

def q(value):
    return Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def test_fixture_cluster_matches_hand_computation(tmp_path):
    db = store(tmp_path, "submissions")
    (cluster,) = compute_clusters(db, settings(), AS_OF, None)
    assert (cluster["ticker"], cluster["issuer_cik"]) == ("SYNW", "0009900001")
    # 2026-03-31 23:59:59 EDT; window is the preceding 30 days of acceptance times.
    assert cluster["as_of"] == "2026-04-01T03:59:59Z"
    assert cluster["window_start_exclusive"] == "2026-03-02T03:59:59Z"
    names = [m["name"] for m in cluster["members"]]
    # Excluded: 10b5-1 sale, grant, option exercise, gift, footnoted plan purchase, SYNB.
    assert names == ["Doe Alex", "Roe Blake", "Poe Casey", "Synthetic Capital LP"]
    assert [m["value"] for m in cluster["members"]] == [
        "250000.00", "102000.00", "52000.00", "530000.00"
    ]
    assert cluster["total_value"] == "934000.00"  # 250,000 + 102,000 + 52,000 + 530,000
    assert (cluster["first_filing_at"], cluster["last_filing_at"]) == (
        "2026-03-03T22:05:00Z", "2026-03-20T21:30:00Z")
    assert cluster["members"][3]["co_reporters"] == "Synthetic Capital GP LLC"
    assert [m["relative_size"] for m in cluster["members"]] == [
        "0.100000", "0.200000", "1.000000", "0.010000"  # 10k/100k, 4k/20k, new, 20k/2M
    ]
    assert all(m["classification"]["insufficient_history"] for m in cluster["members"])
    link = cluster["members"][0]["purchases"][0]["link"]
    assert link == ("https://www.sec.gov/Archives/edgar/data/9900001/000999999926000001/"
                    "0009999999-26-000001-index.htm")

    terms = cluster["score"]["terms"]
    expected = {
        "breadth": q(2.0 * 4 / 6),
        "seniority": q(2.0 * (1.0 + 1.0 + 0.5 + 0.3) / 3.0),  # CEO, CFO, director, 10% owner
        "dollar_size": q(1.5 * math.log10(934001) / math.log10(10000001)),
        "relative_size": q(1.5 * (0.1 + 0.2 + 1.0 + 0.01) / 4),
        "opportunistic_share": q(2.0),
        "liquidity": q(0),
    }
    assert {k: Decimal(v) for k, v in terms.items()} == expected
    assert expected["breadth"] == Decimal("1.3333") and expected["relative_size"] == Decimal(
        "0.4913")
    assert Decimal(cluster["score"]["total"]) == sum(expected.values())
    assert cluster["score"]["flags"] == [
        "liquidity unknown: no average daily dollar volume supplied"
    ]


def test_window_and_thresholds_are_configurable(tmp_path):
    db = store(tmp_path, "submissions")
    assert compute_clusters(db, settings(window_days=14), AS_OF, None) == []
    (single,) = compute_clusters(db, settings(window_days=14, min_insiders=1, min_value=0),
                                 AS_OF, None)
    assert [m["name"] for m in single["members"]] == ["Synthetic Capital LP"]
    assert compute_clusters(db, settings(min_value=934000.01), AS_OF, None) == []
    assert compute_clusters(db, settings(min_insiders=5), AS_OF, None) == []


def test_amendment_supersedes_only_after_its_acceptance(tmp_path):
    db = store(tmp_path, "submissions")
    loose = settings(min_insiders=1, min_value=0)
    before = [c for c in compute_clusters(db, loose, "2026-03-05", None) if c["ticker"] == "SYNB"]
    after = [c for c in compute_clusters(db, loose, AS_OF, None) if c["ticker"] == "SYNB"]
    assert before[0]["total_value"] == "10000.00"  # original, amendment not yet accepted
    assert after[0]["total_value"] == "15000.00"   # 4/A restates 1,500 shares
    assert after[0]["members"][0]["purchases"][0]["accession"] == "0009999999-26-000011"


@pytest.mark.parametrize("window", [14, 30, 45])
def test_no_look_ahead(tmp_path, window):
    without = store(tmp_path, "submissions", name="without.sqlite")
    with_later = store(tmp_path, "submissions", "later", name="with.sqlite")
    loose = settings(window_days=window, min_insiders=1, min_value=0)
    assert insider_store.content_hash(without) != insider_store.content_hash(with_later)
    assert compute_clusters(without, loose, AS_OF, None) == compute_clusters(
        with_later, loose, AS_OF, None)
    # Sanity check: after the later filings are accepted, results do change.
    assert compute_clusters(without, loose, "2026-04-05", None) != compute_clusters(
        with_later, loose, "2026-04-05", None)


def test_liquidity_floor_is_point_in_time(tmp_path):
    db = store(tmp_path, "submissions")
    liquidity = tmp_path / "synthetic_liquidity.csv"
    liquidity.write_text("date,ticker,adv_usd\n2026-03-30,SYNW,500000\n2026-04-02,SYNW,9000000\n",
                         encoding="utf-8")
    (cluster,) = compute_clusters(db, settings(), AS_OF, liquidity)
    assert cluster["score"]["terms"]["liquidity"] == "-1.0000"
    assert cluster["score"]["inputs"]["liquidity_usd"] == "500000"
    terms = [Decimal(v) for v in cluster["score"]["terms"].values()]
    assert sum(terms) == Decimal(cluster["score"]["total"])


member = st.fixed_dictionaries({
    "roles": st.lists(st.sampled_from(["ceo", "cfo", "chair", "president", "officer",
                                       "director", "ten_percent_owner", "other"]),
                      min_size=1, max_size=3),
    "relative_size": st.one_of(st.none(), st.decimals(0, 50, places=6)),
    "classification": st.fixed_dictionaries(
        {"status": st.sampled_from(["routine", "opportunistic"])}),
})


@given(members=st.lists(member, min_size=1, max_size=12),
       total=st.decimals(0, 10**9, places=2),
       liquidity=st.one_of(st.none(), st.decimals(0, 10**8, places=0)))
def test_score_terms_sum_to_total(members, total, liquidity):
    scored = score_cluster(members, total, load_settings(CONFIG)["scoring"], liquidity)
    assert tuple(scored["terms"]) == TERMS
    assert sum(Decimal(v) for v in scored["terms"].values()) == Decimal(scored["total"])


# --- registry and reproduction -----------------------------------------------------------

def test_cluster_run_reproduces_and_detects_changed_snapshot(tmp_path):
    db = store(tmp_path / "artifacts", "submissions")
    run = run_clusters(db, settings(), AS_OF)
    assert run["clusters"] == 1 and run["artifact"].startswith("runs/")
    again = reproduce(db, run["run_id"])
    assert again["identical"] and again["kind"] == "signals.clusters"
    moved = tmp_path / "elsewhere"
    shutil.copytree(tmp_path / "artifacts", moved)
    assert reproduce(moved / "apex.sqlite", run["run_id"])["identical"]
    insider_store.ingest(db, DirectorySource(EDGAR / "extra").filings(SINCE))
    with pytest.raises(ValueError, match="snapshot changed"):
        reproduce(db, run["run_id"])


def test_cli_clusters(tmp_path):
    db = store(tmp_path, "submissions")
    result = CliRunner().invoke(app, [
        "signals", "clusters", "--window", "30", "--min-insiders", "3", "--min-value", "250000",
        "--as-of", AS_OF, "--db", str(db), "--config", str(CONFIG)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["clusters"] == 1 and payload["result"][0]["insiders"] == 4
    bad = CliRunner().invoke(app, ["signals", "clusters", "--as-of", "2026-03-31T00:00:00",
                                   "--db", str(db), "--config", str(CONFIG)])
    assert bad.exit_code != 0


def test_as_of_parsing():
    assert parse_as_of("2026-01-15") == datetime(2026, 1, 16, 4, 59, 59, tzinfo=UTC)  # EST
    assert parse_as_of("2026-03-31T12:00:00Z") == datetime(2026, 3, 31, 12, tzinfo=UTC)
    with pytest.raises(ValueError):
        parse_as_of("2026-03-31T12:00:00")
