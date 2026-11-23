"""M3: Form 4 parsing, idempotent storage, quarantine and offline SEC client behaviour.

All fixtures are SYNTHETIC (tests/fixtures/synthetic/edgar). No test uses the network.
"""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.data import insider_store
from apex_mm.data.providers.edgar import (
    DatasetSource,
    DirectorySource,
    LiveFeedSource,
    SECAccessError,
    SECClient,
    SECConfigError,
    dataset_date,
    parse_ticker_map,
    probe,
)
from apex_mm.signals.form4_parser import Form4ParseError, parse_ownership_xml, parse_submission

EDGAR = Path(__file__).parents[1] / "fixtures" / "synthetic" / "edgar"
SUBMISSIONS = EDGAR / "submissions"
SINCE = date(2026, 1, 1)
UA = "ApexTest research@example.com"


def parsed(name):
    return parse_submission((SUBMISSIONS / name).read_bytes(), source="test")


def test_open_market_buy_and_acceptance_time():
    filing = parsed("synthetic_01_buy_ceo.txt")
    assert filing.accession == "0009999999-26-000001"
    assert filing.form_type == "4"
    assert (filing.issuer_cik, filing.issuer_ticker) == ("0009900001", "SYNW")
    # 17:05:00 EST on 2026-03-03 is 22:05:00 UTC; never the transaction date.
    assert filing.accepted_at == datetime(2026, 3, 3, 22, 5, tzinfo=UTC)
    (owner,) = filing.owners
    assert owner.is_officer and owner.is_director
    assert owner.officer_title == "Chief Executive Officer"
    (buy,) = filing.transactions
    assert (buy.table, buy.code, buy.acquired_disposed) == ("non_derivative", "P", "A")
    assert (buy.shares, buy.price, buy.value) == (Decimal(10000), Decimal("25.00"), Decimal(250000))
    assert buy.shares_after == Decimal(110000)
    assert buy.transaction_date == "2026-03-02"
    assert buy.direct_indirect == "D"


def test_daylight_saving_acceptance():
    # 2026-03-13 is after the 2026-03-08 switch to EDT (UTC-4).
    assert parsed("synthetic_04_sale_10b5_1.txt").accepted_at == datetime(
        2026, 3, 13, 20, 10, tzinfo=UTC
    )


def test_sale_with_10b5_1_checkbox():
    filing = parsed("synthetic_04_sale_10b5_1.txt")
    assert filing.aff10b5one is True
    assert [(t.code, t.acquired_disposed) for t in filing.transactions] == [("S", "D")]


def test_grant_gift_and_option_exercise():
    (grant,) = parsed("synthetic_05_grant.txt").transactions
    assert (grant.code, grant.price, grant.value) == ("A", Decimal(0), Decimal(0))
    (gift,) = parsed("synthetic_07_gift.txt").transactions
    assert (gift.code, gift.acquired_disposed, gift.price, gift.value) == ("G", "D", None, None)
    exercise = parsed("synthetic_06_option_exercise.txt").transactions
    assert [(t.table, t.code) for t in exercise] == [
        ("non_derivative", "M"), ("non_derivative", "F"), ("derivative", "M")
    ]
    option = exercise[2]
    assert option.conversion_price == Decimal("12.00")
    assert option.underlying_title == "Common Stock"
    assert option.underlying_shares == Decimal(10000)
    assert (option.exercise_date, option.expiration_date) == ("2024-03-01", "2033-03-01")


def test_joint_filing_and_footnoted_plan():
    joint = parsed("synthetic_08_joint_filing.txt")
    assert [o.name for o in joint.owners] == ["Synthetic Capital LP", "Synthetic Capital GP LLC"]
    assert all(o.is_ten_percent for o in joint.owners)
    assert joint.transactions[0].direct_indirect == "I"
    assert joint.transactions[0].nature_of_ownership == "By Synthetic Capital LP"
    plan = parsed("synthetic_09_plan_purchase_footnote.txt")
    assert plan.aff10b5one is None
    assert plan.transactions[0].footnote_ids == ("F1",)
    assert plan.transactions[0].footnote_10b5_1 is True
    assert "10b5-1" in plan.footnotes["F1"]


def test_malformed_and_hostile_documents_raise():
    with pytest.raises(Form4ParseError, match="malformed XML"):
        parsed("synthetic_12_malformed.txt")
    hostile = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "a">]><ownershipDocument/>'
    with pytest.raises(Form4ParseError, match="DOCTYPE"):
        parse_ownership_xml(hostile, accession="0009999999-26-000099", accepted_at=None)
    with pytest.raises(Form4ParseError, match="accession"):
        parse_ownership_xml(b"<ownershipDocument/>", accession="bad", accepted_at=None)


def test_ingest_is_idempotent_and_quarantines(tmp_path):
    db = tmp_path / "apex.sqlite"
    first = insider_store.ingest(db, DirectorySource(SUBMISSIONS).filings(SINCE))
    assert first.filings_inserted == 11
    assert first.transactions_inserted == 13  # ten single-row filings + three in 06
    assert first.quarantined == 1
    assert "synthetic_12_malformed.txt: malformed XML" in first.quarantine_reasons[0]
    assert first.amendments_linked == 1
    counts = insider_store.counts(db)
    digest = insider_store.content_hash(db)
    second = insider_store.ingest(db, DirectorySource(SUBMISSIONS).filings(SINCE))
    assert (second.filings_inserted, second.transactions_inserted) == (0, 0)
    assert second.filings_duplicate == 11
    assert insider_store.counts(db) == counts  # includes a single quarantine row
    assert insider_store.content_hash(db) == digest
    assert counts["quarantine"] == 1
    with insider_store.open_store(db) as connection:
        reason = connection.execute("SELECT reason FROM quarantine").fetchone()[0]
        superseded = connection.execute("SELECT * FROM superseded_filings").fetchall()
        buys = connection.execute("SELECT accession FROM real_buys ORDER BY accession").fetchall()
    assert reason.startswith("malformed XML")
    assert [tuple(r)[:2] for r in superseded] == [("0009999999-26-000010", "0009999999-26-000011")]
    # P buys excluding the 10b5-1 footnoted purchase and the superseded original.
    assert [r[0][-2:] for r in buys] == ["01", "02", "03", "08", "11"]


def test_dataset_loader_counts_and_acceptance_backfill(tmp_path):
    db = tmp_path / "apex.sqlite"
    report = insider_store.ingest(db, DatasetSource(EDGAR / "dataset_2026q1").filings(SINCE))
    assert report.as_dict() | {"quarantine_reasons": []} == {
        "filings_inserted": 4, "filings_duplicate": 0, "acceptance_backfilled": 0,
        "transactions_inserted": 4, "owners_linked": 5, "quarantined": 1,
        "amendments_linked": 0, "quarantine_reasons": [],
    }
    assert insider_store.counts(db)["undated_filings"] == 1
    later = insider_store.ingest(db, DirectorySource(SUBMISSIONS).filings(SINCE))
    assert later.acceptance_backfilled == 1  # joint filing gains its header timestamp
    assert later.filings_duplicate == 3
    assert insider_store.counts(db)["undated_filings"] == 0


def test_dataset_dates_and_since_filter():
    assert dataset_date("02-MAR-2026") == "2026-03-02"
    assert dataset_date("2026-03-02") == "2026-03-02"
    with pytest.raises(Form4ParseError):
        dataset_date("31-FEB-2026")
    accessions = [f.accession for f in DirectorySource(SUBMISSIONS).filings(date(2026, 3, 20))
                  if hasattr(f, "accession")]
    assert accessions == ["0009999999-26-000008", "0009999999-26-000009"]


class FakeResponse:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, headers, timeout, allow_redirects):
        self.calls.append((url, headers))
        answer = self.routes[url]
        return answer.pop(0) if isinstance(answer, list) else answer


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def client(tmp_path, routes, **kwargs):
    clock = FakeClock()
    session = FakeSession(routes)
    sec = SECClient(UA, tmp_path / "cache", session=session, clock=clock.clock,
                    sleep=clock.sleep, **kwargs)
    return sec, session, clock


def test_user_agent_is_required_from_environment(monkeypatch):
    monkeypatch.delenv("APEX_SEC_USER_AGENT", raising=False)
    with pytest.raises(SECConfigError):
        SECClient()
    monkeypatch.setenv("APEX_SEC_USER_AGENT", "no-contact")
    with pytest.raises(SECConfigError):
        SECClient()
    with pytest.raises(ValueError):
        SECClient(UA, max_rps=11)


def test_rate_limit_retry_cache_and_403(tmp_path):
    url = "https://www.sec.gov/files/company_tickers.json"
    other = "https://www.sec.gov/Archives/edgar/data/1/x.txt"
    sec, session, clock = client(
        tmp_path,
        {url: [FakeResponse(503), FakeResponse(429, headers={"Retry-After": "7"}),
               FakeResponse(200, b"{}")],
         other: FakeResponse(403)},
        max_rps=5, backoff_seconds=1.0,
    )
    assert sec.get(url) == b"{}"
    assert [c[1]["User-Agent"] for c in session.calls] == [UA] * 3
    assert 1.0 in clock.sleeps and 7.0 in clock.sleeps  # backoff, then Retry-After
    assert sec.get(url) == b"{}" and len(session.calls) == 3  # cached on disk
    with pytest.raises(SECAccessError) as info:
        sec.get(other)
    assert info.value.status == 403 and len(session.calls) == 4  # 403 is not retried
    with pytest.raises(ValueError, match="non-SEC"):
        sec.get("https://example.com/feed")


def test_requests_are_spaced_to_the_rate_limit(tmp_path):
    urls = [f"https://www.sec.gov/Archives/edgar/data/1/{i}.txt" for i in range(4)]
    sec, _, clock = client(tmp_path, {u: FakeResponse(200, b"x") for u in urls}, max_rps=5)
    for u in urls:
        sec.get(u)
    assert clock.sleeps == pytest.approx([0.2, 0.2, 0.2])


def test_probe_sends_one_request(tmp_path):
    url = "https://www.sec.gov/files/company_tickers.json"
    sec, session, _ = client(tmp_path, {url: [FakeResponse(403), FakeResponse(200)]})
    assert probe(sec) == {"url": url, "status": 403, "ok": False,
                          "error": f"SEC request failed (403): {url}"}
    assert len(session.calls) == 1


def test_live_feed_source_with_offline_transport(tmp_path):
    feed_url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&company="
                "&dateb=&owner=include&start=0&count=100&output=atom")
    entries = []
    routes = {}
    for name, accession in (("synthetic_01_buy_ceo.txt", "0009999999-26-000001"),
                            ("synthetic_12_malformed.txt", "0009999999-26-000012")):
        folder = accession.replace("-", "")
        for role in ("Issuer", "Reporting"):  # the feed lists each filing twice
            entries.append(
                f'<entry><title>4 - SYNTHETIC ({role})</title>'
                f'<link href="https://www.sec.gov/Archives/edgar/data/9900001/{folder}/'
                f'{accession}-index.htm"/><category term="4"/>'
                f"<updated>2026-03-03T17:05:00-05:00</updated></entry>"
            )
        routes[f"https://www.sec.gov/Archives/edgar/data/9900001/{folder}/{accession}.txt"] = (
            FakeResponse(200, (SUBMISSIONS / name).read_bytes())
        )
    atom = '<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(entries) + "</feed>"
    routes[feed_url] = FakeResponse(200, atom.encode())
    routes[feed_url.replace("start=0", "start=100")] = FakeResponse(
        200, b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>')
    sec, session, _ = client(tmp_path, routes)
    items = list(LiveFeedSource(sec, max_pages=2).filings(SINCE))
    assert [type(i).__name__ for i in items] == ["Filing", "Quarantined"]
    assert len([c for c in session.calls if c[0].endswith(".txt")]) == 2


def test_ticker_map():
    rows = parse_ticker_map(json.dumps(
        {"0": {"cik_str": 9900001, "ticker": "synw", "title": "Synthetic Widgets Corp"}}
    ).encode())
    assert rows == [("0009900001", "SYNW", "Synthetic Widgets Corp")]


def test_cli_dataset_ingest_and_transactions(tmp_path):
    db = tmp_path / "apex.sqlite"
    runner = CliRunner()
    result = runner.invoke(app, ["ingest", "edgar", "--since", "2026-01-01", "--from-dataset",
                                 str(EDGAR / "dataset_2026q1"), "--db", str(db)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index("{"):])
    assert payload["store"]["insider_transactions"] == 4
    listing = runner.invoke(app, ["signals", "transactions", "--ticker", "synw", "--db", str(db)])
    rows = json.loads(listing.output)
    assert [r["accession"][-2:] for r in rows] == ["01", "02", "03", "08"]
    assert rows[-1]["accepted_at"] is None and rows[-1]["owners"] == 2
    with insider_store.open_store(db) as connection:
        run = connection.execute("SELECT kind, status, snapshots FROM runs").fetchone()
    assert (run["kind"], run["status"]) == ("edgar.ingest", "complete")
    assert set(json.loads(run["snapshots"])) == {"insider_store_before", "insider_store_after"}
