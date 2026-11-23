"""EDGAR Form 4 sources behind one small interface.

- `SECClient`: descriptive User-Agent from `APEX_SEC_USER_AGENT` (never stored in
  code or config), at most `max_rps` requests per second (default 5), retries
  with exponential backoff for 429/5xx and connection errors, on-disk cache.
  HTTP 403 is reported immediately and never retried in a loop.
- `LiveFeedSource`: EDGAR "current filings" Atom feed, then each full submission.
- `DatasetSource`: SEC quarterly Insider Transactions Data Sets (TSV, folder or zip).
  The data sets carry filing dates only, so acceptance times come from an optional
  `ACCEPTANCE.tsv` (an APEX extension, not an SEC file); filings without one are
  stored undated and excluded from signals.
- `DirectorySource`: full-submission `.txt` files on disk (tests and offline use).
"""

import csv
import hashlib
import io
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import requests

from apex_mm.signals.form4_parser import (
    ACCESSION,
    FORM_TYPES,
    PLAN_TEXT,
    Filing,
    Form4ParseError,
    Owner,
    Quarantined,
    Transaction,
    eastern_acceptance,
    normalize_cik,
    parse_submission,
)

log = logging.getLogger("apex_mm.edgar")

SEC_HOSTS = {"www.sec.gov", "data.sec.gov"}
CURRENT_FEED = (
    "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&company=&dateb="
    "&owner=include&start={start}&count=100&output=atom"
)
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
RETRY_STATUS = {429, 500, 502, 503, 504}


class SECConfigError(RuntimeError):
    pass


class SECAccessError(RuntimeError):
    def __init__(self, status: int | None, url: str, detail: str = ""):
        self.status = status
        super().__init__(f"SEC request failed ({status or detail or 'connection error'}): {url}")


def user_agent_from_env() -> str:
    value = os.environ.get("APEX_SEC_USER_AGENT", "").strip()
    if not value or "@" not in value or " " not in value:
        raise SECConfigError(
            "Set APEX_SEC_USER_AGENT to a descriptive name and contact email, "
            "for example 'ApexResearch admin@yourdomain'. It is read from the environment only."
        )
    return value


class SECClient:
    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: Path = Path("data/edgar-cache"),
        max_rps: float = 5.0,
        retries: int = 3,
        backoff_seconds: float = 1.0,
        session=None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not 0 < max_rps <= 10:
            raise ValueError("SEC fair access allows at most 10 requests per second")
        self.user_agent = user_agent or user_agent_from_env()
        self.cache_dir = Path(cache_dir)
        self.interval = 1.0 / max_rps
        self.retries = retries
        self.backoff = backoff_seconds
        self.session = session or requests.Session()
        self.clock, self.sleep = clock, sleep
        self.last_request: float | None = None
        self.requests_made = 0

    def _cache_path(self, url: str) -> Path:
        key = hashlib.sha256(url.encode()).hexdigest()
        return self.cache_dir / key[:2] / key

    def _throttle(self) -> None:
        if self.last_request is not None:
            wait = self.last_request + self.interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self.last_request = self.clock()

    def get(self, url: str, *, max_age: float | None = None, use_cache: bool = True) -> bytes:
        """GET with caching. `max_age=None` caches forever (immutable archive documents)."""
        if urlparse(url).hostname not in SEC_HOSTS or urlparse(url).scheme != "https":
            raise ValueError(f"refusing non-SEC URL: {url}")
        path = self._cache_path(url)
        meta = path.with_suffix(".json")
        if use_cache and path.exists() and meta.exists():
            stored = json.loads(meta.read_text(encoding="utf-8"))
            if max_age is None or time.time() - stored["retrieved_epoch"] <= max_age:
                return path.read_bytes()
        content = self.fetch(url)
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            meta.write_text(
                json.dumps({"url": url, "retrieved_epoch": time.time()}), encoding="utf-8"
            )
        return content

    def fetch(self, url: str, retries: int | None = None) -> bytes:
        attempts = (self.retries if retries is None else retries) + 1
        for attempt in range(attempts):
            self._throttle()
            self.requests_made += 1
            try:
                response = self.session.get(
                    url,
                    headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
                    timeout=30,
                    allow_redirects=False,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt + 1 == attempts:
                    raise SECAccessError(None, url, type(exc).__name__) from None
                self.sleep(self.backoff * 2**attempt)
                continue
            if response.status_code == 200:
                return response.content
            if response.status_code in RETRY_STATUS and attempt + 1 < attempts:
                retry_after = response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else self.backoff * 2**attempt
                log.warning("SEC HTTP %s, retrying in %.1fs: %s", response.status_code, delay, url)
                self.sleep(delay)
                continue
            raise SECAccessError(response.status_code, url)
        raise AssertionError("unreachable")


def probe(client: SECClient, url: str = TICKERS_URL) -> dict:
    """Exactly one uncached request, no retries, to record the live access status."""
    try:
        content = client.fetch(url, retries=0)
    except SECAccessError as exc:
        return {"url": url, "status": exc.status, "ok": False, "error": str(exc)}
    return {"url": url, "status": 200, "ok": True, "bytes": len(content)}


class FilingSource(Protocol):
    name: str

    def filings(self, since: date) -> Iterator[Filing | Quarantined]: ...


def _filing_day(filing: Filing) -> date | None:
    if filing.filed_date:
        return date.fromisoformat(filing.filed_date)
    if filing.accepted_at:
        return filing.accepted_at.date()
    return None


@dataclass
class DirectorySource:
    directory: Path
    name: str = "directory"

    def filings(self, since: date) -> Iterator[Filing | Quarantined]:
        for path in sorted(Path(self.directory).glob("*.txt")):
            raw = path.read_bytes()
            reference = path.name
            try:
                filing = parse_submission(raw, source=f"{self.name}:{reference}")
            except Form4ParseError as exc:
                yield Quarantined(self.name, reference, str(exc), hashlib.sha256(raw).hexdigest())
                continue
            day = _filing_day(filing)
            if day is None or day >= since:
                yield filing


def archive_url(cik: str, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}.txt"


def index_url(cik: str, accession: str) -> str:
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
        f"{accession.replace('-', '')}/{accession}-index.htm"
    )


ATOM = "{http://www.w3.org/2005/Atom}"


def parse_current_feed(content: bytes) -> list[dict]:
    """Entries of the EDGAR current-filings Atom feed: accession, archive CIK, updated time."""
    root = ET.fromstring(content)
    entries = []
    for entry in root.findall(f"{ATOM}entry"):
        link = entry.find(f"{ATOM}link")
        href = link.get("href", "") if link is not None else ""
        match = re.search(r"/data/(\d+)/\d{18}/(\d{10}-\d{2}-\d{6})-index", href)
        category = entry.find(f"{ATOM}category")
        form = category.get("term") if category is not None else None
        updated = entry.findtext(f"{ATOM}updated")
        if match and form in FORM_TYPES:
            entries.append(
                {"cik": match.group(1), "accession": match.group(2), "form": form,
                 "updated": datetime.fromisoformat(updated) if updated else None}
            )
    return entries


@dataclass
class LiveFeedSource:
    client: SECClient
    max_pages: int = 4
    name: str = "edgar-live"

    def filings(self, since: date) -> Iterator[Filing | Quarantined]:
        seen = set()
        for page in range(self.max_pages):
            feed = self.client.get(CURRENT_FEED.format(start=page * 100), max_age=60)
            entries = parse_current_feed(feed)
            if not entries:
                return
            for entry in entries:
                if entry["accession"] in seen:
                    continue  # the feed lists each filing for issuer and reporting owner
                seen.add(entry["accession"])
                raw = self.client.get(archive_url(entry["cik"], entry["accession"]))
                try:
                    filing = parse_submission(raw, source=f"{self.name}:{entry['accession']}")
                except Form4ParseError as exc:
                    yield Quarantined(self.name, entry["accession"], str(exc),
                                      hashlib.sha256(raw).hexdigest())
                    continue
                day = _filing_day(filing)
                if day is None or day >= since:
                    yield filing
            oldest = min((e["updated"] for e in entries if e["updated"]), default=None)
            if oldest is not None and oldest.date() < since:
                return


# --- quarterly Insider Transactions Data Sets --------------------------------------------

MONTHS = {m: i for i, m in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1)}


def dataset_date(raw: str | None) -> str | None:
    """Data set dates are `DD-MON-YYYY`; ISO dates are also accepted."""
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    match = re.fullmatch(r"(\d{2})-([A-Za-z]{3})-(\d{4})", text)
    try:
        if match:
            return date(int(match.group(3)), MONTHS[match.group(2).upper()],
                        int(match.group(1))).isoformat()
        return date.fromisoformat(text[:10]).isoformat()
    except (KeyError, ValueError) as exc:
        raise Form4ParseError(f"invalid data set date: {raw!r}") from exc


def _number(raw: str | None) -> Decimal | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = Decimal(raw.strip().replace(",", ""))
    except InvalidOperation as exc:
        raise Form4ParseError(f"invalid data set number: {raw!r}") from exc
    if not value.is_finite() or value < 0:
        raise Form4ParseError(f"invalid data set number: {raw!r}")
    return value


def _flag(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in ("1", "true", "y", "yes")


class _Tables:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.archive = zipfile.ZipFile(self.path) if self.path.suffix.lower() == ".zip" else None

    def read(self, name: str, required: bool = True) -> list[dict]:
        if self.archive is not None:
            members = {Path(n).name.upper(): n for n in self.archive.namelist()}
            member = members.get(name.upper())
            if member is None:
                if required:
                    raise FileNotFoundError(f"{name} missing from {self.path}")
                return []
            text = self.archive.read(member).decode("utf-8-sig")
        else:
            candidates = [p for p in self.path.iterdir() if p.name.upper() == name.upper()]
            if not candidates:
                if required:
                    raise FileNotFoundError(f"{name} missing from {self.path}")
                return []
            text = candidates[0].read_text(encoding="utf-8-sig")
        return list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))


@dataclass
class DatasetSource:
    path: Path
    name: str = "sec-dataset"

    def __post_init__(self):
        self.path = Path(self.path)

    def filings(self, since: date) -> Iterator[Filing | Quarantined]:
        tables = _Tables(self.path)
        grouped: dict[str, dict[str, list[dict]]] = {}
        for table in ("REPORTINGOWNER", "NONDERIV_TRANS", "DERIV_TRANS", "FOOTNOTES"):
            for row in tables.read(f"{table}.tsv", required=table == "REPORTINGOWNER"):
                grouped.setdefault(row.get("ACCESSION_NUMBER", ""), {}).setdefault(
                    table, []).append(row)
        accepted = {
            r["ACCESSION_NUMBER"]: r["ACCEPTANCE_DATETIME"]
            for r in tables.read("ACCEPTANCE.tsv", required=False)
        }
        for row in tables.read("SUBMISSION.tsv"):
            accession = (row.get("ACCESSION_NUMBER") or "").strip()
            digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            if (row.get("DOCUMENT_TYPE") or "").strip() not in FORM_TYPES:
                continue  # Forms 3 and 5 are outside this pipeline
            try:
                filing = self._filing(row, grouped.get(accession, {}), accepted.get(accession),
                                      digest)
            except (Form4ParseError, KeyError) as exc:
                yield Quarantined(self.name, accession or "<missing accession>", str(exc), digest)
                continue
            if filing.filed_date is None or date.fromisoformat(filing.filed_date) >= since:
                yield filing

    def _filing(self, row: dict, related: dict, accepted: str | None, digest: str) -> Filing:
        accession = row["ACCESSION_NUMBER"].strip()
        if not ACCESSION.match(accession):
            raise Form4ParseError(f"invalid accession number: {accession!r}")
        footnotes = {
            f["FOOTNOTE_ID"].strip(): " ".join((f.get("FOOTNOTE_TXT") or "").split())
            for f in related.get("FOOTNOTES", [])
        }
        owners = []
        for o in related.get("REPORTINGOWNER", []):
            relationship = (o.get("RPTOWNER_RELATIONSHIP") or "").lower()
            owners.append(Owner(
                cik=normalize_cik(o.get("RPTOWNERCIK")),
                name=(o.get("RPTOWNERNAME") or "").strip() or "<unnamed>",
                is_director="director" in relationship,
                is_officer="officer" in relationship,
                is_ten_percent="tenpercent" in relationship.replace(" ", ""),
                is_other="other" in relationship,
                officer_title=(o.get("RPTOWNER_TITLE") or "").strip() or None,
                other_text=(o.get("RPTOWNER_TXT") or "").strip() or None,
            ))
        if not owners:
            raise Form4ParseError("filing has no reporting owner")
        transactions = []
        for table, key, sk in (("non_derivative", "NONDERIV_TRANS", "NONDERIV_TRANS_SK"),
                               ("derivative", "DERIV_TRANS", "DERIV_TRANS_SK")):
            rows = sorted(related.get(key, []), key=lambda r, s=sk: int(r.get(s) or 0))
            for t in rows:
                code = (t.get("TRANS_CODE") or "").strip().upper()
                if not code:
                    raise Form4ParseError("transaction has no transaction code")
                ids = tuple(dict.fromkeys(
                    i.strip() for column, value in t.items()
                    if column and column.endswith("_FN") and value for i in value.split(",")
                    if i.strip()
                ))
                transactions.append(Transaction(
                    seq=len(transactions), table=table,
                    security_title=(t.get("SECURITY_TITLE") or "").strip() or None,
                    transaction_date=dataset_date(t.get("TRANS_DATE")),
                    deemed_execution_date=dataset_date(t.get("DEEMED_EXECUTION_DATE")),
                    form_type=(t.get("TRANS_FORM_TYPE") or "").strip() or None,
                    code=code, equity_swap=_flag(t.get("EQUITY_SWAP_INVOLVED")),
                    acquired_disposed=(t.get("TRANS_ACQUIRED_DISP_CD") or "").strip() or None,
                    shares=_number(t.get("TRANS_SHARES")),
                    price=_number(t.get("TRANS_PRICEPERSHARE")),
                    shares_after=_number(t.get("SHRS_OWND_FOLWNG_TRANS")),
                    direct_indirect=(t.get("DIRECT_INDIRECT_OWNERSHIP") or "").strip() or None,
                    nature_of_ownership=(t.get("NATURE_OF_OWNERSHIP") or "").strip() or None,
                    conversion_price=_number(t.get("CONV_EXERCISE_PRICE")),
                    exercise_date=dataset_date(t.get("EXERCISE_DATE") or t.get("EXCERCISE_DATE")),
                    expiration_date=dataset_date(t.get("EXPIRATION_DATE")),
                    underlying_title=(t.get("UNDLYNG_SEC_TITLE") or "").strip() or None,
                    underlying_shares=_number(t.get("UNDLYNG_SEC_SHARES")),
                    footnote_ids=ids,
                    footnote_10b5_1=any(PLAN_TEXT.search(footnotes.get(i, "")) for i in ids),
                ))
        return Filing(
            accession=accession,
            form_type=row["DOCUMENT_TYPE"].strip(),
            issuer_cik=normalize_cik(row.get("ISSUERCIK")),
            issuer_name=(row.get("ISSUERNAME") or "").strip() or None,
            issuer_ticker=(row.get("ISSUERTRADINGSYMBOL") or "").strip().upper() or None,
            period_of_report=dataset_date(row.get("PERIOD_OF_REPORT")),
            accepted_at=eastern_acceptance(accepted) if accepted else None,
            filed_date=dataset_date(row.get("FILING_DATE")),
            owners=tuple(owners),
            transactions=tuple(transactions),
            footnotes=footnotes,
            aff10b5one=_flag(row.get("AFF10B5ONE")),
            date_of_original_submission=dataset_date(row.get("DATE_OF_ORIG_SUB")),
            remarks=(row.get("REMARKS") or "").strip() or None,
            source=f"{self.name}:{self.path.name}",
            document_sha256=digest,
        )


def parse_ticker_map(content: bytes) -> list[tuple[str, str, str | None]]:
    """SEC `company_tickers.json`: {"0": {"cik_str": 320193, "ticker": "...", "title": "..."}}."""
    data = json.loads(content)
    rows = []
    for item in data.values():
        rows.append((normalize_cik(item["cik_str"]), str(item["ticker"]).upper(), item.get("title")))
    return rows
