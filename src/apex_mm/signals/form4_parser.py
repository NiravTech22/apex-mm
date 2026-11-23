"""Parse SEC Form 4 / 4/A ownership XML and full EDGAR submissions into normalized rows.

The acceptance timestamp is not part of the ownership XML. It comes from the
`<ACCEPTANCE-DATETIME>` header of the full submission text (Eastern time) or is
supplied by the caller; it is never derived from the transaction date.
"""

import hashlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
ACCESSION = re.compile(r"^\d{10}-\d{2}-\d{6}$")
PLAN_TEXT = re.compile(r"10b5\s*[-‐‑‒–]\s*1", re.IGNORECASE)
FORM_TYPES = {"4", "4/A"}


class Form4ParseError(ValueError):
    """A filing that cannot be normalized; the caller quarantines it with this reason."""


@dataclass(frozen=True)
class Owner:
    cik: str
    name: str
    is_director: bool = False
    is_officer: bool = False
    is_ten_percent: bool = False
    is_other: bool = False
    officer_title: str | None = None
    other_text: str | None = None


@dataclass(frozen=True)
class Transaction:
    seq: int
    table: str  # "non_derivative" | "derivative"
    security_title: str | None
    transaction_date: str | None
    code: str
    acquired_disposed: str | None
    shares: Decimal | None
    price: Decimal | None
    shares_after: Decimal | None
    direct_indirect: str | None
    nature_of_ownership: str | None = None
    deemed_execution_date: str | None = None
    form_type: str | None = None
    equity_swap: bool | None = None
    conversion_price: Decimal | None = None
    exercise_date: str | None = None
    expiration_date: str | None = None
    underlying_title: str | None = None
    underlying_shares: Decimal | None = None
    footnote_ids: tuple[str, ...] = ()
    footnote_10b5_1: bool = False

    @property
    def value(self) -> Decimal | None:
        if self.shares is None or self.price is None:
            return None
        return self.shares * self.price


@dataclass(frozen=True)
class Filing:
    accession: str
    form_type: str
    issuer_cik: str
    issuer_name: str | None
    issuer_ticker: str | None
    period_of_report: str | None
    accepted_at: datetime | None  # UTC
    filed_date: str | None
    owners: tuple[Owner, ...]
    transactions: tuple[Transaction, ...]
    footnotes: dict[str, str] = field(default_factory=dict)
    aff10b5one: bool | None = None
    date_of_original_submission: str | None = None
    remarks: str | None = None
    source: str = ""
    document_sha256: str = ""

    @property
    def accepted_at_text(self) -> str | None:
        return utc_text(self.accepted_at) if self.accepted_at else None


@dataclass(frozen=True)
class Quarantined:
    source: str
    reference: str
    reason: str
    document_sha256: str


def utc_text(moment: datetime) -> str:
    """Fixed-width UTC text so lexical order equals time order in SQLite."""
    if moment.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_cik(value) -> str:
    text = str(value or "").strip()
    if not text.isdigit() or int(text) == 0 or len(text) > 10:
        raise Form4ParseError(f"invalid CIK: {value!r}")
    return text.zfill(10)


def eastern_acceptance(text: str) -> datetime:
    """`YYYYMMDDHHMMSS` acceptance header (US/Eastern) to an aware UTC datetime."""
    try:
        local = datetime.strptime(text.strip(), "%Y%m%d%H%M%S")
    except ValueError as exc:
        raise Form4ParseError(f"invalid acceptance datetime: {text!r}") from exc
    return local.replace(tzinfo=EASTERN).astimezone(UTC)


def _text(element, path: str) -> str | None:
    if element is None:
        return None
    found = element.find(path)
    if found is None or found.text is None:
        return None
    value = found.text.strip()
    return value or None


def _value(element, path: str) -> str | None:
    """Ownership XML wraps most scalars in <value>; some (codes, CIKs) are bare."""
    node = element.find(path) if element is not None else None
    if node is None:
        return None
    if node.find("value") is not None:
        return _text(node, "value")
    return (node.text or "").strip() or None


def _bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "y", "yes"):
        return True
    if lowered in ("0", "false", "n", "no"):
        return False
    raise Form4ParseError(f"invalid boolean: {raw!r}")


def _decimal(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation as exc:
        raise Form4ParseError(f"invalid number: {raw!r}") from exc
    if not value.is_finite() or value < 0:
        raise Form4ParseError(f"invalid number: {raw!r}")
    return value


def _date(raw: str | None) -> str | None:
    if raw is None:
        return None
    try:
        return date.fromisoformat(raw[:10]).isoformat()  # drops an optional zone suffix
    except ValueError as exc:
        raise Form4ParseError(f"invalid date: {raw!r}") from exc


def _owner(element) -> Owner:
    relationship = element.find("reportingOwnerRelationship")
    name = _text(element, "reportingOwnerId/rptOwnerName")
    if not name:
        raise Form4ParseError("reporting owner without a name")
    return Owner(
        cik=normalize_cik(_text(element, "reportingOwnerId/rptOwnerCik")),
        name=name,
        is_director=bool(_bool(_text(relationship, "isDirector"))),
        is_officer=bool(_bool(_text(relationship, "isOfficer"))),
        is_ten_percent=bool(_bool(_text(relationship, "isTenPercentOwner"))),
        is_other=bool(_bool(_text(relationship, "isOther"))),
        officer_title=_text(relationship, "officerTitle"),
        other_text=_text(relationship, "otherText"),
    )


def _transaction(element, seq: int, table: str, footnotes: dict[str, str]) -> Transaction:
    code = _text(element, "transactionCoding/transactionCode")
    if not code:
        raise Form4ParseError(f"transaction {seq} has no transaction code")
    ids = tuple(dict.fromkeys(n.get("id") for n in element.iter("footnoteId") if n.get("id")))
    acquired = _value(element, "transactionAmounts/transactionAcquiredDisposedCode")
    if acquired not in (None, "A", "D"):
        raise Form4ParseError(f"invalid acquired/disposed code: {acquired!r}")
    return Transaction(
        seq=seq,
        table=table,
        security_title=_value(element, "securityTitle"),
        transaction_date=_date(_value(element, "transactionDate")),
        deemed_execution_date=_date(_value(element, "deemedExecutionDate")),
        form_type=_text(element, "transactionCoding/transactionFormType"),
        code=code.upper(),
        equity_swap=_bool(_text(element, "transactionCoding/equitySwapInvolved")),
        acquired_disposed=acquired,
        shares=_decimal(_value(element, "transactionAmounts/transactionShares")),
        price=_decimal(_value(element, "transactionAmounts/transactionPricePerShare")),
        shares_after=_decimal(
            _value(element, "postTransactionAmounts/sharesOwnedFollowingTransaction")
        ),
        direct_indirect=_value(element, "ownershipNature/directOrIndirectOwnership"),
        nature_of_ownership=_value(element, "ownershipNature/natureOfOwnership"),
        conversion_price=_decimal(_value(element, "conversionOrExercisePrice")),
        exercise_date=_date(_value(element, "exerciseDate")),
        expiration_date=_date(_value(element, "expirationDate")),
        underlying_title=_value(element, "underlyingSecurity/underlyingSecurityTitle"),
        underlying_shares=_decimal(_value(element, "underlyingSecurity/underlyingSecurityShares")),
        footnote_ids=ids,
        footnote_10b5_1=any(PLAN_TEXT.search(footnotes.get(i, "")) for i in ids),
    )


def parse_ownership_xml(
    document: bytes,
    *,
    accession: str,
    accepted_at: datetime | None,
    filed_date: str | None = None,
    source: str = "",
) -> Filing:
    if not ACCESSION.match(accession or ""):
        raise Form4ParseError(f"invalid accession number: {accession!r}")
    if b"<!DOCTYPE" in document[:4096].upper():
        raise Form4ParseError("DOCTYPE declarations are not accepted")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise Form4ParseError(f"malformed XML: {exc}") from None
    if root.tag != "ownershipDocument":
        raise Form4ParseError(f"unexpected root element: {root.tag}")
    form_type = _text(root, "documentType")
    if form_type not in FORM_TYPES:
        raise Form4ParseError(f"not a Form 4 or 4/A: {form_type!r}")
    owners = tuple(_owner(o) for o in root.findall("reportingOwner"))
    if not owners:
        raise Form4ParseError("filing has no reporting owner")
    if len({o.cik for o in owners}) != len(owners):
        raise Form4ParseError("duplicate reporting owner")
    footnotes = {
        n.get("id"): " ".join((n.text or "").split())
        for n in root.findall("footnotes/footnote")
        if n.get("id")
    }
    transactions = []
    for table, path in (
        ("non_derivative", "nonDerivativeTable/nonDerivativeTransaction"),
        ("derivative", "derivativeTable/derivativeTransaction"),
    ):
        for element in root.findall(path):
            transactions.append(_transaction(element, len(transactions), table, footnotes))
    return Filing(
        accession=accession,
        form_type=form_type,
        issuer_cik=normalize_cik(_text(root, "issuer/issuerCik")),
        issuer_name=_text(root, "issuer/issuerName"),
        issuer_ticker=(_text(root, "issuer/issuerTradingSymbol") or "").upper() or None,
        period_of_report=_date(_text(root, "periodOfReport")),
        accepted_at=accepted_at.astimezone(UTC) if accepted_at else None,
        filed_date=filed_date,
        owners=owners,
        transactions=tuple(transactions),
        footnotes=footnotes,
        aff10b5one=_bool(_text(root, "aff10b5One")),
        date_of_original_submission=_date(_text(root, "dateOfOriginalSubmission")),
        remarks=_text(root, "remarks"),
        source=source,
        document_sha256=hashlib.sha256(document).hexdigest(),
    )


def _header(text: str, label: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(label)}:\s*(\S+)\s*$", text, re.MULTILINE)
    return match.group(1) if match else None


def parse_submission(raw: bytes, *, source: str = "") -> Filing:
    """Full `.txt` EDGAR submission: SGML header plus the embedded ownership XML."""
    text = raw.decode("utf-8", "replace")
    accepted = re.search(r"<ACCEPTANCE-DATETIME>\s*(\d{14})", text)
    if not accepted:
        raise Form4ParseError("submission has no ACCEPTANCE-DATETIME header")
    accession = _header(text, "ACCESSION NUMBER")
    if not accession:
        raise Form4ParseError("submission has no ACCESSION NUMBER header")
    filed = _header(text, "FILED AS OF DATE")
    xml = re.search(r"<XML>\s*(.*?)\s*</XML>", text, re.DOTALL)
    if not xml:
        raise Form4ParseError("submission has no embedded ownership XML")
    filing = parse_ownership_xml(
        xml.group(1).encode("utf-8"),
        accession=accession,
        accepted_at=eastern_acceptance(accepted.group(1)),
        filed_date=f"{filed[:4]}-{filed[4:6]}-{filed[6:8]}" if filed and len(filed) == 8 else None,
        source=source,
    )
    # Identity of the stored document is the full submission, not only the XML part.
    return Filing(**{**filing.__dict__, "document_sha256": hashlib.sha256(raw).hexdigest()})
