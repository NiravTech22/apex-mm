"""Point-in-time insider purchase clusters.

A cluster is the set of distinct insiders (primary reporting owners) of one
issuer whose qualifying purchases were *accepted by the SEC* inside the
rolling window `(as_of - window_days, as_of]`. Filings accepted after the as-of
time, and amendments accepted after it, are invisible, so results for a given
as-of never depend on later data.
"""

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

from apex_mm.signals.classify import classify_insider, roles, visible_filter
from apex_mm.signals.form4_parser import EASTERN, utc_text
from apex_mm.signals.scoring import score_cluster

DEFAULT_SETTINGS = {
    "clusters": {"window_days": 30, "min_insiders": 3, "min_value": 250000},
    "real_buy": {"codes": ["P"], "exclude_10b5_1": True},
    "routine": {"lookback_years": 3, "history_codes": ["P", "S"]},
}


def parse_as_of(text: str) -> datetime:
    """A date means the end of that day in New York (EDGAR's clock); datetimes need a zone."""
    if len(text) == 10:
        return datetime.combine(date.fromisoformat(text), time(23, 59, 59), EASTERN).astimezone(UTC)
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise ValueError("as-of datetimes must include a UTC offset")
    return moment.astimezone(UTC)


def filing_link(issuer_cik: str, accession: str) -> str:
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(issuer_cik)}/"
        f"{accession.replace('-', '')}/{accession}-index.htm"
    )


def qualifying_purchases(connection, start: str, as_of: str, settings: dict,
                         issuer_cik: str | None = None) -> list[dict]:
    codes = {f"code{i}": c for i, c in enumerate(settings["real_buy"]["codes"])}
    plan = (
        "AND COALESCE(f.aff10b5one, 0) = 0 AND t.footnote_10b5_1 = 0"
        if settings["real_buy"].get("exclude_10b5_1", True) else ""
    )
    query = f"""
        SELECT f.accession, f.issuer_cik, f.issuer_ticker, f.issuer_name, f.accepted_at,
               t.seq, t.transaction_date, t.shares, t.price, t.shares_after,
               o.owner_cik, o.owner_name, o.officer_title, o.other_text, o.is_director,
               o.is_officer, o.is_ten_percent,
               (SELECT group_concat(x.owner_name, '; ') FROM filing_owners x
                 WHERE x.accession = f.accession AND x.position > 0) AS co_reporters
        FROM insider_transactions t JOIN filings f USING (accession)
        JOIN filing_owners o ON o.accession = f.accession AND o.position = 0
        WHERE t.table_kind = 'non_derivative' AND t.acquired_disposed = 'A'
          AND t.code IN ({','.join(':' + k for k in codes)})
          AND t.shares IS NOT NULL AND t.price IS NOT NULL AND t.transaction_date IS NOT NULL
          AND f.accepted_at > :start AND {visible_filter()} {plan}
          {"AND f.issuer_cik = :issuer" if issuer_cik is not None else ""}
        ORDER BY f.issuer_cik, f.accepted_at, f.accession, t.seq"""
    params = {"start": start, "as_of": as_of, "issuer": issuer_cik, **codes}
    rows = connection.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def _member(rows: list[dict], connection, as_of: str, settings: dict) -> dict:
    first = rows[0]
    shares = sum((Decimal(r["shares"]) for r in rows), Decimal(0))
    value = sum((Decimal(r["shares"]) * Decimal(r["price"]) for r in rows), Decimal(0))
    prior = None
    if first["shares_after"] is not None:
        prior = Decimal(first["shares_after"]) - Decimal(first["shares"])
    cap = Decimal(str(settings["scoring"]["relative_cap"]))
    relative = None if prior is None else (cap if prior <= 0 else shares / prior)
    routine = settings["routine"]
    return {
        "owner_cik": first["owner_cik"],
        "name": first["owner_name"],
        "roles": roles(first),
        "officer_title": first["officer_title"],
        "co_reporters": first["co_reporters"],
        "shares": str(shares),
        "value": str(value),
        "prior_holdings": None if prior is None else str(prior),
        "relative_size": None if relative is None else str(relative.quantize(Decimal("0.000001"))),
        "classification": classify_insider(
            connection, first["owner_cik"], date.fromisoformat(first["transaction_date"]), as_of,
            routine["lookback_years"], routine["history_codes"],
        ),
        "purchases": [
            {
                "accession": r["accession"],
                "seq": r["seq"],
                "accepted_at": r["accepted_at"],
                "transaction_date": r["transaction_date"],
                "shares": r["shares"],
                "price": r["price"],
                "value": str(Decimal(r["shares"]) * Decimal(r["price"])),
                "link": filing_link(r["issuer_cik"], r["accession"]),
            }
            for r in rows
        ],
    }


def detect_clusters(connection, as_of: datetime, settings: dict,
                    liquidity: dict[str, Decimal] | None = None,
                    only_issuer: str | None = None) -> list[dict]:
    params = settings["clusters"]
    as_of_text = utc_text(as_of)
    start_text = utc_text(as_of - timedelta(days=params["window_days"]))
    by_issuer: dict[str, dict[str, list[dict]]] = {}
    for row in qualifying_purchases(connection, start_text, as_of_text, settings, only_issuer):
        by_issuer.setdefault(row["issuer_cik"], {}).setdefault(row["owner_cik"], []).append(row)
    clusters = []
    for issuer_cik, owners in by_issuer.items():
        if len(owners) < params["min_insiders"]:
            continue
        members = [_member(rows, connection, as_of_text, settings) for rows in owners.values()]
        total = sum((Decimal(m["value"]) for m in members), Decimal(0))
        if total < Decimal(str(params["min_value"])):
            continue
        members.sort(key=lambda m: (m["purchases"][0]["accepted_at"], m["owner_cik"]))
        accepted = [p["accepted_at"] for m in members for p in m["purchases"]]
        latest = max((r for rows in owners.values() for r in rows),
                     key=lambda r: (r["accepted_at"], r["accession"]))
        ticker = latest["issuer_ticker"]  # as reported on the latest visible filing
        scored = score_cluster(
            [{**m, "relative_size": None if m["relative_size"] is None
              else Decimal(m["relative_size"])} for m in members],
            total, settings["scoring"], (liquidity or {}).get(ticker or ""),
        )
        clusters.append({
            "issuer_cik": issuer_cik,
            "ticker": ticker,
            "issuer_name": latest["issuer_name"],
            "as_of": as_of_text,
            "window_days": params["window_days"],
            "window_start_exclusive": start_text,
            "insiders": len(members),
            "total_value": str(total),
            "first_filing_at": min(accepted),
            "last_filing_at": max(accepted),
            "members": members,
            "score": scored,
        })
    clusters.sort(key=lambda c: (-Decimal(c["score"]["total"]), c["issuer_cik"]))
    return clusters
