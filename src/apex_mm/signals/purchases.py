"""Neutral purchase records from the insider store (the layer features' input).

One record per qualifying non-derivative purchase row (same rule as M4: codes,
10b5-1 exclusion), primary reporting owner only, visible as of `end`. The
routine/opportunistic status is classified as of the purchase's own
acceptance time, so a record never carries later information.
"""

from datetime import date, datetime
from decimal import Decimal

from apex_mm.signals.classify import classify_insider, roles, visible_filter
from apex_mm.signals.form4_parser import utc_text


def purchase_id(accession: str, seq) -> str:
    return f"{accession}#{seq}"


def purchases_from_store(connection, settings: dict, end: datetime) -> list[dict]:
    codes = {f"code{i}": c for i, c in enumerate(settings["real_buy"]["codes"])}
    plan = ("AND COALESCE(f.aff10b5one, 0) = 0 AND t.footnote_10b5_1 = 0"
            if settings["real_buy"].get("exclude_10b5_1", True) else "")
    query = f"""
        SELECT f.accession, f.issuer_cik, f.issuer_ticker, f.accepted_at, t.seq, t.code,
               t.transaction_date, t.shares, t.price, t.shares_after,
               o.owner_cik, o.officer_title, o.other_text, o.is_director, o.is_officer,
               o.is_ten_percent
        FROM insider_transactions t JOIN filings f USING (accession)
        JOIN filing_owners o ON o.accession = f.accession AND o.position = 0
        WHERE t.table_kind = 'non_derivative' AND t.acquired_disposed = 'A'
          AND t.code IN ({','.join(':' + k for k in codes)})
          AND t.shares IS NOT NULL AND t.price IS NOT NULL AND t.transaction_date IS NOT NULL
          AND {visible_filter()} {plan}
        ORDER BY f.accepted_at, f.accession, t.seq"""
    routine = settings["routine"]
    out = []
    for r in connection.execute(query, {"as_of": utc_text(end), **codes}).fetchall():
        r = dict(r)
        shares, price = Decimal(r["shares"]), Decimal(r["price"])
        prior = None if r["shares_after"] is None else float(Decimal(r["shares_after"]) - shares)
        status = classify_insider(connection, r["owner_cik"],
                                  date.fromisoformat(r["transaction_date"]), r["accepted_at"],
                                  routine["lookback_years"], routine["history_codes"])["status"]
        out.append({"id": purchase_id(r["accession"], r["seq"]), "issuer_cik": r["issuer_cik"],
                    "ticker": (r["issuer_ticker"] or "").upper(), "owner_id": r["owner_cik"],
                    "roles": roles(r), "accepted_at": r["accepted_at"],
                    "trade_date": r["transaction_date"], "shares": float(shares),
                    "price": float(price), "value": float(shares * price),
                    "prior_holdings": prior, "code": r["code"], "status": status})
    return out
