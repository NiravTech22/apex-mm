"""Routine vs opportunistic insiders (Cohen, Malloy and Pomorski, 2012), point-in-time.

An insider is routine for a trade in calendar month M of year Y if they traded in
month M in each of the previous `lookback_years` years. Otherwise they are
opportunistic. Insiders without at least one trade in each of those years are
labelled opportunistic and flagged `insufficient_history`. Only trades whose
filings were accepted (and not superseded) at or before the as-of time count.
"""

from datetime import date

ROLE_PATTERNS = (
    ("ceo", ("chief executive", "ceo")),
    ("cfo", ("chief financial", "cfo")),
    ("chair", ("chair",)),
    ("president", ("president",)),
)


def roles(owner: dict) -> list[str]:
    """Role labels from the reporting-owner relationship and officer title."""
    text = " ".join(filter(None, (owner.get("officer_title"), owner.get("other_text")))).lower()
    found = [role for role, needles in ROLE_PATTERNS
             if any(n in text for n in needles) and not (role == "president" and "vice" in text)]
    if owner.get("is_officer"):
        found.append("officer")
    if owner.get("is_director"):
        found.append("director")
    if owner.get("is_ten_percent"):
        found.append("ten_percent_owner")
    return found or ["other"]


def visible_filter(alias: str = "f") -> str:
    """SQL predicate: filing accepted at or before :as_of and not yet superseded then."""
    return (
        f"{alias}.accepted_at IS NOT NULL AND {alias}.accepted_at <= :as_of AND NOT EXISTS ("
        f"SELECT 1 FROM filings a WHERE a.amends_accession = {alias}.accession "
        f"AND a.accepted_at IS NOT NULL AND a.accepted_at <= :as_of)"
    )


def trade_history(connection, owner_cik: str, as_of: str, codes: list[str]) -> list[date]:
    named = {f"code{i}": c for i, c in enumerate(codes)}
    query = (
        "SELECT DISTINCT t.transaction_date FROM insider_transactions t "
        "JOIN filings f USING (accession) "
        "JOIN filing_owners o ON o.accession = f.accession "
        "WHERE o.owner_cik = :owner AND t.table_kind = 'non_derivative' "
        f"AND t.code IN ({','.join(':' + k for k in named)}) "
        f"AND t.transaction_date IS NOT NULL AND {visible_filter()}"
    )
    rows = connection.execute(query, {"owner": owner_cik, "as_of": as_of, **named}).fetchall()
    return [date.fromisoformat(r[0]) for r in rows]


def classify(history: list[date], trade_date: date, lookback_years: int = 3) -> dict:
    prior_years = [trade_date.year - k for k in range(1, lookback_years + 1)]
    traded = {d.year for d in history}
    same_month = {d.year for d in history if d.month == trade_date.month}
    insufficient = not all(y in traded for y in prior_years)
    routine = not insufficient and all(y in same_month for y in prior_years)
    return {
        "status": "routine" if routine else "opportunistic",
        "insufficient_history": insufficient,
        "years_checked": prior_years,
        "years_with_same_month_trade": sorted(y for y in prior_years if y in same_month),
    }


def classify_insider(connection, owner_cik: str, trade_date: date, as_of: str,
                     lookback_years: int = 3, codes=("P", "S")) -> dict:
    history = [d for d in trade_history(connection, owner_cik, as_of, list(codes))
               if d.year < trade_date.year]
    return classify(history, trade_date, lookback_years)
