"""Backtest events from the insider store, replayed filing by filing with no look-ahead.

For each issuer, every acceptance timestamp of a qualifying-purchase filing is
a candidate moment. At each moment the M4 cluster rule is evaluated exactly as
`signals clusters --as-of <moment>` would (same visibility, amendment and
classification logic). An event is a moment at which the issuer qualifies
but did not one second earlier: the filing timestamp of the completing member. Overlap control (cooldown) is applied by the backtest on
its trading calendar.
"""

from datetime import datetime, timedelta
from decimal import Decimal

from apex_mm.signals.backtest import utc
from apex_mm.signals.classify import visible_filter
from apex_mm.signals.clusters import detect_clusters
from apex_mm.signals.form4_parser import utc_text


def _candidates(connection, settings: dict, start: str, end: str) -> list[tuple[str, str]]:
    codes = {f"code{i}": c for i, c in enumerate(settings["real_buy"]["codes"])}
    plan = ("AND COALESCE(f.aff10b5one, 0) = 0 AND t.footnote_10b5_1 = 0"
            if settings["real_buy"].get("exclude_10b5_1", True) else "")
    query = f"""
        SELECT DISTINCT f.issuer_cik, f.accepted_at
        FROM insider_transactions t JOIN filings f USING (accession)
        WHERE t.table_kind = 'non_derivative' AND t.acquired_disposed = 'A'
          AND t.code IN ({','.join(':' + k for k in codes)})
          AND t.shares IS NOT NULL AND t.price IS NOT NULL
          AND f.accepted_at IS NOT NULL AND f.accepted_at > :start AND f.accepted_at <= :end
          {plan}
        ORDER BY f.issuer_cik, f.accepted_at"""
    return [(r[0], r[1]) for r in connection.execute(query, {"start": start, "end": end, **codes})]


def _opportunistic_qualifies(cluster: dict, params: dict) -> bool:
    members = [m for m in cluster["members"] if m["classification"]["status"] == "opportunistic"]
    value = sum((Decimal(m["value"]) for m in members), Decimal(0))
    return len(members) >= params["min_insiders"] and value >= Decimal(str(params["min_value"]))


def events_from_store(connection, settings: dict, start: datetime, end: datetime) -> list[dict]:
    params = settings["clusters"]
    events = []
    second = timedelta(seconds=1)
    for issuer, accepted in _candidates(connection, settings, utc_text(start), utc_text(end)):
        moment = utc(accepted)
        clusters = detect_clusters(connection, moment, settings, None, issuer)
        if clusters and not detect_clusters(connection, moment - second, settings, None, issuer):
            cluster = clusters[0]
            purchases = [p for m in cluster["members"] for p in m["purchases"]]
            roles = {r for m in cluster["members"] for r in m["roles"]}
            events.append({
                "event_id": f"{issuer}-{accepted}",
                "ticker": (cluster["ticker"] or "").upper(),
                "issuer_cik": issuer,
                "issuer_name": cluster["issuer_name"],
                "accepted_at": accepted,
                "trade_date": max(p["transaction_date"] for p in purchases),
                "insiders": cluster["insiders"],
                "total_value": cluster["total_value"],
                "ceo_cfo": bool(roles & {"ceo", "cfo"}),
                "opportunistic_only": _opportunistic_qualifies(cluster, params),
                "score": cluster["score"]["total"],
                "accessions": sorted({p["accession"] for p in purchases}),
                "members": sorted(f"{p['accession']}#{p['seq']}" for p in purchases),
            })
    return events


def purchase_activity(connection, settings: dict, end: datetime) -> dict[str, list[str]]:
    """Acceptance times of every qualifying purchase, by filing ticker (placebo exclusion)."""
    codes = {f"code{i}": c for i, c in enumerate(settings["real_buy"]["codes"])}
    plan = ("AND COALESCE(f.aff10b5one, 0) = 0 AND t.footnote_10b5_1 = 0"
            if settings["real_buy"].get("exclude_10b5_1", True) else "")
    query = f"""
        SELECT DISTINCT upper(f.issuer_ticker), f.accepted_at
        FROM insider_transactions t JOIN filings f USING (accession)
        WHERE t.table_kind = 'non_derivative' AND t.acquired_disposed = 'A'
          AND t.code IN ({','.join(':' + k for k in codes)})
          AND f.issuer_ticker IS NOT NULL AND {visible_filter()} {plan}
        ORDER BY 1, 2"""
    activity: dict[str, list[str]] = {}
    for ticker, accepted in connection.execute(query, {"as_of": utc_text(end), **codes}):
        activity.setdefault(ticker, []).append(accepted)
    return activity
