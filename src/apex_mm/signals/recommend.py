"""Mid-cap research candidates from insider clusters, adjusted for portfolio fit.

Research output only, not investment advice. Nothing here sizes or places a
trade: the what-if weights are illustrative, fixed by configuration, and the
same for every candidate.

Point in time: clusters, prices, shares outstanding and holdings are those
visible at the as-of date. The attached backtest evidence is the latest
non-synthetic `signals.backtest` run; its creation time is reported so later
evidence is never mistaken for what was known on the as-of date.
"""

import hashlib
import json
import uuid
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from apex_mm.core import registry
from apex_mm.data import insider_store
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.data.reference import SecurityMaster
from apex_mm.portfolio.returns import base_returns, calendar, complete_rows, positions
from apex_mm.portfolio.risk import TRADING_DAYS, covariance, risk_contributions

DISCLAIMER = ("Research output only, not investment advice. Rankings are hypotheses for further "
              "research; what-if weights are illustrative and are not position sizes or orders.")
DEFAULTS = {
    "top": 10,
    "universe": {"market_cap_usd": [2.0e9, 1.0e10], "min_adv_usd": 5.0e6, "adv_days": 20,
                 "exchanges": ["XNYS", "XNAS", "ARCX", "XASE", "BATS"],
                 "exclude_holdings": True},
    "fit": {"illustrative_weight": 0.05, "risk_share_weight": 2.0, "sector_weight": 2.0,
            "correlation_weight": 2.0, "window": 252, "covariance": "sample",
            "min_coverage": 0.9, "calendar": "IJH"},
    "signals_config": "configs/signals.yaml",
}


def merged(overrides: dict | None) -> dict:
    config = json.loads(json.dumps(DEFAULTS))
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    lo, hi = config["universe"]["market_cap_usd"]
    config["universe"]["market_cap_usd"] = [float(lo), float(hi)]
    config["universe"]["min_adv_usd"] = float(config["universe"]["min_adv_usd"])
    return config


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def average_dollar_volume(bars, ticker: str, as_of: date, days: int) -> float | None:
    frame = bars.bars(ticker)
    if frame is None:
        return None
    window = frame[frame.index <= as_of].tail(days)
    if len(window) < days or (as_of - window.index[-1]) > timedelta(days=7):
        return None
    return float((window["close"] * window["volume"]).mean())


def price_context(bars, ticker: str, as_of: date) -> dict | None:
    frame = bars.bars(ticker)
    if frame is None:
        return None
    seen = frame[frame.index <= as_of]
    if seen.empty:
        return None
    year = seen.tail(TRADING_DAYS)
    adjusted = seen["adj_close"]
    context = {"last_close": float(seen["close"].iloc[-1]),
               "last_date": seen.index[-1].isoformat(),
               "high_252d": float(year["close"].max()), "low_252d": float(year["close"].min())}
    for days in (21, 63, 252):
        context[f"return_{days}d"] = (float(adjusted.iloc[-1] / adjusted.iloc[-1 - days] - 1)
                                      if len(adjusted) > days else None)
    return context


def evidence(db: Path, run_id: str | None = None, latest_allowed: bool = True) -> dict:
    """Backtest evidence: a named run, or the latest non-synthetic run when allowed.

    Recording and reproduction pass the run fixed at creation (possibly none) with
    `latest_allowed=False`, so later backtests never change a saved recommendation.
    """
    from apex_mm.signals.backtest_run import latest_backtest

    if run_id is None:
        latest = latest_backtest(db, real_only=True) if latest_allowed else None
    else:
        run = registry.load_run(db, run_id)
        path = registry.resolve(db, run["artifacts"][0])
        latest = {"run": run, "result": json.loads(path.read_text(encoding="utf-8"))}
    if latest is None:
        return {"status": "unvalidated", "run_id": None,
                "statement": "UNVALIDATED: no completed real-data signal backtest exists; this "
                             "ranking has no historical evidence behind it."}
    result, run = latest["result"], latest["run"]
    primary = result["primary"]
    if not primary["holdout_evaluated"]:
        status, statement = "unvalidated", ("UNVALIDATED: the latest real backtest has not "
                                            "evaluated its holdout. " + primary["statement"])
    elif primary["supports_signal"]:
        status, statement = "supported", primary["statement"]
    else:
        status, statement = "not_supported", ("WARNING: the latest holdout shows no significant "
                                              "effect for the primary test. "
                                              + primary["statement"])
    return {"status": status, "run_id": run["id"], "created_at": run["created_at"],
            "statement": statement, "primary_definition": primary["definition"],
            "pre_holdout": primary["pre_holdout"], "holdout": primary["holdout"],
            "limitations": result.get("limitations", [])}


def _fit(holdings: list[dict], bars, master, base: str, ticker: str, as_of: date,
         config: dict) -> dict:
    fit = config["fit"]
    held = positions(holdings, bars, as_of, base)
    names = [p["symbol"] for p in held]
    days = calendar(bars, fit["calendar"], as_of, fit["window"])
    currencies = {p["symbol"]: p["currency"] for p in held} | {ticker: "USD"}
    raw, _ = base_returns(bars, currencies, base, days)
    clean, rows = complete_rows(raw, fit["min_coverage"])
    x = clean[names + [ticker]].to_numpy(float)
    cov, _ = covariance(x, fit["covariance"])
    current = np.array([p["weight"] for p in held] + [0.0])
    weight = fit["illustrative_weight"]
    after = current * (1 - weight)
    after[-1] = weight
    vol_before = risk_contributions(current[:-1], cov[:-1, :-1])[0]
    vol_after, contributions = risk_contributions(after, cov)
    risk_share = float(contributions[-1] / vol_after)
    sd = np.sqrt(np.diag(cov))
    corr = cov[-1, :-1] / (sd[-1] * sd[:-1])
    largest = current[:-1].max()
    scaled = corr * current[:-1] / largest  # a holding's weight relative to the largest
    top = int(np.argmax(scaled))
    sector = master.sector(ticker)
    sector_after = float(sum(w for p, w in zip(held, after[:-1])
                             if master.sector(p["symbol"]) == sector) + weight)
    penalty = (fit["risk_share_weight"] * risk_share + fit["sector_weight"] * sector_after
               + fit["correlation_weight"] * max(0.0, float(scaled[top])))
    return {"available": True, "illustrative_weight": weight,
            "volatility_annual_before": vol_before * np.sqrt(TRADING_DAYS),
            "volatility_annual_after": vol_after * np.sqrt(TRADING_DAYS),
            "candidate_risk_share_after": risk_share, "sector": sector,
            "sector_weight_after": sector_after,
            "correlations": dict(zip(names, corr.round(6).tolist())),
            "most_overlapping_holding": {"symbol": names[top], "correlation": float(corr[top]),
                                         "weight": float(current[top]),
                                         "weight_scaled_correlation": float(scaled[top])},
            "penalty_terms": {
                "risk_share": fit["risk_share_weight"] * risk_share,
                "sector_concentration": fit["sector_weight"] * sector_after,
                "correlation_to_large_holding": fit["correlation_weight"]
                * max(0.0, float(scaled[top]))},
            "penalty": penalty, "estimation_rows": rows}


def recommend(db: Path, as_of: date, config: dict, bars, master: SecurityMaster,
              holdings: list[dict] | None, base: str, evidence_run: str | None = None,
              pinned: bool = False) -> dict:
    """`pinned` uses exactly `evidence_run` (possibly none); otherwise the latest real run."""
    from apex_mm.signals.clusters import detect_clusters, parse_as_of
    from apex_mm.signals.pipeline import load_settings

    settings = load_settings(Path(config["signals_config"]))
    moment = parse_as_of(as_of.isoformat())
    with insider_store.open_store(db) as connection:
        clusters = detect_clusters(connection, moment, settings)
    universe = config["universe"]
    held = {h["symbol"].upper() for h in holdings or []}
    lo, hi = universe["market_cap_usd"]
    candidates, excluded = [], []
    for cluster in clusters:
        ticker = (cluster["ticker"] or "").upper()
        reasons = []
        cap = master.market_cap(ticker, as_of, bars) if ticker else None
        adv = average_dollar_volume(bars, ticker, as_of, universe["adv_days"]) if ticker else None
        if cap is None:
            reasons.append("market cap unknown (no shares outstanding or recent price)")
        elif not lo <= cap < hi:
            reasons.append(f"market cap {cap:,.0f} outside [{lo:,.0f}, {hi:,.0f})")
        if adv is None:
            reasons.append("average dollar volume unknown")
        elif adv < universe["min_adv_usd"]:
            reasons.append(f"average dollar volume {adv:,.0f} below {universe['min_adv_usd']:,.0f}")
        if master.exchange(ticker) not in universe["exchanges"]:
            reasons.append(f"exchange {master.exchange(ticker) or 'unknown'} not in filter")
        if universe["exclude_holdings"] and ticker in held:
            reasons.append("already held")
        if reasons:
            excluded.append({"ticker": ticker, "issuer_cik": cluster["issuer_cik"],
                             "reasons": reasons})
            continue
        score = float(Decimal(cluster["score"]["total"]))
        if holdings:
            try:
                fit = _fit(holdings, bars, master, base, ticker, as_of, config)
            except ValueError as exc:
                fit = {"available": False, "reason": str(exc), "penalty": 0.0}
        else:
            fit = {"available": False, "reason": "no holdings snapshot supplied", "penalty": 0.0}
        candidates.append({
            "ticker": ticker, "issuer_cik": cluster["issuer_cik"],
            "issuer_name": cluster["issuer_name"], "market_cap_usd": cap, "adv_usd": adv,
            "exchange": master.exchange(ticker), "sector": master.sector(ticker),
            "cluster_score": score, "adjusted_score": score - fit["penalty"],
            "score_decomposition": cluster["score"],
            "cluster": {k: cluster[k] for k in ("insiders", "total_value", "first_filing_at",
                                                 "last_filing_at", "window_days")},
            "members": [{"name": m["name"], "roles": m["roles"], "title": m["officer_title"],
                         "value": m["value"], "classification": m["classification"]["status"],
                         "purchases": m["purchases"]} for m in cluster["members"]],
            "price_context": price_context(bars, ticker, as_of),
            "portfolio_fit": fit,
        })
    candidates.sort(key=lambda c: (-c["adjusted_score"], -c["cluster_score"], c["ticker"]))
    for rank, candidate in enumerate(candidates, 1):
        candidate["rank"] = rank
    proof = evidence(db, evidence_run, latest_allowed=not pinned)
    if proof.get("created_at") and proof["created_at"][:10] > as_of.isoformat():
        proof["note"] = "this evidence run was created after the as-of date"
    banner = [DISCLAIMER, proof["statement"]]
    for candidate in candidates:
        candidate["validation"] = proof["status"]
    return {"as_of": as_of.isoformat(), "banner": banner, "evidence": proof,
            "candidates": candidates[: config["top"]], "eligible": len(candidates),
            "clusters_seen": len(clusters), "excluded": excluded, "disclaimer": DISCLAIMER}


def render_text(result: dict) -> str:
    lines = [*(f"!! {line}" for line in result["banner"]), "",
             (f"Insider-cluster research candidates as of {result['as_of']} "
             f"({result['eligible']} eligible of {result['clusters_seen']} clusters)"), ""]
    for c in result["candidates"]:
        fit = c["portfolio_fit"]
        lines.append(f"{c['rank']}. {c['ticker']} {c['issuer_name']} [{c['validation']}] "
                     f"cluster score {c['cluster_score']:.4f}, fit-adjusted "
                     f"{c['adjusted_score']:.4f}")
        terms = c["score_decomposition"]["terms"]
        lines.append("   score: " + " + ".join(f"{k} {v}" for k, v in terms.items()))
        for m in c["members"]:
            for p in m["purchases"]:
                lines.append(f"   - {m['name']} ({', '.join(m['roles'])}): trade "
                             f"{p['transaction_date']}, accepted {p['accepted_at']}, "
                             f"${Decimal(p['value']):,.2f}  {p['link']}")
        if fit["available"]:
            lines.append(f"   what-if at an illustrative {fit['illustrative_weight']:.0%}: "
                         f"vol {fit['volatility_annual_before']:.4f} -> "
                         f"{fit['volatility_annual_after']:.4f}; risk share "
                         f"{fit['candidate_risk_share_after']:.3f}; closest holding "
                         f"{fit['most_overlapping_holding']['symbol']} (corr "
                         f"{fit['most_overlapping_holding']['correlation']:.2f})")
        else:
            lines.append(f"   portfolio fit not applied: {fit['reason']}")
        context = c["price_context"] or {}
        if context:
            r63 = context.get("return_63d")
            lines.append(f"   price {context['last_close']:.2f} on {context['last_date']}, "
                         f"63-day return {'n/a' if r63 is None else f'{r63:+.2%}'}")
    proof = result["evidence"]
    lines += ["", f"Evidence: {proof['statement']}"]
    if proof.get("holdout"):
        h = proof["holdout"]
        lines.append(f"Holdout primary: mean {h['mean']}, CI [{h['ci_lo']}, {h['ci_hi']}], "
                     f"p {h['p_value']}, events {h['n']}")
    for item in proof.get("limitations", []):
        lines.append(f"Limitation: {item}")
    lines.append(result["disclaimer"])
    return "\n".join(lines) + "\n"


# --- registry ----------------------------------------------------------------------------

def _inputs(db: Path, saved: dict):
    from apex_mm.portfolio.analytics_run import load_snapshot

    bars = CSVBarStore(Path(saved["bars"]))
    master = SecurityMaster.from_csv(Path(saved["securities"]),
                                     Path(saved["shares"]) if saved.get("shares") else None)
    holdings, base = None, saved.get("base_currency", "CAD")
    if saved.get("snapshot_id"):
        snapshot = load_snapshot(db, saved["snapshot_id"])
        holdings, base = snapshot["holdings"], snapshot["base_currency"]
    return bars, master, holdings, base


def run_recommend(db: Path, as_of: date, overrides: dict, bars: Path, securities: Path,
                  shares: Path | None, snapshot_id: str | None) -> dict:
    db = Path(db)
    problems = []
    if not db.exists() or not insider_store.counts(db).get("filings"):
        problems.append(f"insider store {db} has no Form 4 filings (live SEC access needs "
                        "APEX_SEC_USER_AGENT)")
    if not any(Path(bars).glob("*.csv")):
        problems.append(f"no cached daily bars in {bars} (apex-mm prices fetch needs "
                        "APCA_API_KEY_ID/APCA_API_SECRET_KEY)")
    for name, path in (("securities", securities), ("shares", shares)):
        if path is None or not Path(path).exists():
            problems.append(f"{name} file missing: {path}")
    if problems:
        raise ValueError("recommendations blocked: " + "; ".join(problems))
    config = merged(overrides)
    store = CSVBarStore(bars)
    copies = {name: registry.snapshot(Path(path), db.parent / "snapshots", db)
              for name, path in {"securities": securities, "shares": shares}.items() if path}
    proof = evidence(db)
    saved = {"as_of": as_of.isoformat(), "config": config, "bars": str(bars),
             "snapshot_id": snapshot_id, "evidence_run": proof["run_id"],
             **{name: str(registry.resolve(db, c["path"])) for name, c in copies.items()}}
    snapshots = {"insider_store": {"sha256": insider_store.content_hash(db)},
                 "bars": {"sha256": store.content_hash(), "path": registry.portable(db, bars)},
                 **copies}
    if snapshot_id:
        from apex_mm.portfolio.analytics_run import load_snapshot

        snapshots["holdings"] = {"id": snapshot_id, "sha256": load_snapshot(db, snapshot_id)["sha256"]}
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "recommend.json"
    registry.start_run(db, "signals.recommend", saved, snapshots, [output], run_id)
    try:
        bars_store, master, holdings, base = _inputs(db, saved)
        result = recommend(db, as_of, config, bars_store, master, holdings, base,
                           proof["run_id"], pinned=True)
        digest = hashlib.sha256(canonical(result).encode()).hexdigest()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        (output.parent / "recommend.txt").write_text(render_text(result), encoding="utf-8")
        registry.finish_run(db, run_id, {"output_sha256": digest,
                                         "candidates": len(result["candidates"]),
                                         "validation": proof["status"]})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "artifact": registry.portable(db, output), "result": result}


@registry.reproducer("signals.recommend")
def _reproduce_recommend(db: Path, run: dict) -> dict:
    saved, snaps = run["config"], run["snapshots"]
    current = insider_store.content_hash(db)
    if current != snaps["insider_store"]["sha256"]:
        raise ValueError(f"insider_store snapshot changed since run: saved "
                         f"{snaps['insider_store']['sha256']}, current {current}")
    bars = registry.resolve(db, snaps["bars"]["path"])
    if CSVBarStore(bars).content_hash() != snaps["bars"]["sha256"]:
        raise ValueError("bars snapshot changed since run")
    for name in ("securities", "shares"):
        if name in snaps:
            path = registry.resolve(db, snaps[name]["path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != snaps[name]["sha256"]:
                raise ValueError(f"snapshot integrity failure: {name}")
    if "holdings" in snaps:
        from apex_mm.portfolio.analytics_run import load_snapshot

        if load_snapshot(db, snaps["holdings"]["id"])["sha256"] != snaps["holdings"]["sha256"]:
            raise ValueError("holdings snapshot changed since run")
    bars_store, master, holdings, base = _inputs(db, {**saved, "bars": str(bars)})
    result = recommend(db, date.fromisoformat(saved["as_of"]), saved["config"], bars_store,
                       master, holdings, base, saved["evidence_run"], pinned=True)
    if hashlib.sha256(canonical(result).encode()).hexdigest() != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced recommendations differ from the saved run")
    return {"metrics": run["metrics"]}
