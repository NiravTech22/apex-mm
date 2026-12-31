"""Registry-recorded portfolio analytics: `portfolio risk|optimize|backtest`, with reproducers.

Inputs are a holdings snapshot (a `holdings_snapshots` row, from CSV import or
the read-only SnapTrade pull), the daily-bar cache (content-hashed), and the
securities CSV (copied into the snapshot store). Reproduction recomputes the
output and fails loudly if any input changed. Research output only: weights
are illustrative allocations, never orders or position sizes.
"""

import hashlib
import json
import uuid
from datetime import date
from pathlib import Path

import numpy as np

from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.data.reference import SecurityMaster
from apex_mm.portfolio import optimize as opt
from apex_mm.portfolio.returns import (
    base_returns,
    benchmark_returns,
    calendar,
    complete_rows,
    positions,
)
from apex_mm.portfolio.risk import (
    TRADING_DAYS,
    concentration,
    correlation_clusters,
    covariance,
    drawdowns,
    risk_contributions,
    var_cvar_from_sample,
    var_cvar_monte_carlo,
    var_cvar_normal,
)
from apex_mm.portfolio.walkforward import walk_forward

DEFAULTS = {
    "base_currency": "CAD",
    "benchmark": "IJH",
    "benchmark_currency": "USD",
    "calendar": "IJH",
    "estimation_window": 252,
    "covariance": "ledoit_wolf",
    "ewma_lambda": 0.94,
    "min_coverage": 0.9,
    "suspect_move": 0.5,
    "var_confidence": [0.95, 0.99],
    "monte_carlo_draws": 100000,
    "seed": 7,
    "top_n": 5,
    "correlation_threshold": 0.5,
    "optimizer": {"max_weight": 0.25, "risk_aversion": 4.0, "cost_bps": 10.0,
                  "black_litterman": {"tau": 0.05, "delta": 2.5, "confidence": 0.5,
                                      "view_cap_annual": 0.08}},
    "walk_forward": {"window": 252, "rebalance_days": 21, "cost_bps": 10.0,
                     "history_days": 1260},
}
NOTICE = "Research output only, not investment advice. Weights are illustrative, not orders."


def merged(overrides: dict | None) -> dict:
    config = json.loads(json.dumps(DEFAULTS))
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return config


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def load_snapshot(db: Path, snapshot_id: str) -> dict:
    with connect(db) as connection:
        row = connection.execute("SELECT * FROM holdings_snapshots WHERE id=?",
                                 (snapshot_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown holdings snapshot {snapshot_id}")
    return {"id": row["id"], "as_of": row["as_of"], "base_currency": row["base_currency"],
            "holdings": json.loads(row["holdings"]),
            "sha256": hashlib.sha256(row["holdings"].encode()).hexdigest()}


# --- computations ------------------------------------------------------------------------

def _estimation(holdings, bars, config, as_of: date, window: int):
    base = config["base_currency"]
    held = positions(holdings, bars, as_of, base)
    names = [p["symbol"] for p in held]
    days = calendar(bars, config["calendar"], as_of, window)
    raw, data_report = base_returns(bars, {p["symbol"]: p["currency"] for p in held}, base,
                                    days, config["suspect_move"])
    clean, rows = complete_rows(raw, config["min_coverage"])
    weights = np.array([p["weight"] for p in held])
    return held, names, days, clean, weights, {"assets": data_report, **rows}


def risk(holdings, bars, master: SecurityMaster, config: dict, as_of: date) -> dict:
    held, names, days, clean, w, data = _estimation(holdings, bars, config, as_of,
                                                    config["estimation_window"])
    x = clean.to_numpy(float)
    cov, estimator = covariance(x, config["covariance"], config["ewma_lambda"])
    vol, rc = risk_contributions(w, cov)
    portfolio = x @ w
    bench = benchmark_returns(bars, config["benchmark"], config["base_currency"], days,
                              config["benchmark_currency"]).reindex(clean.index)
    paired = ~np.isnan(bench.to_numpy(float))
    b = bench.to_numpy(float)[paired]
    beta = float(np.cov(portfolio[paired], b, ddof=1)[0, 1] / np.var(b, ddof=1)) \
        if paired.sum() > 2 else None
    mean = x.mean(axis=0)
    var = {}
    for c in config["var_confidence"]:
        h = var_cvar_from_sample(portfolio, c)
        p = var_cvar_normal(float(mean @ w), vol, c)
        m = var_cvar_monte_carlo(mean, cov, w, c, config["monte_carlo_draws"], config["seed"])
        var[f"{c:.2f}"] = {k: {"var": v[0], "cvar": v[1]}
                           for k, v in (("historical", h), ("parametric", p), ("monte_carlo", m))}
    total = sum(p["value"] for p in held)
    sectors: dict[str, float] = {}
    for p in held:
        sector = master.sector(p["symbol"])
        sectors[sector] = sectors.get(sector, 0.0) + p["weight"]
    series, peak, trough = drawdowns(portfolio)
    root = np.sqrt(TRADING_DAYS)
    return {
        "notice": NOTICE, "as_of": as_of.isoformat(), "base_currency": config["base_currency"],
        "value": total, "positions": held,
        "estimation": {"window_days": config["estimation_window"], "first": days[1].isoformat(),
                       "last": days[-1].isoformat(), **estimator, **data},
        "volatility_daily": vol, "volatility_annual": vol * root,
        "beta": beta, "beta_benchmark": config["benchmark"],
        "var_cvar_one_day": var,
        "risk_contributions_annual": dict(zip(names, (rc * root).tolist())),
        "risk_contributions_sum_annual": float(rc.sum() * root),
        "concentration": concentration(dict(zip(names, w.tolist())), config["top_n"]),
        "sector_exposure": dict(sorted(sectors.items())),
        "correlation_clusters": correlation_clusters(cov, names, config["correlation_threshold"]),
        "drawdown": {"max": float(series[trough]), "peak": clean.index[peak].isoformat(),
                     "trough": clean.index[trough].isoformat(), "current": float(series[-1]),
                     "month_end_history": _month_end(clean.index, series)},
    }


def _month_end(index, series) -> dict:
    out = {}
    for day, value in zip(index, series):
        out[day.strftime("%Y-%m")] = float(value)  # last day of each month wins
    return out


def signal_gate(db: Path) -> dict:
    """Whether insider views may enter Black-Litterman: only on supported real holdout evidence."""
    from apex_mm.signals.backtest_run import latest_backtest

    latest = latest_backtest(db, real_only=True, holdout_only=True)
    if latest is None:
        return {"enabled": False, "run_id": None,
                "reason": "no completed real-data backtest with a holdout evaluation (M6 pending)"}
    primary = latest["result"]["primary"]
    if not primary["supports_signal"]:
        return {"enabled": False, "run_id": latest["run"]["id"],
                "reason": f"latest holdout does not support the signal: {primary['statement']}"}
    held = primary["holdout"]
    horizon = primary["definition"]["horizon"]
    return {"enabled": True, "run_id": latest["run"]["id"], "reason": primary["statement"],
            "view_annual": float(held["mean"]) * TRADING_DAYS / horizon}


def active_signal_tickers(db: Path, as_of: date) -> list[str]:
    from apex_mm.data import insider_store
    from apex_mm.signals.clusters import detect_clusters, parse_as_of
    from apex_mm.signals.pipeline import load_settings

    settings = load_settings(Path("configs/signals.yaml"))
    with insider_store.open_store(db) as connection:
        clusters = detect_clusters(connection, parse_as_of(as_of.isoformat()), settings)
    return sorted({(c["ticker"] or "").upper() for c in clusters})


def optimize(holdings, bars, master, config: dict, as_of: date, gate: dict,
             signal_tickers: list[str]) -> dict:
    held, names, _, clean, w, data = _estimation(holdings, bars, config, as_of,
                                                 config["estimation_window"])
    x = clean.to_numpy(float)
    cov, estimator = covariance(x, config["covariance"], config["ewma_lambda"])
    settings = config["optimizer"]
    cap = settings["max_weight"]
    annual = cov * TRADING_DAYS
    mu, shrink = opt.shrunk_means(x, cov)
    rp, capped = opt.risk_parity(cov, cap)
    candidates = {"minimum_variance": opt.minimum_variance(cov, cap), "risk_parity": rp,
                  "mean_variance": opt.mean_variance(mu * TRADING_DAYS, annual,
                                                     settings["risk_aversion"], cap)}
    bl = settings["black_litterman"]
    black_litterman = {"enabled": gate["enabled"], "reason": gate["reason"],
                       "evidence_run": gate["run_id"]}
    if gate["enabled"]:
        views = {names.index(t): gate["view_annual"] for t in signal_tickers if t in names}
        posterior, detail = opt.black_litterman_posterior(
            annual, w, views, bl["tau"], bl["delta"], bl["confidence"], bl["view_cap_annual"])
        candidates["black_litterman"] = opt.mean_variance(posterior, annual,
                                                          settings["risk_aversion"], cap)
        black_litterman.update(views={names[i]: q for i, q in detail["views"].items()},
                               posterior_annual=dict(zip(names, posterior.tolist())))
    total = sum(p["value"] for p in held)
    results = {}
    for name, target in candidates.items():
        vol, rc = risk_contributions(target, cov)
        results[name] = {"weights": dict(zip(names, target.tolist())),
                         "volatility_annual": vol * np.sqrt(TRADING_DAYS),
                         "risk_contributions_annual": dict(zip(names, (rc * np.sqrt(
                             TRADING_DAYS)).tolist())),
                         **opt.trade_summary(w, target, total, settings["cost_bps"])}
    results["risk_parity"]["caps_binding"] = capped
    vol, _ = risk_contributions(w, cov)
    return {"notice": NOTICE, "as_of": as_of.isoformat(), "base_currency": config["base_currency"],
            "value": total, "max_weight": cap,
            "current": {"weights": dict(zip(names, w.tolist())),
                        "volatility_annual": vol * np.sqrt(TRADING_DAYS)},
            "expected_returns": {"method": "Bayes-Stein (Jorion 1986)", "shrinkage": shrink,
                                 "annual": dict(zip(names, (mu * TRADING_DAYS).tolist()))},
            "estimation": {**estimator, **data}, "optimizers": results,
            "black_litterman": black_litterman}


def backtest(holdings, bars, master, config: dict, as_of: date) -> dict:
    settings = config["walk_forward"]
    held, names, days, _, _, data = _estimation(holdings, bars, config, as_of,
                                                settings["history_days"])
    raw, _ = base_returns(bars, {p["symbol"]: p["currency"] for p in held},
                          config["base_currency"], days, config["suspect_move"])
    bench = benchmark_returns(bars, config["benchmark"], config["base_currency"], days,
                              config["benchmark_currency"])
    o = config["optimizer"]
    cap = o["max_weight"]

    def mv(window):
        cov, _ = covariance(window, config["covariance"], config["ewma_lambda"])
        mu, _ = opt.shrunk_means(window, cov)
        return opt.mean_variance(mu * TRADING_DAYS, cov * TRADING_DAYS, o["risk_aversion"], cap)

    rules = {
        "minimum_variance": lambda r: opt.minimum_variance(
            covariance(r, config["covariance"], config["ewma_lambda"])[0], cap),
        "risk_parity": lambda r: opt.risk_parity(
            covariance(r, config["covariance"], config["ewma_lambda"])[0], cap)[0],
        "mean_variance": mv,
    }
    result = walk_forward(raw, bench, rules, settings["window"], settings["rebalance_days"],
                          settings["cost_bps"])
    return {"notice": NOTICE, "as_of": as_of.isoformat(), "assets": names,
            "note": "Holdings fixed at the snapshot's securities (selection uses today's "
                    "holdings, so the test is not free of hindsight in which assets are held).",
            "data": data, **result}


# --- runs --------------------------------------------------------------------------------

KINDS = ("portfolio.risk", "portfolio.optimize", "portfolio.backtest")


def _inputs(db: Path, run_config: dict):
    snapshot = load_snapshot(db, run_config["snapshot_id"])
    bars = CSVBarStore(Path(run_config["bars"]))
    master = SecurityMaster.from_csv(Path(run_config["securities_path"]))
    return snapshot, bars, master


def compute(db: Path, kind: str, run_config: dict) -> dict:
    snapshot, bars, master = _inputs(db, run_config)
    config = run_config["config"]
    as_of = date.fromisoformat(run_config["as_of"])
    if kind == "portfolio.risk":
        return risk(snapshot["holdings"], bars, master, config, as_of)
    if kind == "portfolio.optimize":
        return optimize(snapshot["holdings"], bars, master, config, as_of,
                        run_config["signal_gate"], run_config["signal_tickers"])
    return backtest(snapshot["holdings"], bars, master, config, as_of)


def run_analysis(db: Path, kind: str, snapshot_id: str, overrides: dict, bars: Path,
                 securities: Path, as_of: str | None = None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown analysis {kind}")
    db = Path(db)
    snapshot = load_snapshot(db, snapshot_id)
    config = merged(overrides)
    config["base_currency"] = overrides.get("base_currency", snapshot["base_currency"])
    store = CSVBarStore(Path(bars))
    securities_snapshot = registry.snapshot(Path(securities), db.parent / "snapshots", db)
    run_config = {"snapshot_id": snapshot_id, "as_of": as_of or snapshot["as_of"],
                  "config": config, "bars": str(bars),
                  "securities_path": str(registry.resolve(db, securities_snapshot["path"]))}
    if kind == "portfolio.optimize":
        gate = signal_gate(db)
        run_config["signal_gate"] = gate
        run_config["signal_tickers"] = (active_signal_tickers(db, date.fromisoformat(
            run_config["as_of"])) if gate["enabled"] else [])
    snapshots = {"holdings": {"id": snapshot_id, "sha256": snapshot["sha256"]},
                 "bars": {"sha256": store.content_hash(), "path": registry.portable(db, bars)},
                 "securities": securities_snapshot}
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / f"{kind.split('.')[1]}.json"
    registry.start_run(db, kind, run_config, snapshots, [output], run_id)
    try:
        result = compute(db, kind, run_config)
        digest = hashlib.sha256(canonical(result).encode()).hexdigest()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        registry.finish_run(db, run_id, {"output_sha256": digest})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "kind": kind, "output_sha256": digest,
            "artifact": registry.portable(db, output), "result": result}


def _reproduce(db: Path, run: dict) -> dict:
    saved = run["snapshots"]
    snapshot = load_snapshot(db, saved["holdings"]["id"])
    if snapshot["sha256"] != saved["holdings"]["sha256"]:
        raise ValueError("holdings snapshot changed since run")
    bars = registry.resolve(db, saved["bars"]["path"])
    current = CSVBarStore(bars).content_hash()
    if current != saved["bars"]["sha256"]:
        raise ValueError(f"bars snapshot changed since run: saved {saved['bars']['sha256']}, "
                         f"current {current}")
    securities = registry.resolve(db, saved["securities"]["path"])
    if hashlib.sha256(securities.read_bytes()).hexdigest() != saved["securities"]["sha256"]:
        raise ValueError("snapshot integrity failure: securities")
    run_config = {**run["config"], "bars": str(bars), "securities_path": str(securities)}
    result = compute(db, run["kind"], run_config)
    if hashlib.sha256(canonical(result).encode()).hexdigest() != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced portfolio analysis differs from the saved run")
    return {"metrics": run["metrics"]}


for _kind in KINDS:
    registry.reproducer(_kind)(_reproduce)
