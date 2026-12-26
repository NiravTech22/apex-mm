"""Registered runs on recorded books: verification, calibration, replay and comparison.

Windows are split in time. Strategy parameters are chosen on the training windows, frozen
in the registry with a hash, and only then is the test period replayed. A second look at
an overlapping test period is recorded and marked contaminated.
"""

import hashlib
import json
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from apex_mm.analytics.evidence import brier, mean_interval
from apex_mm.config import settings
from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.market import tape
from apex_mm.market.calibrate import (
    FILL_MODELS,
    calibrate,
    fill_probability,
    split_windows,
)
from apex_mm.market.store import files
from apex_mm.market.strategies import GRIDS, Probe, Quoter
from apex_mm.simulator.replay import QUEUES, ReplayConfig, replay

VENUE = "kraken"
ASSUMPTIONS = [
    "Our orders have no market impact in replay; real orders change the queue and other traders.",
    "Orders join the back of the displayed queue after the configured latency.",
    "Hidden orders are invisible, so real queues can be longer than shown.",
    "Inventory may go short; a retail spot account would need to hold the coins first.",
    "Each window starts flat and is liquidated at its end with taker fees.",
]
EVALUATIONS = """
CREATE TABLE IF NOT EXISTS replay_evaluations (
 frozen_sha256 TEXT NOT NULL, data_sha256 TEXT NOT NULL, pair TEXT NOT NULL,
 synthetic INTEGER NOT NULL, first_ns INTEGER NOT NULL, last_ns INTEGER NOT NULL,
 tune_run TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def source(root: Path, pair: str, start: str, end: str) -> tuple[dict, dict]:
    paths = files(root, VENUE, pair, start, end)
    if not paths:
        raise ValueError(f"no {pair} recording under {Path(root).as_posix()} from {start} to {end}; "
                         "run `apex-mm market record` first")
    names = [p.relative_to(root).as_posix() for p in paths]
    return ({"root": Path(root).as_posix(), "pair": pair, "files": names},
            {"recording": {"sha256": tape.file_hash(paths)}})


def _map(function, jobs: list, workers: int) -> list:
    """Independent windows in parallel, results in order; one worker stays in this process."""
    if workers <= 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs))


def _paths(src: dict, expected: str | None = None) -> list[Path]:
    paths = [Path(src["root"]) / name for name in src["files"]]
    missing = [p.as_posix() for p in paths if not p.exists()]
    if missing:
        raise ValueError(f"recorded files are missing (raw data is never committed): {missing[:3]}")
    if expected and tape.file_hash(paths) != expected:
        raise ValueError("recorded market data changed since the run")
    return paths


def _windows(paths, seconds):
    meta, columns, notes = tape.load(paths)
    _, windows = tape.walk(meta, columns, notes, seconds)
    return meta, windows


def _recorded(db: Path, kind: str, config: dict, snapshots: dict, compute) -> dict:
    db, run_id = Path(db), uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "result.json"
    registry.start_run(db, kind, config, snapshots, [output], run_id)
    try:
        result = compute()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        registry.finish_run(db, run_id, {"output_sha256": sha(result)})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "artifact": output.as_posix(), **result}


def load_result(db: Path, run_id: str, kind: str) -> tuple[dict, dict]:
    run = registry.load_run(db, run_id)
    if run["kind"] != kind or run["status"] != "complete":
        raise ValueError(f"{run_id} is not a complete {kind} run")
    path = registry.resolve(db, run["artifacts"][0])
    return run, json.loads(path.read_text(encoding="utf-8"))


# --- verification and calibration --------------------------------------------------------

def run_verify(db: Path, root: Path, pair: str, start: str, end: str) -> dict:
    src, snapshots = source(root, pair, start, end)
    return _recorded(db, "market.verify", {"source": src}, snapshots,
                     lambda: tape.verify(_paths(src)))


def _calibration(config: dict, expected=None) -> dict:
    meta, windows = _windows(_paths(config["source"], expected), config["window_seconds"])
    train, test = split_windows(windows, config["train_share"])
    result = calibrate(meta, train, test)
    result["windows"] = {"train": len(train), "test": len(test),
                         "first_ns": windows[0].start_ns, "last_ns": windows[-1].end_ns}
    result["fill_model"] = _fill_model(result, train, test, config["workers"])
    return result


def run_calibrate(db: Path, root: Path, pair: str, start: str, end: str,
                  window_seconds: float = 300, train_share: float = 0.6, workers: int = 6) -> dict:
    src, snapshots = source(root, pair, start, end)
    config = {"source": src, "window_seconds": window_seconds, "train_share": train_share,
              "workers": workers}
    return _recorded(db, "market.calibrate", config, snapshots, lambda: _calibration(config))


PROBE_HOLD = 30.0


def _probe_job(job):
    window, distances, tick = job
    out = {}
    for queue in QUEUES:
        strategies = {str(d): Probe(d, PROBE_HOLD, tick) for d in distances}
        result = replay(window, strategies, ReplayConfig(queue=queue, maker_bps=0, taker_bps=0,
                                                         max_units=1000, size=1))
        out[queue] = [(o["distance"], o["seconds"], o["filled"])
                      for r in result.values() for o in r["orders"]
                      if o["filled"] or o["seconds"] >= PROBE_HOLD - 1]
    return out


def _fill_model(fit: dict, train, test, workers: int) -> dict:
    """Which fill forecast scores best on training probes, and its calibration afterwards.

    Probes trade one quantity unit, so they measure queue position, not order size.
    """
    curve, volatility = fit["intensity"], fit["volatility_per_sqrt_second"]["train"]
    distances = sorted({round(x / curve["k"]) for x in (0.0, 0.5, 1, 2, 3)})
    parts = _map(_probe_job, [(w, distances, 1) for w in [*train, *test]], workers)

    def score(own, queue, model):
        rows = [r for p in own for r in p[queue]]
        return brier([fill_probability(model, curve, volatility, d, PROBE_HOLD)
                      for d, _, _ in rows], [r[2] for r in rows]) if rows else None

    tried = {m: s["brier"] for m in FILL_MODELS
             if (s := score(parts[:len(train)], "conservative", m))}
    chosen = min(tried, key=tried.get) if tried else FILL_MODELS[0]
    return {"chosen": chosen, "train_brier": tried,
            **{q: s for q in QUEUES if (s := score(parts[len(train):], q, chosen))}}


# --- replay ------------------------------------------------------------------------------

def _replay_job(job):
    window, specs, k, configs = job
    out = []
    for config in configs:
        strategies = {label: Quoter(name, params, k, 1, config["maker_bps"])
                      for label, name, params in specs}
        result = replay(window, strategies, ReplayConfig(**config))
        for label, r in result.items():
            out.append({"label": label, "queue": config["queue"],
                        "latency_ms": config["latency_ms"], "window": window.index,
                        **{key: r[key] for key in ("pnl", "gross", "fees", "passive_fills",
                                                   "passive_qty", "taker_qty", "turnover",
                                                   "quotes", "rejects")}})
    return out


def _replay_all(windows, specs, k, configs, workers) -> list[dict]:
    parts = _map(_replay_job, [(w, specs, k, configs) for w in windows], workers)
    return [row for part in parts for row in part]


def _table(rows: list[dict], scale: float, seed: int) -> list[dict]:
    keys = sorted({(r["queue"], r["latency_ms"], r["label"]) for r in rows})
    table = []
    for queue, latency, label in keys:
        g = sorted((r for r in rows if (r["queue"], r["latency_ms"], r["label"])
                    == (queue, latency, label)), key=lambda r: r["window"])
        turnover = sum(r["turnover"] for r in g)
        net, gross = sum(r["pnl"] for r in g), sum(r["gross"] for r in g)
        interval = mean_interval([r["pnl"] / scale for r in g], 3, seed=seed)
        table.append({
            "strategy": label, "queue": queue, "latency_ms": latency, "windows": len(g),
            "net": net / scale, "gross": gross / scale, "fees": (gross - net) / scale,
            "passive_fills": sum(r["passive_fills"] for r in g),
            "quotes": sum(r["quotes"] for r in g), "turnover": turnover / scale,
            "gross_bps_of_turnover": 1e4 * gross / turnover if turnover else None,
            "net_bps_of_turnover": 1e4 * net / turnover if turnover else None,
            "net_per_window": interval})
    return table


def _paired(rows, scale, reference, seed) -> list[dict]:
    values = {(r["queue"], r["latency_ms"], r["label"], r["window"]): r["pnl"] / scale
              for r in rows}
    out = []
    for queue, latency, label in sorted({k[:3] for k in values}):
        if label == reference or (queue, latency, reference) not in {k[:3] for k in values}:
            continue
        windows = sorted(k[3] for k in values if k[:3] == (queue, latency, label))
        diff = [values[queue, latency, label, w] - values[queue, latency, reference, w]
                for w in windows]
        out.append({"queue": queue, "latency_ms": latency, "left": label, "right": reference,
                    **mean_interval(diff, 3, seed=seed)})
    return out


def _tune(config: dict, expected=None) -> dict:
    meta, windows = _windows(_paths(config["source"], expected), config["window_seconds"])
    train, test = split_windows(windows, config["train_share"])
    specs = [(f"{name}#{i}", name, params) for name in config["strategies"]
             for i, params in enumerate(GRIDS[name])]
    base = {**config["replay"], "queue": "conservative"}
    rows = _replay_all(train, specs, config["k"], [base], config["workers"])
    scale = 10 ** (meta["price_decimals"] + meta["qty_decimals"])
    table = {r["strategy"]: r for r in _table(rows, scale, 0)}
    chosen = {}
    for name in config["strategies"]:
        labels = [(table[label]["net"], -i, params) for i, (label, n, params) in enumerate(specs)
                  if n == name]
        best = max(labels, key=lambda item: item[:2])
        chosen[name] = {"params": best[2], "train_net": best[0], "trials": len(labels)}
    return {"chosen": chosen, "trials": [table[label] for label, _, _ in specs],
            "synthetic": meta["synthetic"], "train_windows": len(train),
            "test_span_ns": [test[0].start_ns, test[-1].end_ns]}


def _compare(config: dict, expected=None) -> dict:
    meta, windows = _windows(_paths(config["source"], expected), config["window_seconds"])
    _, test = split_windows(windows, config["train_share"])
    specs = [(name, name, params) for name, params in config["frozen"].items()]
    configs = [{**config["replay"], "queue": queue, "latency_ms": latency}
               for queue in config["queues"] for latency in config["latencies_ms"]]
    rows = _replay_all(test, specs, config["k"], configs, config["workers"])
    scale = 10 ** (meta["price_decimals"] + meta["qty_decimals"])
    return {"synthetic": meta["synthetic"], "unit": "quote currency (USD)",
            "test_windows": len(test), "window_seconds": config["window_seconds"],
            "size": config["replay"]["size"] / 10 ** meta["qty_decimals"],
            "table": _table(rows, scale, 0),
            "paired": _paired(rows, scale, "skew", 0) if "skew" in config["frozen"] else [],
            "assumptions": ASSUMPTIONS}


def fee_rates(schedule: str) -> dict:
    entry = settings("costs")["schedules"][schedule]
    return {"maker_bps": float(entry["maker_bps"]), "taker_bps": float(entry["taker_bps"])}


def run_compare(db: Path, calibration_run: str, strategies: list[str], *,
                queues=QUEUES, latencies=(250.0,), schedule: str | None = None,
                size: int = 100_000, workers: int = 6) -> dict:
    """Tune on training windows, freeze, then replay the test windows once."""
    unknown = [s for s in strategies if s not in GRIDS]
    if unknown:
        raise ValueError(f"unknown strategies {unknown}; choose from {', '.join(GRIDS)}")
    db = Path(db)
    run, fit = load_result(db, calibration_run, "market.calibrate")
    schedule = schedule or settings("costs")["default_crypto_schedule"]
    data_sha = run["snapshots"]["recording"]["sha256"]
    base = {"source": run["config"]["source"], "window_seconds": run["config"]["window_seconds"],
            "train_share": run["config"]["train_share"], "k": fit["intensity"]["k"],
            "calibration_run": calibration_run, "schedule": schedule, "workers": workers,
            "replay": {**fee_rates(schedule), "size": size, "latency_ms": float(latencies[0])}}
    _paths(base["source"], data_sha)
    tuned = _recorded(db, "mm.tune", {**base, "strategies": strategies}, run["snapshots"],
                      lambda: _tune({**base, "strategies": strategies}))
    config = {**base, "frozen": {n: c["params"] for n, c in tuned["chosen"].items()},
              "tune_run": tuned["run_id"], "queues": list(queues),
              "latencies_ms": [float(x) for x in latencies]}
    frozen = sha({k: v for k, v in config.items() if k not in ("tune_run", "workers",
                                                               "calibration_run")})
    first, last = tuned["test_span_ns"]
    pair, synthetic = base["source"]["pair"], int(tuned["synthetic"])
    # Any earlier evaluation of an overlapping period counts, whatever was frozen then.
    with connect(db) as connection:
        connection.executescript(EVALUATIONS)
        earlier = connection.execute(
            "SELECT tune_run FROM replay_evaluations WHERE pair=? AND synthetic=? "
            "AND first_ns<? AND last_ns>?", (pair, synthetic, last, first)).fetchall()
        connection.execute("INSERT INTO replay_evaluations VALUES (?,?,?,?,?,?,?,?)",
                           (frozen, data_sha, pair, synthetic, first, last, tuned["run_id"],
                            datetime.now(UTC).isoformat()))
    config |= {"frozen_sha256": frozen, "earlier_looks": len(earlier)}
    result = _recorded(db, "mm.compare", config, run["snapshots"], lambda: _compare(config))
    return result | {"tune_run": tuned["run_id"], "frozen": config["frozen"],
                     "earlier_looks_at_test_data": len(earlier), "contaminated": bool(earlier)}


def run_replay(db: Path, calibration_run: str, strategy: str, queue: str, latency_ms: float,
               schedule: str | None = None, params: dict | None = None, size: int = 100_000,
               workers: int = 6) -> dict:
    """Replay one strategy with given or default parameters over the TRAINING windows only."""
    if strategy not in GRIDS or queue not in QUEUES:
        raise ValueError(f"strategy must be one of {list(GRIDS)} and queue one of {QUEUES}")
    db = Path(db)
    run, fit = load_result(db, calibration_run, "market.calibrate")
    schedule = schedule or settings("costs")["default_crypto_schedule"]
    config = {"source": run["config"]["source"], "window_seconds": run["config"]["window_seconds"],
              "train_share": run["config"]["train_share"], "k": fit["intensity"]["k"],
              "strategy": strategy, "params": params or GRIDS[strategy][0], "schedule": schedule,
              "replay": {**fee_rates(schedule), "size": size, "queue": queue,
                         "latency_ms": latency_ms},
              "calibration_run": calibration_run, "workers": workers}
    expected = run["snapshots"]["recording"]["sha256"]
    return _recorded(db, "mm.replay", config, run["snapshots"],
                     lambda: _single(config, expected))


def _single(config: dict, expected=None) -> dict:
    meta, windows = _windows(_paths(config["source"], expected), config["window_seconds"])
    train, _ = split_windows(windows, config["train_share"])
    rows = _replay_all(train, [(config["strategy"], config["strategy"], config["params"])],
                       config["k"], [config["replay"]], config["workers"])
    scale = 10 ** (meta["price_decimals"] + meta["qty_decimals"])
    return {"synthetic": meta["synthetic"], "table": _table(rows, scale, 0),
            "note": "training windows only; use `mm compare` for the held-out period",
            "assumptions": ASSUMPTIONS}


COMPUTE = {"market.verify": lambda c, h: tape.verify(_paths(c["source"], h)),
           "market.calibrate": _calibration, "mm.tune": _tune, "mm.compare": _compare,
           "mm.replay": _single}


def _reproduce(db: Path, run: dict) -> dict:
    result = COMPUTE[run["kind"]](run["config"], run["snapshots"]["recording"]["sha256"])
    # Float sums can differ in the last digit across libraries, never across runs on one host.
    if sha(json.loads(json.dumps(result))) != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced result differs from the saved run")
    return {"metrics": run["metrics"]}


for _kind in COMPUTE:
    registry.REPRODUCERS[_kind] = _reproduce

