"""Walk-forward evaluation of a daily signal, with a frozen, single-use holdout.

The tested portfolio holds a broad-market ETF and moves at most `max_weight` of its value
into each signalled stock for `horizon_days`, then back. Its return minus the ETF's return
is therefore the signal's contribution, including the cost of both legs of every switch.
Decisions use one day's close; trades happen at the next open.

Selection never sees the holdout. Each walk-forward step fits the drift of every candidate on
the past, chooses the candidate with the best net excess return on the following
validation block, and tests it on the block after that. Every trade must be closed before
its block ends, so no label crosses into later data. The same rule applied to all
pre-holdout data gives the frozen configuration, which is written to the registry with its
hash before any holdout price is used.
"""

import hashlib
import itertools
import json
import math
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from apex_mm.analytics import evidence as stats
from apex_mm.config import settings
from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision.costs import CostModel, cost_model, total
from apex_mm.decision.drift import fit_tau
from apex_mm.decision.signals import GRIDS, SIGNALS, Panel, check_causal

SELECT, HOLDOUT = "portfolio.signal_select", "portfolio.signal_backtest"
LOOKS = """
CREATE TABLE IF NOT EXISTS portfolio_holdouts (
 signal TEXT NOT NULL, synthetic INTEGER NOT NULL, world_sha256 TEXT NOT NULL,
 first_day TEXT NOT NULL, last_day TEXT NOT NULL, frozen_sha256 TEXT NOT NULL,
 run_id TEXT NOT NULL, created_at TEXT NOT NULL
);
"""
LIMITATIONS = [
    ("Survivorship: results are only as complete as the price files. If delisted companies are "
    "missing, returns are overstated, momentum most of all."),
    ("A position whose prices stop is closed at the last price minus the configured delisting "
    "loss (an assumption)."),
    "Daily bars contain no quotes, so the half-spread is an assumption, not a measurement.",
    "Orders are assumed too small to move prices.",
]


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


# --- inputs ------------------------------------------------------------------------------

def preflight(db: Path, signal: str, source: dict) -> list[str]:
    """Name every missing real input at once."""
    from apex_mm.data import insider_store

    problems, bars = [], Path(source["bars"])
    if not (bars / f"{source['benchmark'].upper()}.csv").exists():
        problems.append(f"no daily bars for the benchmark {source['benchmark']} in "
                        f"{bars.as_posix()} (`apex-mm prices fetch` needs APCA_API_KEY_ID and "
                        "APCA_API_SECRET_KEY, or import CSV files)")
    if signal == "insider-cluster" and (
            not Path(db).exists() or not insider_store.counts(db).get("filings")):
        problems.append(f"no Form 4 filings in {Path(db).as_posix()} "
                        "(`apex-mm ingest edgar` needs APEX_SEC_USER_AGENT)")
    return problems


def inputs(db: Path, signal: str, source: dict) -> tuple[Panel, dict]:
    """Panel and content hashes for a synthetic world or the real stores."""
    if source["kind"] == "synthetic":
        if source.get("generator") == "momentum":
            bars, benchmark, events = momentum_world(**source["world"]), "SYNBENCH", []
        else:
            from apex_mm.signals.backtest_run import synthetic_inputs

            events, bars, benchmark, *_ = synthetic_inputs(source["world"])
        symbols = sorted(bars.frames)
        return Panel.build(bars, symbols, benchmark, events), {
            "world": {"sha256": sha([source.get("generator"), source["world"]])}}
    problems = preflight(db, signal, source)
    if problems:
        raise ValueError("real-data backtest is pending: " + "; ".join(problems))
    store = CSVBarStore(Path(source["bars"]))
    snapshots = {"bars": {"sha256": store.content_hash()}}
    events = []
    if signal == "insider-cluster":
        from apex_mm.data import insider_store
        from apex_mm.signals.clusters import parse_as_of
        from apex_mm.signals.events import events_from_store
        from apex_mm.signals.pipeline import load_settings

        start = datetime.fromisoformat(source["start"]).replace(tzinfo=UTC)
        with insider_store.open_store(db) as connection:
            events = events_from_store(connection, load_settings(Path(source["signals_config"])),
                                       start, parse_as_of(source["end"]))
        snapshots["insider_store"] = {"sha256": insider_store.content_hash(db)}
    return Panel.build(store, store.symbols(), source["benchmark"], events), snapshots


def synthetic_source(signal: str, seed: int, effect: bool) -> dict:
    """SYNTHETIC world for engine checks, with or without a planted effect."""
    if signal == "momentum-12-1":
        return {"kind": "synthetic", "generator": "momentum",
                "world": {"seed": seed, "drift_sd": 0.8 if effect else 0.0}}
    return {"kind": "synthetic", "world": {"seed": seed, "effect": 0.12 if effect else 0.0}}


def momentum_world(seed: int, tickers: int = 120, days: int = 2520, drift_sd: float = 0.0,
                   regime_days: int = 504, sigma: float = 0.02):
    """SYNTHETIC prices whose drifts persist for `regime_days`; drift_sd=0 has no momentum."""
    from apex_mm.signals.synthetic_world import BENCHMARK, FrameBars, _frame, _weekdays

    rng = np.random.default_rng(seed)
    calendar = _weekdays(date(2012, 1, 2), days)
    market = rng.normal(-0.01**2 / 2, 0.01, days - 1)
    regimes = rng.normal(0, drift_sd / 252, (tickers, days // regime_days + 1)) if drift_sd \
        else np.zeros((tickers, days // regime_days + 1))
    drift = regimes[:, np.arange(days - 1) // regime_days]
    steps = market + drift + rng.normal(-sigma**2 / 2, sigma, (tickers, days - 1))
    frames = {BENCHMARK: _frame(BENCHMARK, calendar, np.append(0, np.cumsum(market)), 100, 1e7)}
    for j in range(tickers):
        name = f"SYN{j:03d}"
        frames[name] = _frame(name, calendar, np.append(0, np.cumsum(steps[j])), 50, 1e6)
    return FrameBars(frames)


# --- simulation --------------------------------------------------------------------------

class Costs:
    """Cost fraction of each trade, including the half-spread because fills are at the open."""

    def __init__(self, config: dict, multiplier: float):
        self.stock: CostModel = cost_model(config["schedule"], config["slippage"], multiplier)
        self.fund: CostModel = cost_model(config["benchmark_schedule"], "liquid", multiplier)
        self.stock_half = config["half_spread_bps"] * multiplier
        self.fund_half = config["benchmark_half_spread_bps"] * multiplier
        self.notional = float(config["trade_notional"])

    def rate(self, side: str, price: float) -> float:
        """The stock leg plus the opposite ETF leg, as a fraction of the traded value."""
        own = total(self.stock.order(side, price, self.notional / price)) + self.stock_half
        other = total(self.fund.order("sell" if side == "buy" else "buy", 100.0,
                                      self.notional / 100.0)) + self.fund_half
        return (own + other) / 1e4


def simulate(panel: Panel, scores: np.ndarray, start: int, end: int, config: dict,
             multiplier: float = 1.0, delay: int = 0, jump_rate: float = 0.0,
             jump: float = 0.0, seed: int = 0) -> dict:
    """Trade score rows [start, end) with every position closed by the open of day end-1."""
    hold, slots = int(config["horizon_days"]), int(config["slots"])
    costs = Costs(config, multiplier)
    rng = np.random.default_rng(seed)
    opens, bench = panel.adj_open, panel.bench_open
    last_signal = end - 2 - hold - delay
    value, etf = 1.0, 1.0  # etf: value held in the fund
    held: dict[int, list] = {}  # symbol -> [value, last price, exit day]
    portfolio, benchmark, weights = [], [], []
    traded = paid = 0.0
    trades = 0
    for day in range(start + 1, end):
        # Mark at this open: the fund and each stock earn their open-to-open return.
        growth = bench[day] / bench[day - 1]
        etf *= growth
        for j, position in list(held.items()):
            price = opens[day, j]
            if math.isfinite(price):
                position[0] *= price / position[1]
                position[1] = price
            elif not np.isfinite(opens[day:, j]).any():  # prices never resume
                etf += position[0] * (1 - config["delisting_loss"])
                del held[j]
                continue
            if jump_rate and rng.random() < jump_rate:
                position[0] *= 1 + jump
        # Trades at this open, from the decision after an earlier close.
        row = day - 1 - delay
        active = (np.flatnonzero(np.isfinite(scores[row]))
                  if start <= row <= last_signal else np.array([], int))
        for j in active:
            if j in held:
                held[j][2] = day + hold  # signalled again: keep it instead of trading twice
        for j, position in list(held.items()):
            if day >= position[2] and math.isfinite(opens[day, j]):
                fee = position[0] * costs.rate("sell", panel.raw_open[day, j])
                etf += position[0] - fee
                traded, paid = traded + position[0], paid + fee
                del held[j]
        value = etf + sum(p[0] for p in held.values())
        ranked = sorted((j for j in active if j not in held and math.isfinite(opens[day, j])),
                        key=lambda j: (-scores[row, j], j))
        for j in ranked[:max(0, slots - len(held))]:
            amount = min(config["max_weight"] * value, etf)
            fee = amount * costs.rate("buy", panel.raw_open[day, j])
            etf -= amount
            held[j] = [amount - fee, opens[day, j], day + hold]
            traded, paid, trades = traded + amount, paid + fee, trades + 1
        new = etf + sum(p[0] for p in held.values())
        portfolio.append(new)
        benchmark.append(growth)
        weights.append(1 - etf / new)
    returns = np.diff(np.concatenate([[1.0], portfolio])) / np.concatenate([[1.0], portfolio[:-1]])
    return {"returns": returns, "benchmark": np.array(benchmark) - 1,
            "excess": returns - (np.array(benchmark) - 1), "trades": trades,
            "turnover_per_year": traded / max(1, len(portfolio)) * 252,
            "costs_paid": paid, "exposure": float(np.mean(weights)) if weights else 0.0}


def labels(panel: Panel, scores: np.ndarray, start: int, end: int, hold: int) -> list[tuple]:
    """(month, gross stock/benchmark ratio) from the next open to the open `hold` days later."""
    out = []
    for row, j in zip(*np.nonzero(np.isfinite(scores[start:max(start, end - hold - 1)])),
                      strict=True):
        a, b = start + row + 1, start + row + 1 + hold
        ratio = (panel.adj_open[b, j] / panel.adj_open[a, j]
                 / (panel.bench_open[b] / panel.bench_open[a]))
        if math.isfinite(ratio):
            out.append((panel.calendar[start + row].strftime("%Y-%m"), float(ratio)))
    return out


def drift(rows: list[tuple]) -> dict | None:
    """Gross excess drift of the expected price over the horizon; months are clusters."""
    if len({m for m, _ in rows}) < 3:
        return None
    x = np.array([r for _, r in rows])
    names = sorted({m for m, _ in rows})
    sums = np.array([sum(r - x.mean() for m, r in rows if m == name) for name in names])
    clustered = math.sqrt(len(names) / (len(names) - 1) * float(sums @ sums)) / len(x)
    se = max(clustered, float(x.std(ddof=1)) / math.sqrt(len(x)))
    return {"mu_hat": math.log(x.mean()), "se": se / x.mean(), "n": len(x)}


def summarize(run: dict, config: dict, seed: int = 0, draws: int = 4000) -> dict:
    block = config["horizon_days"]
    x, r = run["excess"], run["returns"]
    interval = stats.mean_interval(x, block, draws, seed)
    ratio = stats.sharpe_statistics(x, block=block, draws=draws // 2, seed=seed)
    return {
        "days": len(x), "trades": run["trades"], "exposure": run["exposure"],
        "turnover_per_year": run["turnover_per_year"], "costs_paid": run["costs_paid"],
        "net_return_per_year": float(np.mean(r) * 252),
        "volatility": float(np.std(r, ddof=1) * math.sqrt(252)),
        "max_drawdown": stats.max_drawdown(r),
        "benchmark": {"return_per_year": float(np.mean(run["benchmark"]) * 252),
                      "volatility": float(np.std(run["benchmark"], ddof=1) * math.sqrt(252)),
                      "max_drawdown": stats.max_drawdown(run["benchmark"])},
        "cash_return_per_year": 0.0,
        "excess_per_year": {"mean": interval["mean"] * 252, "lo": interval["lo"] * 252,
                            "hi": interval["hi"] * 252,
                            "newey_west_se": stats.newey_west_se(x, block) * 252},
        "excess_sharpe": ratio}


# --- selection (never touches the holdout) -----------------------------------------------

def _split(panel: Panel, config: dict) -> int:
    """First row whose decision belongs to the holdout."""
    first = date.fromisoformat(str(config["holdout_start"]))
    row = next((i for i, d in enumerate(panel.calendar) if d >= first), None)
    if row is None or row < 3 * 252 or len(panel.calendar) - row < 126:
        raise ValueError("need three years of data before the holdout and six months in it")
    return row


def choose(tables: dict, train_end: int, valid_end: int) -> int:
    """Best validation excess among candidates with positive fitted drift, else among all."""
    fitted = [i for i, t in tables.items() if (t["drift"](0, train_end) or {}).get("mu_hat", -1) > 0]
    return max(fitted or list(tables),
               key=lambda i: (tables[i]["excess"](train_end, valid_end), -i))


def select(signal: str, panel: Panel, config: dict) -> dict:
    split = _split(panel, config)
    past = panel.cut(split - 1)
    function, grid = SIGNALS[signal], GRIDS[signal]
    hold = int(config["horizon_days"])
    all_scores = [function(past, p) for p in grid]
    checked = [check_causal(function, past, p, s) for p, s in zip(grid, all_scores, strict=True)]

    def table(scores):
        return {"drift": lambda a, b: drift(labels(past, scores, a, b, hold)),
                "excess": lambda a, b: float(np.mean(simulate(past, scores, a, b, config)["excess"]))}

    tables = {i: table(s) for i, s in enumerate(all_scores)}
    blocks = np.linspace(0, split, int(config["blocks"]) + 1).astype(int)
    steps, tested = [], []
    for train_end, valid_end, test_end in zip(blocks[1:], blocks[2:], blocks[3:], strict=False):
        best = choose(tables, train_end, valid_end)
        run = simulate(past, all_scores[best], valid_end, test_end, config)
        tested.append(run["excess"])
        steps.append({"test_from": past.calendar[valid_end].isoformat(),
                      "test_to": past.calendar[test_end - 1].isoformat(), "chosen": grid[best],
                      "trades": run["trades"],
                      "excess_per_year": float(np.mean(run["excess"]) * 252)})
    frozen = choose(tables, blocks[-2], split)
    trials = []
    for i, scores in enumerate(all_scores):
        run = simulate(past, scores, 0, split, config)
        trials.append({"params": grid[i], **summarize(run, config, draws=500)})
    estimates = [e for a, b in itertools.pairwise(blocks)
                 if (e := tables[frozen]["drift"](a, b))]
    tau = fit_tau([e["mu_hat"] for e in estimates], [e["se"] for e in estimates]) \
        if len(estimates) >= 2 else 0.0
    joined = np.concatenate(tested)
    return {"signal": signal, "frozen": grid[frozen], "tau": tau, "steps": steps,
            "walk_forward": {"excess_per_year": {
                k: v * 252 if k != "n" else v
                for k, v in stats.mean_interval(joined, hold).items()}},
            "trials": trials, "causality_rows_checked": sum(checked),
            "drift_before_holdout": drift(labels(past, all_scores[frozen], 0, split, hold)),
            "trial_sharpes_daily": [t["excess_sharpe"]["sharpe"] / math.sqrt(252) for t in trials]}


# --- holdout -----------------------------------------------------------------------------

def holdout(signal: str, panel: Panel, config: dict, chosen: dict, trial_sharpes: list) -> dict:
    split, end = _split(panel, config), len(panel.calendar)
    hold = int(config["horizon_days"])
    function = SIGNALS[signal]
    scores = function(panel, chosen["frozen"])
    check_causal(function, panel, chosen["frozen"], scores)
    runs = {name: simulate(panel, scores, split, end, config, multiplier)
            for name, multiplier in (("base_costs", 1.0), ("doubled_costs", 2.0),
                                     ("zero_costs", 0.0))}
    out = {name: summarize(run, config) for name, run in runs.items()}
    measured = drift(labels(panel, scores, split, end, hold))
    decisive = out["doubled_costs"]
    sharpe = decisive["excess_sharpe"]
    daily = sharpe["sharpe"] / math.sqrt(252)
    lower = decisive["excess_per_year"]["lo"]
    enough = decisive["trades"] >= config["min_holdout_trades"] and measured is not None
    needed = stats.minimum_track_record(daily, sharpe["skew"], sharpe["kurtosis"])
    return {
        "signal": signal, "frozen": chosen["frozen"], "results": out,
        "drift": {**(measured or {"mu_hat": 0.0, "se": 1.0, "n": 0}), "tau": chosen["tau"]},
        "trials": len(trial_sharpes),
        "deflated_sharpe": stats.deflated_sharpe(daily, sharpe["n"], sharpe["skew"],
                                                 sharpe["kurtosis"], trial_sharpes),
        "minimum_track_record_days": needed if math.isfinite(needed) else None,
        "days": decisive["days"],
        "passes": bool(enough and lower > 0),
        "rule": "validated only if the 95% block-bootstrap interval of the mean net excess return "
                f"with doubled costs is above zero, with {config['min_holdout_trades']}+ trades",
        "stress": stress(panel, scores, split, end, config, runs["base_costs"]),
        "limitations": LIMITATIONS}


def stress(panel, scores, start, end, config, base_run) -> dict:
    """Descriptive only: nothing here can turn a failed signal into a passed one."""
    wide = {**config, "half_spread_bps": 3 * config["half_spread_bps"],
            "benchmark_half_spread_bps": 3 * config["benchmark_half_spread_bps"]}
    cases = {"base": simulate(panel, scores, start, end, config),
             "triple_spread": simulate(panel, scores, start, end, wide),
             "doubled_costs": simulate(panel, scores, start, end, config, 2.0),
             "one_day_late": simulate(panel, scores, start, end, config, delay=1),
             "three_days_late": simulate(panel, scores, start, end, config, delay=3),
             "jumps": simulate(panel, scores, start, end, config, jump_rate=1 / 252, jump=-0.2)}
    out = {name: {"excess_per_year": float(np.mean(run["excess"]) * 252),
                  "max_drawdown": stats.max_drawdown(run["returns"])} for name, run in cases.items()}
    # One-year paths by stationary block bootstrap of the realized net daily returns.
    returns = base_run["returns"]
    draw = stats.bootstrap_indices(len(returns), config["horizon_days"], 4000,
                                   np.random.default_rng(1))
    if draw.shape[1] >= 252:
        paths = np.cumprod(1 + returns[draw[:, :252]], axis=1)
        peak = np.maximum.accumulate(np.concatenate([np.ones((len(paths), 1)), paths], axis=1), axis=1)
        fall = (1 - paths / peak[:, 1:]).max(axis=1)
        out["bootstrap_one_year"] = {
            "return_quantiles": dict(zip(("p05", "p50", "p95"),
                                         (np.quantile(paths[:, -1], (.05, .5, .95)) - 1).tolist(),
                                         strict=True)),
            "drawdown_p95": float(np.quantile(fall, .95)),
            "p_drawdown_15pct": float((fall >= 0.15).mean())}
    return out


# --- registry ----------------------------------------------------------------------------

def load_config(path: Path | None = None) -> dict:
    """The `backtest` section plus the decision's own horizon and cost schedule."""
    import yaml

    decision = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path
                else settings("decision"))
    config = dict(decision["backtest"])
    config.update(horizon_days=int(decision["horizon_days"]), schedule=decision["schedule"],
                  slippage=decision["slippage"])
    config["max_weight"] = float(decision["sizing"]["max_position"])
    config["holdout_start"] = str(config["holdout_start"])
    if config["slots"] * config["max_weight"] > 1 + 1e-9:
        raise ValueError("slots times the position limit exceeds the account: no leverage")
    return config


def _record(db, kind, config, snapshots, compute, metrics_of) -> dict:
    run_id = uuid.uuid4().hex
    output = Path(db).parent / "runs" / run_id / "result.json"
    registry.start_run(db, kind, config, snapshots, [output], run_id)
    try:
        result = json.loads(json.dumps(compute()))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        registry.finish_run(db, run_id, {"output_sha256": sha(result), **metrics_of(result)})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, **result}


def _comparable(snapshots: dict, source: dict) -> str:
    """Synthetic worlds are separate universes; all real data is one universe."""
    return snapshots["world"]["sha256"] if source["kind"] == "synthetic" else "real"


def _past_trials(db: Path, signal: str, universe: str) -> list[float]:
    """Daily Sharpe of every configuration tried before on this universe, all signals."""
    with connect(db) as connection:
        rows = connection.execute("SELECT metrics FROM runs WHERE kind=? AND status='complete'",
                                  (SELECT,)).fetchall()
    out = {}
    for (text,) in rows:
        m = json.loads(text)
        if m["universe"] == universe:
            out |= {(m["signal"], m["config_sha256"], i): s
                    for i, s in enumerate(m["trial_sharpes_daily"])}
    return list(out.values())


def run_select(db: Path, signal: str, config: dict, source: dict) -> dict:
    db = Path(db)
    panel, snapshots = inputs(db, signal, source)
    synthetic, universe = source["kind"] == "synthetic", _comparable(snapshots, source)
    return _record(
        db, SELECT, {"signal": signal, "backtest": config, "source": source}, snapshots,
        lambda: {**select(signal, panel, config), "synthetic": synthetic},
        lambda r: {"signal": signal, "synthetic": synthetic, "frozen": r["frozen"],
                   "frozen_sha256": sha([signal, r["frozen"], r["tau"], config]),
                   "config_sha256": sha(config), "universe": universe,
                   "trial_sharpes_daily": r["trial_sharpes_daily"], "holdout_evaluated": False})


def run_holdout(db: Path, select_run: str) -> dict:
    """Open the holdout for a frozen selection. A repeat is refused; a new variant is tainted."""
    db = Path(db)
    run = registry.load_run(db, select_run)
    if run["kind"] != SELECT or run["status"] != "complete":
        raise ValueError(f"{select_run} is not a complete {SELECT} run")
    signal, config = run["config"]["signal"], run["config"]["backtest"]
    source, metrics = run["config"]["source"], run["metrics"]
    chosen = json.loads(registry.resolve(db, run["artifacts"][0]).read_text(encoding="utf-8"))
    panel, snapshots = inputs(db, signal, source)
    if snapshots != run["snapshots"]:
        raise ValueError("input data changed since the selection run; select again first")
    synthetic, universe = source["kind"] == "synthetic", metrics["universe"]
    first, last = panel.calendar[_split(panel, config)].isoformat(), panel.calendar[-1].isoformat()
    with connect(db) as connection:
        connection.executescript(LOOKS)
        earlier = connection.execute(
            "SELECT frozen_sha256, run_id FROM portfolio_holdouts WHERE signal=? AND "
            "synthetic=? AND world_sha256=? AND first_day<=? AND last_day>=?",
            (signal, int(synthetic), universe, last, first)).fetchall()
    same = [r[1] for r in earlier if r[0] == metrics["frozen_sha256"]]
    if same:
        raise ValueError(f"this frozen configuration already used its holdout in run {same[0]}")
    trials = _past_trials(db, signal, universe)
    record = {"signal": signal, "backtest": config, "source": source, "select_run": select_run,
              "frozen": chosen["frozen"], "tau": chosen["tau"], "trial_sharpes_daily": trials,
              "frozen_sha256": metrics["frozen_sha256"], "earlier_looks": len(earlier)}

    def compute():
        # Counted before the result is known, so a crash still uses the look.
        with connect(db) as connection:
            connection.execute("INSERT INTO portfolio_holdouts VALUES (?,?,?,?,?,?,?,?)",
                               (signal, int(synthetic), universe, first, last,
                                metrics["frozen_sha256"], select_run,
                                datetime.now(UTC).isoformat()))
        return _holdout_result(panel, record, synthetic)

    return _record(db, HOLDOUT, record, snapshots, compute, lambda r: {
        "signal": signal, "synthetic": synthetic, "holdout_evaluated": True,
        "verdict": r["verdict"], "contaminated": r["contaminated"], "drift": r["drift"],
        "holdout_n": r["drift"]["n"], "trials": r["trials"], "universe": universe,
        "deflated_sharpe": r["deflated_sharpe"]})


def _holdout_result(panel: Panel, record: dict, synthetic: bool) -> dict:
    result = holdout(record["signal"], panel, record["backtest"], record,
                     record["trial_sharpes_daily"])
    tainted = record["earlier_looks"] > 0
    verdict = "validated" if result["passes"] and not tainted else "unvalidated"
    return {**result, "contaminated": tainted, "verdict": verdict, "synthetic": synthetic}


@registry.reproducer(SELECT)
def _reproduce_select(db: Path, run: dict) -> dict:
    return _check(db, run, lambda panel: {**select(run["config"]["signal"], panel,
                                                   run["config"]["backtest"]),
                                          "synthetic": run["metrics"]["synthetic"]})


@registry.reproducer(HOLDOUT)
def _reproduce_holdout(db: Path, run: dict) -> dict:
    """Recomputes the recorded evaluation; it is not a new look."""
    return _check(db, run, lambda panel: _holdout_result(panel, run["config"],
                                                         run["metrics"]["synthetic"]))


def _check(db: Path, run: dict, compute) -> dict:
    panel, snapshots = inputs(db, run["config"]["signal"], run["config"]["source"])
    if snapshots != run["snapshots"]:
        raise ValueError("input data changed since the run")
    if sha(json.loads(json.dumps(compute(panel)))) != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced backtest differs from the saved run")
    return {"metrics": {k: v for k, v in run["metrics"].items() if k != "trial_sharpes_daily"}}
