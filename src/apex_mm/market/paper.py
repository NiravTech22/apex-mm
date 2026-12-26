"""Paper trading on the live public feed: no account, no key, no orders.

Live events go through the same `Engine` as historical replay, so a strategy decides and
fills by the same rules. Every prediction is committed to the database before its outcome
can be known, and settled from the book as it stood when it fell due. A gap, a restart or
the end of a session leaves open predictions `unobserved` and open segments `interrupted`;
their outcomes are never guessed.
"""

import asyncio
import json
import math
import os
import sqlite3
import time
from bisect import insort
from pathlib import Path

import psutil

from apex_mm.analytics.evidence import brier, interval_coverage, mean_interval
from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.market import kraken, tape
from apex_mm.market.calibrate import fill_probability
from apex_mm.market.strategies import Probe, Quoter
from apex_mm.simulator.replay import Engine, ReplayConfig

KIND = "paper.market"
HORIZON_NS = 60 * 10**9
PROBE_HOLD = 30.0
Z50, Z90 = 0.6744897501960817, 1.6448536269514722
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_segments (
 run_id TEXT NOT NULL, start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL,
 status TEXT NOT NULL CHECK (status IN ('open','complete','interrupted')), results TEXT,
 PRIMARY KEY (run_id, start_ns)
);
CREATE TABLE IF NOT EXISTS paper_predictions (
 id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, kind TEXT NOT NULL,
 item TEXT NOT NULL, made_ns INTEGER NOT NULL, due_ns INTEGER NOT NULL, logged_ns INTEGER NOT NULL,
 prediction TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('open','settled','unobserved')),
 outcome REAL, settled_ns INTEGER,
 CHECK (due_ns > made_ns), CHECK (settled_ns IS NULL OR settled_ns > made_ns),
 UNIQUE (run_id, kind, item, made_ns)
);
CREATE TABLE IF NOT EXISTS paper_lock (one INTEGER PRIMARY KEY CHECK (one = 1), pid INTEGER);
"""


def _alive(pid: int) -> bool:
    try:
        return "python" in psutil.Process(pid).name().lower() or pid == os.getpid()
    except psutil.Error:
        return False


def recover(db: Path) -> dict:
    """Close whatever a crashed session left open. Refuses while another session is running."""
    with connect(db) as c:
        c.executescript(SCHEMA)
        row = c.execute("SELECT pid FROM paper_lock").fetchone()
        if row and row[0] != os.getpid() and _alive(row[0]):
            raise ValueError(f"a paper session is already running (process {row[0]})")
        c.execute("INSERT OR REPLACE INTO paper_lock VALUES (1, ?)", (os.getpid(),))
        segments = c.execute("UPDATE paper_segments SET status='interrupted' "
                             "WHERE status='open'").rowcount
        open_ = c.execute("UPDATE paper_predictions SET status='unobserved' "
                          "WHERE status='open'").rowcount
        c.execute("UPDATE runs SET status='failed', error='interrupted' "
                  "WHERE kind=? AND status='running'", (KIND,))
    return {"segments_interrupted": segments, "predictions_unobserved": open_}


class Session:
    """Consumes stored rows one at a time (see `Writer.listener`)."""

    def __init__(self, db: Path, run_id: str, config: dict, clock=time.time_ns):
        self.run_id, self.config, self.clock = run_id, config, clock
        self.connection = sqlite3.connect(db, timeout=30)
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self.bid_prices: list[int] = []
        self.ask_prices: list[int] = []
        self.valid = False
        self.engine: Engine | None = None
        self.probes: Engine | None = None
        self.price_open: list[tuple[int, int]] = []  # (due, id)
        self.probe_open: dict[tuple, int] = {}
        self.next_prediction = 0

    # -- storage --------------------------------------------------------------------------
    def _predict(self, kind: str, item: str, made: int, due: int, prediction: dict) -> int:
        with self.connection as c:  # committed on exit, so before the outcome exists
            return c.execute(
                "INSERT INTO paper_predictions (run_id, kind, item, made_ns, due_ns, logged_ns, "
                "prediction, status) VALUES (?,?,?,?,?,?,?,'open')",
                (self.run_id, kind, item, made, due, self.clock(),
                 json.dumps(prediction, sort_keys=True))).lastrowid

    def _settle(self, number: int, outcome: float | None, now: int) -> None:
        with self.connection as c:
            c.execute("UPDATE paper_predictions SET status=?, outcome=?, settled_ns=? WHERE id=?",
                      ("unobserved" if outcome is None else "settled", outcome,
                       None if outcome is None else now, number))

    def close(self) -> None:
        self.connection.close()

    # -- segments -------------------------------------------------------------------------
    def _start(self, now: int) -> None:
        c = self.config
        end = now + int(c["window_seconds"] * 1e9)
        trading = {name: Quoter(name, params, c["k"], 1, c["replay"]["maker_bps"])
                   for name, params in c["frozen"].items()}
        probes = {str(d): Probe(d, PROBE_HOLD, 1) for d in c["probe_distances"]}
        book = (now, end, self.bids, self.asks)
        self.engine = Engine(trading, ReplayConfig(**c["replay"]), *book)
        self.probes = Engine(probes, ReplayConfig(
            queue=c["replay"]["queue"], latency_ms=c["replay"]["latency_ms"], maker_bps=0,
            taker_bps=0, size=1, max_units=1000), *book)
        self.next_prediction = now + 10 * 10**9
        with self.connection as connection:
            connection.execute("INSERT INTO paper_segments VALUES (?,?,?,'open',NULL)",
                               (self.run_id, now, end))
        self.start = now

    def _stop(self, now: int, complete: bool) -> None:
        if self.engine is None:
            return
        results = None
        if complete:
            done = self.engine.finish(self.engine.end_ns)
            results = {name: {k: v for k, v in r.items() if k not in ("fills", "orders")}
                       for name, r in done.items()}
        for _, number in self.price_open:
            self._settle(number, None, now)
        for number in self.probe_open.values():
            self._settle(number, None, now)
        self.price_open, self.probe_open = [], {}
        with self.connection as c:
            c.execute("UPDATE paper_segments SET status=?, results=? WHERE run_id=? AND start_ns=?",
                      ("complete" if complete else "interrupted",
                       json.dumps(results, sort_keys=True) if results else None, self.run_id,
                       self.start))
        self.engine = self.probes = None

    # -- events ---------------------------------------------------------------------------
    def __call__(self, name: str, now: int, price: int | None, qty: int | None) -> None:
        kind, price, qty = tape.CODE[name], price or 0, qty or 0
        # Settle first: the book still shows the state just before this event.
        while self.price_open and now >= self.price_open[0][0]:
            due, number = self.price_open.pop(0)
            self._settle(number, (self.engine.bid + self.engine.ask) / 2, due)
        if kind in (tape.GAP, tape.END):
            self._stop(now, False)
            self.valid = False
            return
        if kind == tape.SNAPSHOT:
            self._stop(now, False)
            self.bids, self.asks, self.bid_prices, self.ask_prices = {}, {}, [], []
            self.valid = False
            return
        dropped = []
        if kind == tape.BID:
            self._level(self.bids, self.bid_prices, price, qty)
        elif kind == tape.ASK:
            self._level(self.asks, self.ask_prices, price, qty)
        elif kind == tape.CHECK:
            depth = self.config["depth"]
            while len(self.bid_prices) > depth:
                dropped.append((tape.DROP_BID, self.bid_prices.pop(0)))
                del self.bids[dropped[-1][1]]
            while len(self.ask_prices) > depth:
                dropped.append((tape.DROP_ASK, self.ask_prices.pop()))
                del self.asks[dropped[-1][1]]
            self.valid = bool(self.bids and self.asks)
        if self.engine is not None:
            going = True
            for item in [*((k, now, p, 0) for k, p in dropped), (kind, now, price, qty)]:
                self.probes.event(*item)
                going = self.engine.event(*item) and going
            self._watch_probes(now)
            if not going:
                self._stop(now, True)
            elif kind == tape.CHECK:
                self._price_prediction(now)
        if self.engine is None and self.valid and kind == tape.CHECK:
            self._start(now)

    @staticmethod
    def _level(levels, prices, price, qty) -> None:
        if qty:
            if price not in levels:
                insort(prices, price)
            levels[price] = qty
        elif price in levels:
            del levels[price]
            prices.remove(price)

    def _price_prediction(self, now: int) -> None:
        if now < self.next_prediction or now + HORIZON_NS >= self.engine.end_ns \
                or self.engine.volatility <= 0:
            return
        mid = (self.engine.bid + self.engine.ask) / 2
        sd = self.engine.volatility * math.sqrt(HORIZON_NS / 1e9)
        number = self._predict("price", "mid", now, now + HORIZON_NS, {
            "mean": mid, "sd": sd, "lo50": mid - Z50 * sd, "hi50": mid + Z50 * sd,
            "lo90": mid - Z90 * sd, "hi90": mid + Z90 * sd})
        self.price_open.append((now + HORIZON_NS, number))
        self.next_prediction = now + HORIZON_NS

    def _watch_probes(self, now: int) -> None:
        c = self.config
        for agent in self.probes.agents:
            for o in agent.orders:
                key = (agent.name, o.side, o.placed_ns)
                if key not in self.probe_open and o.cancel_at is None and not o.live:
                    distance = o.side * (o.placed_mid - o.price)
                    p = fill_probability(c["fill_model"], c["curve"], c["volatility"], distance,
                                         PROBE_HOLD)
                    self.probe_open[key] = self._predict(
                        "fill", f"{agent.name}:{o.side}", o.placed_ns,
                        o.active_at + int(PROBE_HOLD * 1e9), {"p": p, "distance": distance})
            for o in agent.done:
                number = self.probe_open.pop((agent.name, o["side"], o["placed_ns"]), None)
                if number is not None:
                    seen = o["filled"] or o["seconds"] >= PROBE_HOLD - 1.5
                    self._settle(number, float(o["filled"]) if seen else None, now)
            agent.done.clear()
            # An order rejected on arrival never rested, so its fill forecast has no outcome.
            resting = {(agent.name, o.side, o.placed_ns) for o in agent.orders}
            for key in [k for k in self.probe_open if k[0] == agent.name and k not in resting]:
                self._settle(self.probe_open.pop(key), None, now)


def summary(db: Path, run_id: str | None = None, scale: float = 1.0) -> dict:
    """Calibration and paper P&L from stored rows, for one session or all of them."""
    where, args = ("WHERE run_id=?", (run_id,)) if run_id else ("", ())
    with connect(db) as c:
        c.executescript(SCHEMA)
        rows = c.execute(f"SELECT * FROM paper_predictions {where} ORDER BY made_ns, id",
                         args).fetchall()
        segments = c.execute(f"SELECT status, results FROM paper_segments {where} "
                             "ORDER BY start_ns", args).fetchall()
    done = [(json.loads(r["prediction"]), r["outcome"], r["kind"]) for r in rows
            if r["status"] == "settled"]
    price = [(p, y) for p, y, kind in done if kind == "price"]
    fill = [(p, y) for p, y, kind in done if kind == "fill"]
    out = {"predictions": len(rows), "settled": len(done),
           "unobserved": sum(r["status"] == "unobserved" for r in rows),
           "logged_before_due": all(r["logged_ns"] < r["due_ns"] for r in rows),
           "segments": {s: sum(r["status"] == s for r in segments)
                        for s in ("complete", "interrupted", "open")}}
    if price:
        actual = [y for _, y in price]
        out["price_interval_60s"] = {
            level: interval_coverage([p[f"lo{level}"] for p, _ in price],
                                     [p[f"hi{level}"] for p, _ in price], actual)
            for level in ("50", "90")}
    if fill:
        out["fill_probability"] = brier([p["p"] for p, _ in fill], [y for _, y in fill])
    results = [json.loads(r["results"]) for r in segments if r["results"]]
    out["strategies"] = {
        name: {"net": sum(r[name]["pnl"] for r in results) / scale,
               "gross": sum(r[name]["gross"] for r in results) / scale,
               "fees": sum(r[name]["fees"] for r in results) / scale,
               "passive_fills": sum(r[name]["passive_fills"] for r in results),
               "net_per_segment": mean_interval([r[name]["pnl"] / scale for r in results])}
        for name in (results[0] if results else {})}
    return out


def settings_from(db: Path, compare_run: str) -> dict:
    """Frozen strategies and fill curve from a completed `mm compare` run."""
    from apex_mm.market.study import load_result

    run, _ = load_result(db, compare_run, "mm.compare")
    _, fit = load_result(db, run["config"]["calibration_run"], "market.calibrate")
    config = run["config"]
    curve = fit["intensity"]
    return {"pair": config["source"]["pair"], "frozen": config["frozen"],
            "k": curve["k"], "curve": curve, "fill_model": fit["fill_model"]["chosen"],
            "volatility": fit["volatility_per_sqrt_second"]["train"], "depth": kraken.DEPTH,
            "window_seconds": 300.0, "replay": {**config["replay"], "queue": "conservative"},
            "probe_distances": sorted({round(x / curve["k"]) for x in (0.0, 1, 2)}),
            "compare_run": compare_run}


def run_live(db: Path, config: dict, root: Path, seconds: float, *, log=print, **options) -> dict:
    db = Path(db)
    recovered = recover(db)
    run_id = registry.start_run(db, KIND, {**config, "root": Path(root).as_posix()}, {})
    session = Session(db, run_id, config)
    try:
        counts = asyncio.run(kraken.record(root, config["pair"], seconds, log=log,
                                           listener=session, **options))
        paths = sorted(Path(root).rglob(f"{counts['session']}-*.parquet"))
        meta = tape.metadata(paths[0])
        scale = 10 ** (meta["price_decimals"] + meta["qty_decimals"])
        result = {**summary(db, run_id, scale), "scale": scale, "recorder": counts}
        with connect(db) as c:
            c.execute("UPDATE runs SET config=? WHERE id=?", (json.dumps(
                {**config, "root": Path(root).as_posix(),
                 "files": [p.relative_to(root).as_posix() for p in paths]}, sort_keys=True), run_id))
        registry.finish_run(db, run_id, result,
                            {"recording": {"sha256": tape.file_hash(paths)}})
    except BaseException as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        recover(db)
        raise
    finally:
        session.close()
        with connect(db) as c:
            c.execute("DELETE FROM paper_lock WHERE pid=?", (os.getpid(),))
    return {"run_id": run_id, "recovered": recovered, **result}


def feed(session: Session, paths: list[Path]) -> None:
    """Push a stored recording through a session exactly as it arrived."""
    _, columns, _ = tape.load(paths)
    names = {code: name for name, code in tape.CODE.items()}
    for kind, now, price, qty in zip(*(columns[k].tolist() for k in
                                       ("kind", "receive_ns", "price", "qty")), strict=True):
        session(names[kind], now, price, qty)


@registry.reproducer(KIND)
def _reproduce(db: Path, run: dict) -> dict:
    """Replays the session's own recording; the wall-clock logging time is not compared."""
    import tempfile

    config = run["config"]
    paths = [Path(config["root"]) / name for name in config["files"]]
    if tape.file_hash(paths) != run["snapshots"]["recording"]["sha256"]:
        raise ValueError("the session's recording changed")
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "paper.sqlite"
        with connect(copy) as c:
            c.executescript(SCHEMA)
        session = Session(copy, run["id"], config, clock=lambda: 0)
        try:
            feed(session, paths)
        finally:
            session.close()
        again = summary(copy, run["id"], run["metrics"]["scale"])
    for key, value in again.items():
        if key != "logged_before_due" and json.loads(json.dumps(value)) != run["metrics"][key]:
            raise ValueError(f"replayed paper session differs in {key}")
    return {"metrics": {k: run["metrics"][k] for k in ("predictions", "settled", "segments")}}
