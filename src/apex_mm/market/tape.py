"""Load recordings, rebuild and verify the book, and cut them into gap-free windows."""

import hashlib
import zlib
from array import array
from bisect import bisect_left, insort
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from apex_mm.market.store import KINDS, metadata

CODE = {name: i for i, name in enumerate(KINDS)}
SNAPSHOT, BID, ASK, CHECK, TRADE_BUY, TRADE_SELL, GAP, END = (CODE[k] for k in KINDS)
DROP_BID, DROP_ASK = 100, 101  # a level left the recorded depth: its size is unknown, not zero
LISTED = 12  # first gaps listed in a report


@dataclass
class Window:
    """A gap-free stretch: the book at its start and the events after it (integer units)."""

    index: int
    start_ns: int
    end_ns: int
    bids: dict[int, int]
    asks: dict[int, int]
    kinds: array = field(default_factory=lambda: array("q"))
    times: array = field(default_factory=lambda: array("q"))  # local receive clock
    prices: array = field(default_factory=lambda: array("q"))
    sizes: array = field(default_factory=lambda: array("q"))

    def add(self, kind: int, now: int, price: int, size: int) -> None:
        self.kinds.append(kind)
        self.times.append(now)
        self.prices.append(price)
        self.sizes.append(size)


def _set(levels: dict[int, int], prices: list[int], price: int, size: int) -> None:
    """Update one level, keeping `prices` the ascending list of keys."""
    if size:
        if price not in levels:
            insort(prices, price)
        levels[price] = size
    elif price in levels:
        del levels[price]
        del prices[bisect_left(prices, price)]


def file_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def load(paths: list[Path]) -> tuple[dict, dict[str, np.ndarray], dict[int, str]]:
    """Metadata, columns in arrival order (sessions by start time) and gap notes by row."""
    if not paths:
        raise ValueError("no recorded market data for the requested pair and dates")
    metas = {p: metadata(p) for p in paths}
    if len({(m["price_decimals"], m["qty_decimals"], m["tick"], m["depth"])
            for m in metas.values()}) != 1:
        raise ValueError("recordings use different precisions or depths")
    ordered = sorted(paths, key=lambda p: (metas[p]["started_ns"], p.name))
    parts: dict[str, list] = {k: [] for k in ("kind", "exchange_ns", "receive_ns", "price", "qty",
                                              "ref", "seq", "session")}
    notes, offset = {}, 0
    sessions: list[str] = []
    for path in ordered:
        table = pq.read_table(path)
        kind = table["kind"].combine_chunks()
        if hasattr(kind, "chunks"):
            kind = kind.chunk(0)
        lookup = np.array([CODE[v] for v in kind.dictionary.to_pylist()])
        parts["kind"].append(lookup[kind.indices.to_numpy()])
        for name in ("exchange_ns", "receive_ns", "price", "qty", "ref", "seq"):
            parts[name].append(table[name].fill_null(0).to_numpy())
        if metas[path]["session"] not in sessions:
            sessions.append(metas[path]["session"])
        parts["session"].append(np.full(len(table), len(sessions) - 1))
        for i, note in enumerate(table["note"].to_pylist()):
            if note is not None:
                notes[offset + i] = note
        offset += len(table)
    meta = metas[ordered[0]] | {"synthetic": any(m.get("synthetic") for m in metas.values()),
                                "sessions": sessions}
    return meta, {k: np.concatenate(v) for k, v in parts.items()}, notes


def walk(meta: dict, columns: dict[str, np.ndarray], notes: dict[int, str],
         window_seconds: float | None = None) -> tuple[dict, list[Window]]:
    """Rebuild the book, re-verify every checksum, and optionally cut fixed windows.

    A window is dropped if any gap, session change, failed checksum or missing snapshot
    falls inside it. Windows start at multiples of `window_seconds` on the receive clock.
    """
    depth = int(meta["depth"])
    kinds, receive = columns["kind"].tolist(), columns["receive_ns"].tolist()
    price, qty = columns["price"].tolist(), columns["qty"].tolist()
    ref, session, seq = (columns[k].tolist() for k in ("ref", "session", "seq"))
    step = int(window_seconds * 1e9) if window_seconds else None
    bids: dict[int, int] = {}
    asks: dict[int, int] = {}
    bid_prices: list[int] = []  # ascending
    ask_prices: list[int] = []
    valid = False
    report = {"rows": len(kinds), "checksums": 0, "checksum_failures": 0, "crossed_books": 0,
              "snapshots": 0, "trades": 0, "gap_rows": 0, "sequence_breaks": 0,
              "missed_trade_ids": 0, "receive_time_reversals": 0, "covered_seconds": 0.0}
    gaps, windows = [], []
    current: Window | None = None
    last_trade = previous = previous_session = None
    broken_at = None
    snapshotting = False

    def close_out(reason, at, resume=True):
        nonlocal valid, current, broken_at, bids, asks, bid_prices, ask_prices
        valid, current, bids, asks, bid_prices, ask_prices = False, None, {}, {}, [], []
        if resume:
            broken_at = at
            gaps.append({"at_ns": at, "reason": reason})

    for i, kind in enumerate(kinds):
        now = receive[i]
        if previous is not None and session[i] == previous_session:
            if seq[i] != seq[i - 1] + 1:
                report["sequence_breaks"] += 1
                close_out("missing rows in the recording", now)
            if now < previous:
                report["receive_time_reversals"] += 1
            elif valid:
                report["covered_seconds"] += (now - previous) / 1e9
        elif previous is not None:
            close_out("new recording session", now)
            last_trade = None
        previous, previous_session = now, session[i]
        if kind == GAP:
            report["gap_rows"] += 1
            note = notes.get(i, "gap")
            if note.startswith("missed trades"):
                current = None  # the book is intact, but queue positions would be wrong
                gaps.append({"at_ns": now, "reason": note})
            else:
                close_out(note, now)
            continue
        if kind == END:
            close_out("end", now, resume=False)
            continue
        if kind == SNAPSHOT:
            bids, asks, bid_prices, ask_prices, snapshotting = {}, {}, [], [], True
            report["snapshots"] += 1
            if broken_at is not None and gaps:
                gaps[-1]["seconds"] = (now - broken_at) / 1e9
                broken_at = None
            continue
        if kind in (TRADE_BUY, TRADE_SELL):
            report["trades"] += 1
            if last_trade is not None and ref[i] != last_trade + 1:
                report["missed_trade_ids"] += 1
            last_trade = ref[i]
        elif kind == CHECK:
            if not bids or not asks:
                continue
            while len(bid_prices) > depth or len(ask_prices) > depth:
                code = DROP_BID if len(bid_prices) > depth else DROP_ASK
                level = bid_prices.pop(0) if code == DROP_BID else ask_prices.pop()
                del (bids if code == DROP_BID else asks)[level]
                if current is not None:
                    current.add(code, now, level, 0)
            top_bids, top_asks = bid_prices[:-11:-1], ask_prices[:10]
            text = "".join(f"{p}{asks[p]}" for p in top_asks) + "".join(
                f"{p}{bids[p]}" for p in top_bids)
            report["checksums"] += 1
            if zlib.crc32(text.encode("ascii")) != ref[i]:
                report["checksum_failures"] += 1
                close_out("checksum mismatch on re-verification", now)
                continue
            if top_bids[0] >= top_asks[0]:
                report["crossed_books"] += 1
            valid, snapshotting = True, False
        elif kind == BID:
            _set(bids, bid_prices, price[i], qty[i])
        elif kind == ASK:
            _set(asks, ask_prices, price[i], qty[i])
        if current is not None:
            current.add(kind, now, price[i], qty[i])
        if step and valid and not snapshotting and kind == CHECK:
            if current is not None and now >= current.end_ns:
                windows.append(current)
                current = None
            slot = now // step
            if current is None and now - slot * step < 2 * 10**9:
                current = Window(int(slot), now, int((slot + 1) * step), dict(bids), dict(asks))
    report["gaps"] = len(gaps)
    report["gap_list"] = gaps[:LISTED]
    return report, windows


def verify(paths: list[Path]) -> dict:
    meta, columns, notes = load(paths)
    report, _ = walk(meta, columns, notes)
    stamped = columns["exchange_ns"] > 0
    lag = (columns["receive_ns"][stamped] - columns["exchange_ns"][stamped]) / 1e6
    first, last = int(columns["receive_ns"].min()), int(columns["receive_ns"].max())
    report["receive_minus_exchange_ms"] = {
        "p01": float(np.quantile(lag, 0.01)), "median": float(np.median(lag)),
        "p99": float(np.quantile(lag, 0.99)),
        "note": "includes the offset between the local clock and the exchange clock"}
    report.update(pair=meta["pair"], sessions=meta["sessions"], synthetic=meta["synthetic"],
                  first_ns=first, last_ns=last, span_seconds=(last - first) / 1e9,
                  files=len(paths), data_sha256=file_hash(paths))
    report["ok"] = (report["checksum_failures"] == 0 and report["crossed_books"] == 0
                    and report["sequence_breaks"] == 0 and report["checksums"] > 0)
    return report
