"""Recorded events as Parquet, partitioned by UTC date of local receipt.

Layout: data/market/<venue>/<PAIR>/date=YYYY-MM-DD/<session>-<part>.parquet. Rows keep the
arrival order in `seq`. One book message becomes several `bid`/`ask` rows followed by one
`check` row carrying the exchange checksum. `gap` rows mark every interval in which data
may be missing; nothing is filled or interpolated.

price and qty are integers in units of `10**-price_decimals` and `10**-qty_decimals`
(file metadata), so stored values reproduce the exchange's digits exactly.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

KINDS = ("snapshot", "bid", "ask", "check", "trade_buy", "trade_sell", "gap", "end")
SCHEMA = pa.schema([
    ("session", pa.string()), ("seq", pa.int64()), ("kind", pa.dictionary(pa.int8(), pa.string())),
    ("exchange_ns", pa.int64()), ("receive_ns", pa.int64()), ("price", pa.int64()),
    ("qty", pa.int64()), ("ref", pa.int64()), ("note", pa.string())])
ROOT = Path("data/market")


def pair_folder(root: Path, venue: str, pair: str) -> Path:
    return Path(root) / venue / pair.replace("/", "-").upper()


def day_of(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, UTC).date().isoformat()


class Writer:
    """Buffers rows and writes complete Parquet files; a crash loses at most one buffer."""

    def __init__(self, root: Path, venue: str, pair: str, session: str, metadata: dict,
                 flush_rows: int = 50000, listener=None):
        self.listener = listener
        self.folder, self.session = pair_folder(root, venue, pair), session
        self.metadata = {"venue": venue, "pair": pair, "session": session, **metadata}
        self.flush_rows, self.rows, self.seq, self.part = flush_rows, [], 0, 0

    def add(self, kind: str, receive_ns: int, exchange_ns: int | None = None,
            price: int | None = None, qty: int | None = None, ref: int | None = None,
            note: str | None = None) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        if self.rows and day_of(self.rows[-1][4]) != day_of(receive_ns):
            self.flush()
        self.rows.append((self.session, self.seq, kind, exchange_ns, receive_ns, price, qty, ref,
                          note))
        self.seq += 1
        if self.listener is not None:
            self.listener(kind, receive_ns, price, qty)

    def flush(self) -> Path | None:
        if not self.rows:
            return None
        folder = self.folder / f"date={day_of(self.rows[0][4])}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.session}-{self.part:05d}.parquet"
        columns = list(zip(*self.rows, strict=True))
        table = pa.table([pa.array(c, f.type) for c, f in zip(columns, SCHEMA, strict=True)],
                         schema=SCHEMA.with_metadata({"apex": json.dumps(self.metadata)}))
        temporary = path.with_suffix(".tmp")
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(path)
        self.rows, self.part = [], self.part + 1
        return path

    def maybe_flush(self) -> None:
        """Call only between messages, so a message never spans two files."""
        if len(self.rows) >= self.flush_rows:
            self.flush()


def files(root: Path, venue: str, pair: str, start: str, end: str) -> list[Path]:
    folder = pair_folder(root, venue, pair)
    return sorted(p for p in folder.glob("date=*/*.parquet")
                  if start <= p.parent.name.removeprefix("date=") <= end)


def metadata(path: Path) -> dict:
    return json.loads(pq.read_schema(path).metadata[b"apex"])
