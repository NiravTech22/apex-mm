"""Latest quote strictly before a decision time, from the existing quote CSV format."""

from datetime import datetime
from pathlib import Path

from apex_mm.accounts.files import read_csv
from apex_mm.accounts.midpoint import timestamp


def latest_quote(path: Path, symbol: str, as_of: datetime) -> dict | None:
    rows = [r for r in read_csv(Path(path).read_bytes(), quotes=True)
            if r["symbol"].strip().upper() == symbol.upper()]
    known = [(timestamp(r["quoted_at"]), r) for r in rows]
    known = [(t, r) for t, r in known if t.to_pydatetime() < as_of]
    if not known:
        return None
    when, row = max(known, key=lambda item: item[0])
    return {"bid": row["bid"], "ask": row["ask"], "quoted_at": when.isoformat(),
            "currency": row["currency"], "feed": row["feed"]}
