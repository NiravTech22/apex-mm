"""Which signals may contribute drift: only those with a passed, real-data holdout run."""

import json
import sqlite3
from pathlib import Path

RUN_KIND = "portfolio.signal_backtest"


def signal_evidence(db: Path | None, name: str) -> dict:
    """Latest holdout verdict for a signal. Missing, failed or synthetic evidence never counts."""
    none = {"signal": name, "status": "unvalidated", "holdout_run_id": None, "n": 0,
            "mu_hat": 0.0, "se": 1.0, "tau": 0.0}
    if db is None or not Path(db).exists():
        return none
    uri = f"file:{Path(db).resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        rows = connection.execute(
            "SELECT id, metrics FROM runs WHERE kind=? AND status='complete' "
            "ORDER BY created_at DESC", (RUN_KIND,)).fetchall()
    except sqlite3.DatabaseError:
        return none
    finally:
        connection.close()
    for run_id, text in rows:
        metrics = json.loads(text)
        if metrics.get("signal") != name or metrics.get("synthetic", True) \
                or not metrics.get("holdout_evaluated"):
            continue
        # The newest real holdout decides; an earlier pass cannot outvote a later failure.
        passed = metrics.get("verdict") == "validated"
        drift = metrics["drift"]
        return {"signal": name, "status": "validated" if passed else "unvalidated",
                "holdout_run_id": run_id, "n": metrics.get("holdout_n", 0),
                "mu_hat": drift["mu_hat"], "se": drift["se"], "tau": drift["tau"]}
    return none
