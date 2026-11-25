"""Write the SYNTHETIC M9 inputs used by tests/signals/test_recommend.py into a directory."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tests" / "signals"))
from test_recommend import build

if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    db, _, snapshot = build(root)
    (root / "README.md").write_text("SYNTHETIC filings, prices and holdings for the M9 demo. "
                                    "Not market data.\n", encoding="utf-8")
    print(json.dumps({"db": db.as_posix(), "snapshot_id": snapshot}))
