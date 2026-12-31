"""M8 control: retrain the `scaled` variant and evaluate its 48 archived sessions.

Run once with the archived float ledger on the import path and once with the
integer ledger, to separate ledger effects from host or training nondeterminism.
Usage: python scripts/m8_scaled_control.py OUTPUT_DIR LABEL
"""

import json
import sys
from pathlib import Path

import torch

import apex_mm.simulator.account as ledger
from apex_mm.training.evaluate import episode
from apex_mm.training.experiments import SCENARIOS, VARIANTS
from apex_mm.training.train import train

if __name__ == "__main__":
    out, label = Path(sys.argv[1]), sys.argv[2]
    torch.set_num_threads(1)
    seed, config = VARIANTS["scaled"]
    config = config | {"profile": "legacy"}
    model = train(out / label / "model", seed, config)
    rows = []
    for scenario in ("stable", "switching", "vol_x1.7"):
        for session in range(50000, 50016):
            metrics, _ = episode(model, session, **(config | SCENARIOS[scenario]))
            rows.append({"scenario": scenario, "seed": session, "pnl": metrics["pnl"],
                         "fills": metrics["fills"]})
    record = {"label": label, "ledger_module": Path(ledger.__file__).as_posix(),
              "integer_ledger": hasattr(ledger.Account, "cash_units"), "episodes": rows}
    (out / f"{label}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "episodes"}))
