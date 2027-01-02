"""Rule outcomes of W2 portfolio challengers against the champion across SYNTHETIC universes.

Each seed is a different labeled synthetic universe evaluated in a throwaway
registry; this measures how stable each comparison is, not real-market facts.

    python scripts/w2_seed_rates.py --seeds 10 --output artifacts/v1/step4/seed-rates.json
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from apex_mm.challenge.harness import run_challenge
from apex_mm.core.config import load_config

CHALLENGERS = ["equal_weight", "min_variance_sample", "min_variance_ewma",
               "min_variance_denoised", "risk_parity_lw", "hrp", "hrp_denoised"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=3000)
    parser.add_argument("--config", type=Path, default=Path("configs/challenge.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_config(args.config)
    report = {"synthetic": True, "champion": settings["portfolio"]["champion"],
              "metric": settings["portfolio"]["metric"], "challengers": {}}
    for name in CHALLENGERS:
        rows = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            with tempfile.TemporaryDirectory() as tmp:
                stats = run_challenge(Path(tmp) / "a.sqlite", settings, "portfolio", name,
                                      {"synthetic_world": seed})["record"]["stats"]
            rows.append({"seed": seed, "rule_outcome": stats["rule_outcome"],
                         "mean_diff": stats["mean_diff"], "ci_lo": stats["ci_lo"],
                         "ci_hi": stats["ci_hi"], "tail_diff": stats["tail_diff"]})
        diffs = np.array([r["mean_diff"] for r in rows])
        report["challengers"][name] = {
            "adopt": sum(r["rule_outcome"] == "adopt" for r in rows), "seeds": len(rows),
            "ci_above_zero": sum(r["ci_lo"] > 0 for r in rows),
            "ci_below_zero": sum(r["ci_hi"] < 0 for r in rows),
            "mean_diff_avg": float(diffs.mean()), "runs": rows}
        print(name, {k: v for k, v in report["challengers"][name].items() if k != "runs"},
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
