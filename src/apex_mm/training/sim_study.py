"""Before/after study of the simulator corrections (D1). SYNTHETIC tapes, not market data.

Every policy plays the same exogenous tapes (same seeds) under each rule set, so
differences are paired. `legacy` reproduces the archived simulator exactly.
"""

import hashlib
import json
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from apex_mm.analytics.performance import paired
from apex_mm.core import registry

RULES = {
    "legacy": {"profile": "legacy"},
    "persistent": {"profile": "legacy", "queue": "persistent"},
    "persistent_keep": {"profile": "legacy", "queue": "persistent", "keep_quotes": True},
    "persistent_1_2bps": {"queue": "persistent", "maker_fee_bps": 1, "taker_fee_bps": 2},
    "persistent_retail": {"queue": "persistent"},  # configs/market.yaml: Kraken lowest tier
}
POLICIES = {
    "fixed": {"name": "fixed"}, "skew": {"name": "skew"}, "as": {"name": "as"},
    "as-free": {"name": "as", "free": True}, "as-fee": {"name": "as-fee", "free": True},
    "ppo-archived": {},
}
REFERENCE = Path("artifacts/reference/policy.zip")


def _cell(job) -> list[dict]:
    from apex_mm.baselines.policies import Classical
    from apex_mm.training.evaluate import episode

    rules, policy, overrides, seeds = job
    if policy == "ppo-archived":
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        model = PPO.load(REFERENCE, device="cpu")
    else:
        model = Classical(**POLICIES[policy])
    rows = []
    for seed in seeds:
        metrics, env = episode(model, seed, **overrides)
        rows.append({"rules": rules, "policy": policy, "seed": seed, "pnl": metrics["pnl"],
                     "gross": metrics["gross"], "fees": metrics["fees"],
                     "fills": metrics["fills"], "breaker": metrics["breaker"], "max_drawdown": metrics["max_drawdown"],
                     "traded_units": sum(abs(f["signed"]) for f in env.fills)})
    return rows


def compute(config: dict, workers: int = 8) -> tuple[dict, pd.DataFrame]:
    seeds = list(range(config["first_seed"], config["first_seed"] + config["count"]))
    blocks = [seeds[i:i + 50] for i in range(0, len(seeds), 50)]
    jobs = [(rules, policy, overrides, block) for rules, overrides in config["rules"].items()
            for policy in config["policies"] for block in blocks]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for part in pool.map(_cell, jobs) for row in part]
    data = pd.DataFrame(rows).sort_values(["rules", "policy", "seed"], ignore_index=True)
    table, versus = [], []
    for rules in config["rules"]:
        wide = data[data.rules == rules].pivot(index="seed", columns="policy", values="pnl")
        for policy in config["policies"]:
            g = data[(data.rules == rules) & (data.policy == policy)]
            table.append({"rules": rules, "policy": policy, "mean_pnl": float(g.pnl.mean()),
                          "se": float(g.pnl.std() / np.sqrt(len(g))),
                          "mean_gross": float(g.gross.mean()), "mean_fees": float(g.fees.mean()),
                          "mean_fills": float(g.fills.mean()),
                          "breaker_rate": float(g.breaker.mean()),
                          "mean_units": float(g.traded_units.mean()),
                          "mean_max_drawdown": float(g.max_drawdown.mean())})
            if policy != "skew":
                diff = paired(wide[policy], wide["skew"])
                versus.append({"rules": rules, "left": policy, "right": "skew",
                               **{k: float(v) for k, v in diff.items()}})
    digest = hashlib.sha256(data.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    return {"label": "SYNTHETIC simulator sessions; P&L in ticks per session",
            "episodes_sha256": digest, "table": table, "paired_vs_skew": versus}, data


def run(db: Path, first_seed: int = 70000, count: int = 200, workers: int = 8) -> dict:
    db = Path(db)
    from apex_mm.config import settings

    fees = settings("costs")["schedules"][settings("market")["fee_schedule"]]
    rules = {k: dict(v) for k, v in RULES.items()}
    rules["persistent_retail"] |= {"maker_fee_bps": fees["maker_bps"],
                                   "taker_fee_bps": fees["taker_bps"]}
    config = {"first_seed": first_seed, "count": count, "rules": rules, "policies": list(POLICIES)}
    run_id = uuid.uuid4().hex
    folder = db.parent / "runs" / run_id
    snapshots = {"policy": {"sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest()}}
    registry.start_run(db, "mm.sim_study", config, snapshots, [folder / "study.json"], run_id)
    try:
        result, data = compute(config, workers)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "study.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        data.to_csv(folder / "episodes.csv", index=False, encoding="utf-8")
        registry.finish_run(db, run_id, {"episodes_sha256": result["episodes_sha256"]})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, **result}


@registry.reproducer("mm.sim_study")
def _reproduce(db: Path, run: dict) -> dict:
    result, _ = compute(run["config"])
    if result["episodes_sha256"] != run["metrics"]["episodes_sha256"]:
        raise ValueError("reproduced sessions differ from the saved run")
    return {"metrics": run["metrics"]}
