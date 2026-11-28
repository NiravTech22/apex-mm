"""Registry-recorded W2 comparison: walk-forward table, paired CIs, robustness.

For every rule: out-of-sample volatility, drawdown, daily CVaR, turnover and
cost; paired month-by-month comparisons (month-block bootstrap, the harness's
`decide`) of net return and negative realised variance against equal weight
and against the benchmark; weight instability under resampled covariance
inputs; and, on synthetic universes, the true variance of each rule's weights
under the known regime covariance. Descriptive only: decisions are made by
`apex-mm challenge --domain portfolio` on the frozen holdout.
"""

import hashlib
import json
import uuid
from datetime import date
from pathlib import Path

from apex_mm.core import registry


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=float)


def study(universe_params: dict, compare_config: dict, rule_config: dict | None = None) -> dict:
    from apex_mm.challenge.harness import Evidence, decide
    from apex_mm.portfolio.compare import DEFAULT_COMPARE, compare, perturbation, true_risk
    from apex_mm.portfolio.universe import make_universe

    params = dict(universe_params)
    seed = params.pop("seed")
    if "start" in params:
        params["start"] = date.fromisoformat(params["start"])
    universe = make_universe(seed, **params)
    config = {**DEFAULT_COMPARE, **compare_config}
    result = compare(universe.returns, universe.benchmark, config)
    names = [n for n in result["strategies"] if n != "benchmark"]
    paired = []
    for baseline in ("equal_weight", "benchmark"):
        for name in names:
            if name == baseline:
                continue
            for metric in ("net_return", "neg_variance"):
                a = result["monthly"][baseline][metric]
                b = result["monthly"][name][metric]
                evidence = Evidence("portfolio", baseline, name, metric, "event_month",
                                    "synthetic", list(a.index), a.tolist(), b.tolist(), "")
                stats = decide(evidence, rule_config)
                paired.append({"strategy": name, "baseline": baseline, "metric": metric,
                               **{k: stats[k] for k in ("n", "mean_diff", "ci_lo", "ci_hi",
                                                        "p_underperform", "tail_diff")}})
    middle = len(universe.returns) // 2
    return {"synthetic": True, "universe": universe_params, "config": config,
            "start": result["start"], "end": result["end"],
            "strategies": result["strategies"], "paired": paired,
            "perturbation": perturbation(universe.returns, names, config, middle),
            "true_risk": true_risk(universe, universe.returns, names, config),
            "stress_share": float(universe.regimes.mean())}


def run_compare(db: Path, universe_params: dict, compare_config: dict,
                rule_config: dict | None = None) -> dict:
    db = Path(db)
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "portfolio-compare.json"
    config = {"universe": universe_params, "compare": compare_config, "rule": rule_config}
    snapshots = {"universe": {"sha256": hashlib.sha256(canonical(universe_params).encode())
                              .hexdigest(), "params": universe_params}}
    registry.start_run(db, "portfolio.compare", config, snapshots, [output], run_id)
    try:
        result = study(universe_params, compare_config, rule_config)
        digest = hashlib.sha256(canonical(result).encode()).hexdigest()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True, default=float),
                          encoding="utf-8")
        registry.finish_run(db, run_id, {"output_sha256": digest, "synthetic": True})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "artifact": registry.portable(db, output), "result": result}


@registry.reproducer("portfolio.compare")
def _reproduce(db: Path, run: dict) -> dict:
    c = run["config"]
    result = study(c["universe"], c["compare"], c["rule"])
    if hashlib.sha256(canonical(result).encode()).hexdigest() != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced portfolio comparison differs from the saved run")
    return {"metrics": run["metrics"]}
