"""Market-making domain: policies compared on frozen simulation seeds.

Both sides play the same scenarios on the same exogenous seeds (identical order
flow), so each (scenario, seed) is a paired observation; the bootstrap
resamples seeds. Values are session P&L in ticks after maker/taker fees. The
holdout seed range is reserved for evaluation and never used for tuning.
Simulation results say nothing about real-market profitability.
"""

from pathlib import Path
from typing import ClassVar

from apex_mm.challenge.harness import Challenger, Domain, Evidence, domain


def policy(spec: Challenger):
    from apex_mm.baselines.policies import Classical

    params = dict(spec.params)
    kind = params.pop("policy")
    if kind == "classical":
        return Classical(**params)
    raise ValueError(f"unknown policy kind {kind!r}")


def outcomes(spec: Challenger, scenarios: dict[str, dict], seeds: list[int], metric: str,
             profile: str = "legacy"):
    from apex_mm.training.evaluate import episode

    model = policy(spec)
    return {(name, seed): float(episode(model, seed, profile=profile, **config)[0][metric])
            for name, config in scenarios.items() for seed in seeds}


def scenario_configs(names: list[str]) -> dict[str, dict]:
    from apex_mm.training.experiments import SCENARIOS

    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        raise ValueError(f"unknown scenarios: {unknown}")
    return {n: SCENARIOS[n] for n in names}


@domain("mm")
class MarketMakingDomain(Domain):
    champions: ClassVar[dict[str, Challenger]] = {
        "skew": Challenger("skew", "inventory skew, 1 unit (v0.3 study benchmark)",
                           {"policy": "classical", "name": "skew"})}
    challengers: ClassVar[dict[str, Challenger]] = {
        "identity": Challenger("identity", "trivial: the champion itself (must be rejected)",
                               {"policy": "classical", "name": "skew"}),
        "fixed": Challenger("fixed", "trivial: symmetric one-tick quotes, no inventory skew",
                            {"policy": "classical", "name": "fixed"}),
    }

    def source(self, settings: dict, options: dict, db: Path) -> tuple[dict, dict]:
        first = int(settings["holdout_first_seed"])
        seeds = list(range(first, first + int(settings["holdout_seeds"])))
        source = {"kind": "simulation", "seeds": seeds, "scenarios": list(settings["scenarios"]),
                  "profile": settings.get("profile", "legacy"),
                  "scenario_configs": scenario_configs(list(settings["scenarios"]))}
        snapshot = {"seeds": {"first": first, "count": len(seeds)},
                    "scenarios": source["scenario_configs"]}
        if source["profile"] != "legacy":  # legacy keeps its hash: used holdouts stay used
            snapshot["profile"] = source["profile"]
        return source, snapshot

    def evaluate(self, settings: dict, champion: Challenger, challenger: Challenger,
                 source: dict, db: Path) -> Evidence:
        scenarios = source["scenario_configs"]
        metric = settings.get("metric", "pnl")
        profile = source.get("profile", "legacy")  # runs saved before D1 used the legacy rules
        a = outcomes(champion, scenarios, source["seeds"], metric, profile)
        b = outcomes(challenger, scenarios, source["seeds"], metric, profile)
        keys = sorted(a)
        breakdown = {}
        for name in scenarios:
            sub = [k for k in keys if k[0] == name]
            breakdown[name] = {"seeds": len(sub),
                               "champion_mean": sum(a[k] for k in sub) / len(sub),
                               "challenger_mean": sum(b[k] for k in sub) / len(sub)}
        return Evidence(
            domain="mm", champion=champion.name, challenger=challenger.name,
            metric=f"session {metric} (ticks)", unit="seed", kind="simulation",
            clusters=[str(seed) for _, seed in keys],
            champion_values=[a[k] for k in keys], challenger_values=[b[k] for k in keys],
            costs="maker/taker fees from configs/market.yaml per scenario",
            breakdown=breakdown, notes=["simulation only; not evidence of real profitability"])
