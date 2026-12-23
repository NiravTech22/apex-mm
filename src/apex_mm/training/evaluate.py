from apex_mm.analytics.performance import summarize
from apex_mm.baselines.policies import Classical
from apex_mm.config import settings
from apex_mm.environments.market_making_env import MarketMakingEnv
from apex_mm.risk.risk_engine import Limits

PROFILES = {"realistic": "market", "legacy": "market_legacy"}


def environment(profile="realistic", **overrides):
    """Build a session. `legacy` reproduces results archived before the D1 correction.

    Fees come from the named schedule in configs/costs.yaml unless overridden, either
    in bps (`maker_fee_bps`, `taker_fee_bps`) or in ticks per unit (`maker_fee`, `taker_fee`).
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown simulator profile {profile!r}")
    config = settings(PROFILES[profile]) | settings("agent") | overrides
    schedule = config.pop("fee_schedule", None)
    if schedule and not {"maker_fee", "taker_fee", "maker_fee_bps"} & set(overrides):
        fees = settings("costs")["schedules"][schedule]
        config |= {"maker_fee_bps": fees["maker_bps"], "taker_fee_bps": fees["taker_bps"]}
    return MarketMakingEnv(**config, limits=Limits(**settings("risk")))


def episode(policy, seed: int, **config):
    env = environment(**config)
    obs, _ = env.reset(seed=seed)
    for _ in range(env.steps):
        action = (
            policy.action(env)
            if isinstance(policy, Classical)
            else int(policy.predict(obs, deterministic=True)[0])
        )
        obs, *_ = env.step(action)
    return summarize(env), env


if __name__ == "__main__":
    import json

    for name in ("fixed", "skew", "as"):
        metrics, _ = episode(Classical(name), 50000)
        print(json.dumps({"strategy": name, "pnl": metrics["pnl"], "fees": metrics["fees"]}))
