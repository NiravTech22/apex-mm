from apex_mm.analytics.performance import summarize
from apex_mm.baselines.policies import Classical
from apex_mm.config import settings
from apex_mm.environments.market_making_env import MarketMakingEnv
from apex_mm.risk.risk_engine import Limits


def environment(**overrides):
    config = settings("market") | settings("agent") | overrides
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
