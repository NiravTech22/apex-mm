"""PPO against tuned classical quoting on the corrected, calibrated simulator (D8).

SYNTHETIC sessions whose volatility, order rate, sweep depth and fees come from a
`market.calibrate` run. One simulator tick is rescaled so that one-second volatility is
`TARGET_VOL` ticks; fees keep their true size relative to that volatility.

Fair comparison: every method quotes one unit per side, gets four configurations scored on
the same validation seeds, and is then evaluated once on seeds nobody used before.
"""

import hashlib
import itertools
import json
import math
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np

from apex_mm.analytics.performance import paired
from apex_mm.config import settings
from apex_mm.core import registry
from apex_mm.environments.market_making_env import CANCEL, REDUCE, MarketMakingEnv, Quote
from apex_mm.market.calibrate import arrival_rate
from apex_mm.risk.risk_engine import Limits

KIND = "mm.ppo_study"
TARGET_VOL = 0.8
PRESSURE_VAR = 0.18**2 / (1 - 0.72**2)  # simulator/market.py, stationary order-flow pressure
PPO_GRID = [{"learning_rate": lr, "ent_coef": e} for lr in (7e-4, 3e-4) for e in (0.0, 0.01)]
VALIDATION = range(31000, 31050)
METHODS = ("fixed", "skew", "as", "as-fee")


def simulator(fit: dict, maker_bps: float, taker_bps: float) -> dict:
    """Environment arguments that match a calibration run, in simulator ticks."""
    volatility = fit["volatility_per_sqrt_second"]["train"]
    tick = volatility / TARGET_VOL  # price units per simulator tick
    k = fit["intensity"]["k"] * tick
    price = fit["mean_price"]
    maker, taker = (bps * 1e-4 * price / tick for bps in (maker_bps, taker_bps))
    # Rounding the centre to whole ticks adds about 1/6 to the variance of one-second moves.
    sigma = math.sqrt(max(0.05, TARGET_VOL**2 - PRESSURE_VAR - 1 / 6))
    # Orders are 1-5 units, so depth sets how often one passes the first level (2 ticks).
    passes = arrival_rate(fit["intensity"], 2 * tick) / fit["intensity"]["touch"]
    depth = min(range(1, 6), key=lambda d: abs((5 - d) / 5 - passes))
    half = max(1, round(fit["median_spread"]["train"] / 2 / tick))
    rate = fit["intensity"]["orders"] / fit["train_seconds"]
    return {"maker_fee": maker, "taker_fee": taker, "k_per_tick": k, "price_units_per_tick": tick,
            "parameters": {"stable": [sigma, 0, half, depth, rate, 0]},
            "drawdown": max(40.0, 4 * (maker + taker))}


def make_env(sim: dict, latency_ms: float) -> MarketMakingEnv:
    agent = settings("agent")
    limits = Limits(**{**settings("risk"), "drawdown": sim["drawdown"]})
    return MarketMakingEnv(latency_ms=latency_ms, maker_fee=sim["maker_fee"],
                           taker_fee=sim["taker_fee"], regime="stable",
                           parameters=sim["parameters"], queue="persistent",
                           penalty=agent["penalty"], limits=limits)


class QuoteGrid(gym.Wrapper):
    """One-unit quotes at fee-aware distances, one or both sides, plus cancel and reduce."""

    def __init__(self, env: MarketMakingEnv):
        super().__init__(env)
        fee = env.maker_fee
        levels = sorted({1, 2, 4, *(max(1, math.ceil(x * fee) + 1) for x in (0.5, 1.0, 1.2))})
        sides = [*levels, None]
        self.actions = [CANCEL, REDUCE] + [Quote(b, a, 1) for b, a in
                                           itertools.product(sides, sides) if (b, a) != (None, None)]
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.scale = max(1.0, fee)

    def step(self, action):
        observation, reward, done, cut, info = self.env.step(self.actions[int(action)])
        return observation, reward / self.scale, done, cut, info


def grid(name: str, sim: dict) -> list[dict]:
    fee = sim["maker_fee"]
    if name in ("fixed", "skew"):
        wide = [1, math.ceil(0.5 * fee) + 1, math.ceil(fee) + 1, math.ceil(1.2 * fee) + 2]
        for i in range(1, 4):  # with small fees these coincide: keep four distinct candidates
            wide[i] = max(wide[i], wide[i - 1] + 1)
        return [{"half": float(h)} for h in wide]
    return [{"gamma": g, "kappa": kappa} for g in (0.02, 0.08)
            for kappa in (sim["k_per_tick"], 0.5 * sim["k_per_tick"])]


def _session(policy, env, seed: int) -> dict:
    observation, _ = env.reset(seed=seed)
    base, done = env.unwrapped, False
    while not done:
        observation, _, done, _, _ = env.step(policy(base, observation))
    return {"seed": seed, "pnl": base.account.equity(base.mid), "fees": base.account.fees,
            "units": sum(abs(f["signed"]) for f in base.fills if f["passive"]),
            "breaker": int(base.halted)}


def _classical_job(job) -> list[dict]:
    from apex_mm.baselines.policies import Classical

    name, params, sim, latency, seeds = job
    if name == "no-quotes":
        def act(env, observation):
            return CANCEL
    else:
        model = Classical(name, free=True, size=1, **params)

        def act(env, observation):
            return model.action(env)
    env = make_env(sim, latency)
    return [_session(act, env, seed) for seed in seeds]


def _ppo_job(job) -> dict:
    """Train one policy and score it on the given seeds."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    params, seed, steps, sim, latency, seeds = job
    torch.set_num_threads(1)
    config = settings("training")
    envs = make_vec_env(lambda: QuoteGrid(make_env(sim, latency)), n_envs=4, seed=seed)
    model = PPO("MlpPolicy", envs, seed=seed, device="cpu", n_steps=256, batch_size=128,
                n_epochs=config["epochs"], gamma=0.99,
                policy_kwargs={"net_arch": [config["width"]] * 2}, **params)
    model.learn(steps)
    envs.close()
    env = QuoteGrid(make_env(sim, latency))
    rows = [_session(lambda _, o: model.predict(o, deterministic=True)[0], env, s) for s in seeds]
    weights = b"".join(p.detach().numpy().tobytes() for p in model.policy.parameters())
    return {"rows": rows, "policy_sha256": hashlib.sha256(weights).hexdigest()}


def _mean(rows, key="pnl") -> float:
    return float(np.mean([r[key] for r in rows]))


def _stats(rows: list[dict]) -> dict:
    x = np.array([r["pnl"] for r in rows])
    return {"mean_pnl": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(len(x))),
            "mean_fees": _mean(rows, "fees"), "mean_units": _mean(rows, "units"),
            "breaker_rate": _mean(rows, "breaker")}


def _scenario(pool, sim, config) -> dict:
    import pandas as pd

    latency, steps = config["latency_ms"], config["steps"]
    valid, seeds = config["validation_seeds"], config["evaluation_seeds"]
    candidates = [(name, p) for name in METHODS for p in grid(name, sim)]
    tuned = pool.map(_classical_job, [(n, p, sim, latency, valid) for n, p in candidates])
    trained = pool.map(_ppo_job, [(p, config["tuning_seed"], steps, sim, latency, valid)
                                  for p in PPO_GRID])
    trials = [{"method": n, "params": p, "validation_pnl": _mean(rows)}
              for (n, p), rows in zip(candidates, tuned, strict=True)]
    trials += [{"method": "ppo", "params": p, "validation_pnl": _mean(r["rows"])}
               for p, r in zip(PPO_GRID, trained, strict=True)]
    chosen = {}
    for trial in trials:  # first candidate wins ties
        best = chosen.get(trial["method"])
        if best is None or trial["validation_pnl"] > best["validation_pnl"]:
            chosen[trial["method"]] = trial
    # The opponent is fixed on validation, before any evaluation seed is played.
    best = max(METHODS, key=lambda n: chosen[n]["validation_pnl"])
    blocks = [seeds[i::4] for i in range(4)]
    names = [*METHODS, "no-quotes"]
    parts = list(pool.map(_classical_job, [
        (n, chosen[n]["params"] if n in chosen else {}, sim, latency, b)
        for n in names for b in blocks]))
    rows = {n: sorted(itertools.chain(*parts[4 * i:4 * i + 4]), key=lambda r: r["seed"])
            for i, n in enumerate(names)}
    final = list(pool.map(_ppo_job, [(chosen["ppo"]["params"], s, steps, sim, latency, seeds)
                                     for s in config["training_seeds"]]))
    by_seed = [{"training_seed": s, "policy_sha256": r["policy_sha256"], **_stats(r["rows"])}
               for s, r in zip(config["training_seeds"], final, strict=True)]
    pnl = np.array([[r["pnl"] for r in f["rows"]] for f in final])  # training seed x session
    table = {n: _stats(r) for n, r in rows.items()}
    table["ppo"] = {"mean_pnl": float(pnl.mean()),
                    "se": float(pnl.mean(axis=1).std(ddof=1) / math.sqrt(len(pnl))),
                    "mean_units": float(np.mean([_mean(f["rows"], "units") for f in final])),
                    "mean_fees": float(np.mean([_mean(f["rows"], "fees") for f in final])),
                    "breaker_rate": float(np.mean([_mean(f["rows"], "breaker") for f in final]))}
    versus = {}
    rng = np.random.default_rng(0)
    for name in names:
        other = np.array([r["pnl"] for r in rows[name]])
        diff = pnl - other
        # Resample training seeds and sessions together: both are sources of luck.
        draws = [diff[np.ix_(rng.integers(0, len(diff), len(diff)),
                             rng.integers(0, diff.shape[1], diff.shape[1]))].mean()
                 for _ in range(4000)]
        plain = paired(pd.Series(pnl.mean(axis=0)), pd.Series(other))
        versus[name] = {"delta": float(diff.mean()), "lo": float(np.quantile(draws, 0.025)),
                        "hi": float(np.quantile(draws, 0.975)),
                        "sessions_only": {k: float(plain[k]) for k in ("lo", "hi")}}
    edge = versus[best]
    outcome = ("ppo better" if edge["lo"] > 0 else "ppo worse" if edge["hi"] < 0
               else "no significant difference")
    return {"simulator": sim, "trials": trials, "chosen": {k: v["params"] for k, v in chosen.items()},
            "table": table, "ppo_by_training_seed": by_seed, "ppo_minus": versus,
            "best_classical": best, "ppo_vs_best_classical": edge, "outcome": outcome}


def compute(config: dict, workers: int = 7) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        return {"label": "SYNTHETIC simulator sessions; P&L in simulator ticks per 64 s session",
                "scenarios": {name: _scenario(pool, sim, config)
                              for name, sim in config["scenarios"].items()}}


def run(db: Path, calibration_run: str, steps: int = 100_000, sessions: int = 200,
        training_seeds: int = 5, workers: int = 7) -> dict:
    from apex_mm.market.study import fee_rates, load_result, sha

    db = Path(db)
    if training_seeds < 5 or sessions < 200:
        raise ValueError("the comparison needs at least 5 training seeds and 200 sessions")
    calibration, fit = load_result(db, calibration_run, "market.calibrate")
    schedule = settings("costs")["default_crypto_schedule"]
    rates = fee_rates(schedule)
    config = {"calibration_run": calibration_run, "schedule": schedule, "steps": steps,
              "latency_ms": 250, "validation_seeds": list(VALIDATION),
              "evaluation_seeds": list(range(95000, 95000 + sessions)), "tuning_seed": 11,
              "training_seeds": [101 + i for i in range(training_seeds)],
              "scenarios": {schedule: simulator(fit, **rates),
                            "hypothetical_zero_fee": simulator(fit, 0.0, 0.0)}}
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "result.json"
    registry.start_run(db, KIND, config, calibration["snapshots"], [output], run_id)
    try:
        result = compute(config, workers)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        registry.finish_run(db, run_id, {"output_sha256": sha(result), "outcomes": {
            k: v["outcome"] for k, v in result["scenarios"].items()}})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, **result}


@registry.reproducer(KIND)
def _reproduce(db: Path, run: dict) -> dict:
    """Retrains every policy, so this takes as long as the study."""
    from apex_mm.market.study import sha

    if sha(compute(run["config"])) != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced study differs from the saved run")
    return {"metrics": run["metrics"]}
