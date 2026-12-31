import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from apex_mm.config import settings
from apex_mm.training.evaluate import PROFILES, environment


class SessionLogger(BaseCallback):
    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                for key in (
                    "equity",
                    "fees",
                    "rejects",
                    "breaker",
                    "max_drawdown",
                    "peak_inventory",
                    "fill_rate",
                ):
                    self.logger.record_mean(f"session/{key}", info[key])
        return True


def train(out: Path, seed: int, overrides=None, resume=None, algorithm="ppo", parallel=False):
    cfg = settings("training")
    torch.set_num_threads(1)
    overrides = overrides or {}
    out.mkdir(parents=True, exist_ok=False)
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    cls = PPO if algorithm == "ppo" else DQN
    manifest = {
        "seed": seed,
        "training": cfg,
        "market": settings(PROFILES[overrides.get("profile", "realistic")]),
        "risk": settings("risk"),
        "agent": settings("agent") | overrides,
        "device": device,
        "resume": str(resume or ""),
        "algorithm": algorithm,
    }
    (out / "config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model = cls.load(resume, device=device) if resume else None
    completed = model.num_timesteps if model is not None else 0
    for stage, regime in enumerate(("stable", "mixed")):
        target = (stage + 1) * cfg["stage_steps"]
        remaining = target - completed
        if completed >= 2 * cfg["stage_steps"] and stage == 1:
            remaining = cfg["stage_steps"]
        if remaining <= 0:
            continue
        directory = out / regime
        directory.mkdir()
        envs = make_vec_env(
            lambda regime=regime: environment(regime=regime, **overrides),
            n_envs=cfg["n_envs"],
            seed=seed + 1000 * stage,
            vec_env_cls=SubprocVecEnv if parallel else DummyVecEnv,
        )
        validation = make_vec_env(
            lambda regime=regime: environment(regime=regime, **overrides), seed=30000 + stage
        )
        try:
            if model is None:
                if not resume:
                    common = {
                        "env": envs,
                        "device": device,
                        "seed": seed,
                        "learning_rate": cfg["learning_rate"],
                        "batch_size": cfg["batch"],
                        "policy_kwargs": {
                            "net_arch": [cfg["width"]] * 2,
                            "activation_fn": torch.nn.ReLU,
                        },
                    }
                    if algorithm == "ppo":
                        model = PPO(
                            "MlpPolicy", n_steps=cfg["rollout"], n_epochs=cfg["epochs"], **common
                        )
                    else:
                        model = DQN("MlpPolicy", buffer_size=25000, learning_starts=256, **common)
            else:
                model.set_env(envs)
            model.set_logger(configure(str(directory), ["csv", "tensorboard"]))
            freq = max(1, cfg["stage_steps"] // (2 * cfg["n_envs"]))
            callbacks = [
                SessionLogger(),
                CheckpointCallback(freq, str(directory / "checkpoints")),
                EvalCallback(
                    validation,
                    eval_freq=freq,
                    n_eval_episodes=4,
                    deterministic=True,
                    log_path=str(directory),
                    verbose=0,
                ),
            ]
            model.learn(remaining, callback=callbacks, reset_num_timesteps=False)
            completed = model.num_timesteps
            model.save(directory / "policy")
        finally:
            envs.close()
            validation.close()
    model.save(out / "policy")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=settings("training")["seed"])
    p.add_argument("--resume", type=Path)
    p.add_argument("--algorithm", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--parallel", action="store_true")
    args = p.parse_args()
    train(args.out, args.seed, resume=args.resume, algorithm=args.algorithm, parallel=args.parallel)
