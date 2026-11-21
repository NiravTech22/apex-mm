from stable_baselines3 import PPO

from apex_mm.training.evaluate import environment


def test_ppo_save_reload(tmp_path):
    e = environment(steps=8)
    p = PPO("MlpPolicy", e, n_steps=8, batch_size=8, n_epochs=1, device="cpu", seed=13)
    p.learn(16)
    p.save(tmp_path / "policy")
    q = PPO.load(tmp_path / "policy")
    obs, _ = e.reset(seed=42)
    for _ in range(e.steps):
        a, _ = q.predict(obs, deterministic=True)
        assert a == p.predict(obs, deterministic=True)[0]
        obs, *_ = e.step(a)
