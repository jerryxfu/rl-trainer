"""Fast tests: envs are valid and a tiny training run works end to end. Run: uv run pytest"""

import sys
from pathlib import Path

import gymnasium as gym
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import rl.envs  # noqa: F401  (registers custom envs)
from rl import eval as rl_eval
from rl.common import load_config, stats_path
from rl.train import train


def test_go_to_target_env():
    env = gym.make("GoToTarget-v0", render_mode="rgb_array")
    check_env(env.unwrapped)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert "distance" in info and isinstance(reward, float)
    assert env.render().shape[2] == 3


def test_config_overrides():
    cfg = load_config("configs/cartpole.yaml", ["total_timesteps=5e4", "algo_kwargs.gamma=0.95"])
    assert cfg["total_timesteps"] == 50_000 and isinstance(cfg["total_timesteps"], int)
    assert cfg["algo_kwargs"]["gamma"] == 0.95
    assert cfg["algo_kwargs"]["learning_rate"] == pytest.approx(3e-4)


@pytest.mark.parametrize("config", ["configs/cartpole.yaml", "configs/go_to_target.yaml"])
def test_tiny_training_run(config, tmp_path):
    cfg = load_config(
        config,
        [
            f"runs_dir={tmp_path}",
            "total_timesteps=2048",
            "eval_freq=1024",
            "eval_episodes=1",
            "progress_bar=false",
        ],
    )
    run_dir = train(cfg)
    assert (run_dir / "final_model.zip").exists()
    assert (run_dir / "best_model.zip").exists()
    assert (run_dir / "config.yaml").exists()


def test_each_model_keeps_its_own_normalization(tmp_path, monkeypatch, capsys):
    """best_model is saved mid-training, so its stats must be from that moment, not from the end."""
    overrides = [f"runs_dir={tmp_path}", "normalize=true", "total_timesteps=4096", "eval_freq=1024"]
    overrides += ["eval_episodes=1", "checkpoint_freq=2048", "progress_bar=false"]
    overrides += ["n_envs=1", "algo_kwargs.n_steps=512"]
    run_dir = train(load_config("configs/cartpole.yaml", overrides))

    models = ["best_model", "final_model", str(run_dir / "checkpoints" / "rl_model_2048_steps.zip")]
    counts = []
    for name in models:
        path = run_dir / f"{name}.zip" if "/" not in name else Path(name)
        counts.append(
            VecNormalize.load(str(stats_path(path)), DummyVecEnv([lambda: gym.make("CartPole-v1")]))
        )
        monkeypatch.setattr(sys, "argv", ["rl-eval", str(run_dir), "--model", name, "--episodes", "1"])
        rl_eval.main()
        assert "Mean return" in capsys.readouterr().out
    best, final, checkpoint = (c.obs_rms.count for c in counts)
    steps = PPO.load(run_dir / "best_model.zip").num_timesteps
    assert best == pytest.approx(steps, abs=2)
    assert checkpoint == pytest.approx(2048, abs=2)
    assert final == pytest.approx(4096, abs=2)
