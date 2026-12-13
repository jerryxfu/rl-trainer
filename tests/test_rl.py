"""Fast tests: envs are valid and a tiny training run works end to end. Run: uv run pytest"""

import gymnasium as gym
import pytest
from stable_baselines3.common.env_checker import check_env

import rl.envs  # noqa: F401  (registers custom envs)
from rl.common import load_config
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
