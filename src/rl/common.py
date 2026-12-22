"""Shared helpers: configs, the algorithm registry, and environment creation."""

from __future__ import annotations

import re
from pathlib import Path

import stable_baselines3 as sb3
import yaml
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

import rl.envs  # noqa: F401  (registers the custom environments in rl/envs/)

ALGOS = {name: getattr(sb3, name) for name in ("PPO", "SAC", "TD3", "DQN", "A2C", "DDPG")}
try:  # optional: uv sync --extra contrib
    import sb3_contrib

    ALGOS |= {
        n: getattr(sb3_contrib, n) for n in ("RecurrentPPO", "TQC", "TRPO", "ARS", "MaskablePPO", "CrossQ")
    }
except ImportError:
    pass

DEFAULTS = {
    "env_kwargs": {},
    "n_envs": 1,
    "subproc": False,
    "normalize": False,
    "policy": "MlpPolicy",
    "seed": 0,
    "device": "auto",
    "algo_kwargs": {},
    "eval_freq": 10_000,
    "eval_episodes": 10,
    "checkpoint_freq": 100_000,
    "runs_dir": "runs",
}


def _numbers(value):
    """YAML reads '3e-4' as a string; turn number-like strings into numbers (recursively)."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    if isinstance(value, str):
        try:
            if any(c in value for c in ".eE"):
                f = float(value)
                return int(f) if f.is_integer() and "." not in value else f  # 5e4 -> 50000
            return int(value)
        except ValueError:
            return value
    return value


def load_config(path: str | Path, overrides: list[str] = ()) -> dict:
    """Load a YAML config and apply key=value overrides (dots for nesting: algo_kwargs.gamma=0.95)."""
    cfg = DEFAULTS | (yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"Expected key=value, got {item!r}")
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        target = cfg
        for p in parents:
            target = target.setdefault(p, {})
        target[leaf] = yaml.safe_load(value)
    return _numbers(cfg)


def get_algo(name: str):
    if name not in ALGOS:
        raise SystemExit(f"Unknown algo {name!r}. Available: {', '.join(ALGOS)}")
    return ALGOS[name]


def make_env(cfg: dict, n_envs: int | None = None, seed: int | None = None, render: bool = False) -> VecEnv:
    """Vectorized env from a config: n copies running in parallel, each wrapped in a Monitor."""
    kwargs = dict(cfg["env_kwargs"])
    if render:
        kwargs["render_mode"] = "rgb_array"
    n = n_envs or cfg["n_envs"]
    return make_vec_env(
        cfg["env"],
        n_envs=n,
        seed=cfg["seed"] if seed is None else seed,
        env_kwargs=kwargs,
        vec_env_cls=SubprocVecEnv if cfg["subproc"] and n > 1 else DummyVecEnv,
    )


def stats_path(model_path: Path) -> Path:
    """Where a model's normalization stats are: best_model.zip -> best_model_vecnormalize.pkl.

    Checkpoints use the names SB3 gives them: rl_model_5000_steps.zip -> rl_model_vecnormalize_5000_steps.pkl
    """
    name = model_path.name.removesuffix(".zip")
    m = re.fullmatch(r"(.+)_(\d+_steps)", name)
    return model_path.with_name(f"{m[1]}_vecnormalize_{m[2]}.pkl" if m else f"{name}_vecnormalize.pkl")


def load_normalization(model_path: Path, env: VecEnv) -> VecEnv:
    """Wrap an eval env with the observation stats this model was saved with (for normalize: true)."""
    stats = stats_path(model_path)
    if not stats.exists():
        raise SystemExit(f"{model_path.name} was trained with normalize: true, but {stats} is missing")
    env = VecNormalize.load(str(stats), env)
    env.training = False  # freeze the stats
    env.norm_reward = False  # report real rewards
    return env
