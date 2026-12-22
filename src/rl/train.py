"""Train an agent from a config file.

    uv run rl-train configs/cartpole.yaml
    uv run rl-train configs/go_to_target.yaml total_timesteps=50000 algo_kwargs.learning_rate=1e-3

Each run gets its own folder, runs/<name>_<date-time>/, containing:
    config.yaml        the exact config used (re-run or compare later)
    best_model.zip     best policy according to the periodic evaluations
    final_model.zip    policy at the end of training
    *_vecnormalize.pkl observation normalization stats of each model (only if normalize: true)
    tb/                TensorBoard logs:  uv run tensorboard --logdir runs
"""

import argparse
import time
from pathlib import Path

import yaml
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import VecNormalize

from rl.common import get_algo, load_config, make_env, stats_path


class SaveStatsOnBest(BaseCallback):
    """Save the normalization stats with each new best model. The stats keep changing during training,
    and a policy only works with the ones it was saved with."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        self.model.get_vec_normalize_env().save(str(self.path))
        return True


def train(cfg: dict) -> Path:
    run_dir = Path(cfg["runs_dir"]) / f"{cfg.get('name', cfg['env'])}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    env = make_env(cfg)
    eval_env = make_env(cfg, n_envs=1, seed=cfg["seed"] + 1000)
    if cfg["normalize"]:
        # Rescales observations (and rewards) to ~zero mean, unit variance. Helps a lot on MuJoCo-style tasks.
        env = VecNormalize(env, gamma=cfg["algo_kwargs"].get("gamma", 0.99))
        eval_env = VecNormalize(eval_env, training=False, norm_reward=False)

    algo = get_algo(cfg["algo"])
    model = algo(
        cfg["policy"],
        env,
        seed=cfg["seed"],
        device=cfg["device"],
        tensorboard_log=str(run_dir / "tb"),
        verbose=1,
        **cfg["algo_kwargs"],
    )

    n = cfg["n_envs"]  # callback frequencies count vectorized steps, so divide by the number of envs
    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(run_dir),
            callback_on_new_best=SaveStatsOnBest(stats_path(run_dir / "best_model.zip"))
            if cfg["normalize"]
            else None,
            log_path=str(run_dir / "eval"),
            eval_freq=max(cfg["eval_freq"] // n, 1),
            n_eval_episodes=cfg["eval_episodes"],
            deterministic=True,
        ),
        CheckpointCallback(
            save_freq=max(cfg["checkpoint_freq"] // n, 1),
            save_path=str(run_dir / "checkpoints"),
            save_vecnormalize=True,
        ),
    ]

    print(f"Run folder: {run_dir}\nAlgo: {cfg['algo']}  env: {cfg['env']}  envs: {n}  device: {model.device}")
    try:
        model.learn(cfg["total_timesteps"], callback=callbacks, progress_bar=cfg.get("progress_bar", True))
    except KeyboardInterrupt:
        print("\nStopped early; saving what we have.")
    model.save(run_dir / "final_model")
    if cfg["normalize"]:
        env.save(str(stats_path(run_dir / "final_model.zip")))
    env.close()
    eval_env.close()
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Train an RL agent from a YAML config.")
    parser.add_argument("config", help="e.g. configs/cartpole.yaml")
    parser.add_argument("overrides", nargs="*", help="key=value overrides, dots for nesting")
    args = parser.parse_args()

    run_dir = train(load_config(args.config, args.overrides))
    print(f"\nDone. Watch it:   uv run rl-eval {run_dir} --show")
    print("Curves:          uv run tensorboard --logdir runs")


if __name__ == "__main__":
    main()
