"""Sanity-check an environment before training on it.

    uv run rl-check GoToTarget-v0
    uv run rl-check HalfCheetah-v5 --episodes 5

1. Runs Stable-Baselines3's env checker (catches wrong shapes, dtypes, bad reset/step signatures).
2. Plays random actions for a few episodes: the scores are the baseline your agent has to beat.
"""

import argparse

import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_checker import check_env

import rl.envs  # noqa: F401  (registers custom envs)


def main():
    p = argparse.ArgumentParser(description="Check an env and measure a random-action baseline.")
    p.add_argument("env", help="registered env id, e.g. GoToTarget-v0 or CartPole-v1")
    p.add_argument("--episodes", type=int, default=10)
    args = p.parse_args()

    env = gym.make(args.env)
    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")
    check_env(env.unwrapped, warn=True)
    print("Env checker: OK")

    returns, lengths = [], []
    for ep in range(args.episodes):
        env.reset(seed=ep)
        total, steps, done = 0.0, 0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            total += float(reward)
            steps += 1
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)
    print(
        f"Random policy: return {np.mean(returns):.2f} ± {np.std(returns):.2f}, "
        f"length {np.mean(lengths):.0f} (over {args.episodes} episodes)"
    )
    env.close()


if __name__ == "__main__":
    main()
