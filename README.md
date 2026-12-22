# rl-trainer

Template for reinforcement learning projects. Copy it, write an environment, pick an algorithm in a config, train, and watch the result.

Built on [Gymnasium](https://gymnasium.farama.org) (environments) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io) (reliable PPO, SAC, DQN, ...), plus MuJoCo for physics simulation.

## Setup

Install [uv](https://docs.astral.sh/uv/) once, then in the repo:

```bash
uv sync                      # core
uv sync --all-extras         # + sb3-contrib algorithms (RecurrentPPO, TQC, TRPO, MaskablePPO, ...)
```

`uv.lock` pins every package version, so every machine gets the same environment. PyTorch comes from the CUDA index on Linux/Windows and the regular build on macOS (`[tool.uv.sources]` in `pyproject.toml`). CUDA 13 builds need NVIDIA driver 580 or newer. With an older one, change the index URL to `.../whl/cu126` and run `uv lock`.

Check that everything works (about 10 seconds):

```bash
uv run rl-train configs/cartpole.yaml
uv run rl-eval runs/cartpole_<date-time> --show
```

## How RL works here

There is no dataset. The agent learns by acting in an **environment** and getting **rewards**:

```
        ┌──────── action ────────┐
        │                        ▼
     policy                 environment      ← you write this (src/rl/envs/)
  (neural net)                   │
        ▲                        │
        └─ observation, reward ──┘
```

Training repeats: collect experience with the current policy, then update the policy so actions that led to more reward become more likely. Your job is mostly the environment and its reward. The algorithm is a line in the config.

## Workflow

**1. Write an environment.** Copy `src/rl/envs/go_to_target.py` (a swerve-like robot that drives to a target and stops; it's commented to be a template). Register it in `src/rl/envs/__init__.py`.

**2. Check it**, and get the random-action baseline your agent has to beat:
```bash
uv run rl-check MyEnv-v0
```

**3. Write a config.** Copy `configs/go_to_target.yaml` and change `env`, `env_kwargs`, and the algorithm settings.

**4. Train:**
```bash
uv run rl-train configs/my_env.yaml
uv run rl-train configs/my_env.yaml total_timesteps=2e6 algo_kwargs.learning_rate=1e-4   # overrides
```
Each run gets `runs/<name>_<date-time>/` with the config used, `best_model.zip`, `final_model.zip`, checkpoints, and TensorBoard logs. Ctrl+C stops early and still saves.

**5. Watch the curves** (`rollout/ep_rew_mean` going up is what you want):
```bash
uv run tensorboard --logdir runs
```

**6. Evaluate:**
```bash
uv run rl-eval runs/my_env_<date-time>                 # mean return (+ success rate if the env reports it)
uv run rl-eval runs/my_env_<date-time> --show          # watch live
uv run rl-eval runs/my_env_<date-time> --record        # save video.mp4
```

## Included configs

| config               | env              | algo | time on a laptop | what it shows |
|----------------------|------------------|------|------------------|---------------|
| `cartpole.yaml`      | CartPole-v1      | PPO  | ~10 s            | the setup works (max score 500) |
| `go_to_target.yaml`  | GoToTarget-v0    | PPO  | ~20 s            | custom env, 100% success |
| `half_cheetah.yaml`  | HalfCheetah-v5   | SAC  | hours            | MuJoCo continuous control (a real robot benchmark) |

Other built-in envs to try: `LunarLander-v3` (needs `gymnasium[box2d]`), `Pendulum-v1`, `Ant-v5`, `Humanoid-v5`, `Walker2d-v5`.

## Picking an algorithm

- **PPO**: the default. Stable, works with any action type, uses many parallel envs (`n_envs`). Start here.
- **SAC**: continuous actions (motors, velocities) when env steps are expensive. Learns more from each step. Use the GPU (`device: auto`).
- **DQN**: discrete actions only (left/right/shoot). Mostly for games.
- **RecurrentPPO** (contrib): when the agent needs memory of past observations.
- **MaskablePPO** (contrib): when some actions are invalid in some states.

## Tips (RL is finicky)

- **Reward design is most of the work.** Agents exploit any loophole. Watch videos of what they actually do, not just the score.
- **Keep observations and actions scaled to about [-1, 1].** If you can't, set `normalize: true` in the config. Each saved model then has its own `*_vecnormalize.pkl` next to it: keep the two together, the model doesn't work without it.
- **Run several seeds** (`seed=1`, `seed=2`, ...) before trusting a result. One lucky run means nothing.
- **Start with the easiest version** of your task (no obstacles, short distances) and make it harder once that works.
- **Small networks train faster on CPU.** Use `device: cpu` for PPO with MLPs. The GPU helps for SAC, image observations, or big networks.
- If one env step is slow, set `subproc: true` to run the envs in separate processes.

## When you outgrow this

- **GPU-parallel simulators** run thousands of envs at once: [MuJoCo Playground](https://playground.mujoco.org) (JAX), [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) (NVIDIA, for the 4090 machine).
- **Readable single-file implementations** to learn the algorithms: [CleanRL](https://github.com/vwxyzjn/cleanrl).
- **Tuned hyperparameters** for many envs: [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo).

## Files

```
configs/              one YAML per experiment
src/rl/
  envs/__init__.py    register custom envs here
  envs/go_to_target.py  example env (copy this)
  train.py            rl-train   config -> trained agent in runs/
  eval.py             rl-eval    score / watch / record a trained agent
  check.py            rl-check   env checker + random baseline
  common.py           config loading, algorithm registry, env creation
tests/                uv run pytest
```

Lint and format: `uv run ruff check . && uv run ruff format .`
