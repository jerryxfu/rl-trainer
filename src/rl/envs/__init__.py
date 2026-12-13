"""Custom environments. Register each one here so configs can use it by name.

To add an env: copy go_to_target.py, edit it, add a register() call below,
then check it with: uv run rl-check MyEnv-v0
"""

from gymnasium.envs.registration import register

register(
    id="GoToTarget-v0",
    entry_point="rl.envs.go_to_target:GoToTargetEnv",
    max_episode_steps=300,  # 15 s at 20 Hz; the episode is cut off ("truncated") after this
)
