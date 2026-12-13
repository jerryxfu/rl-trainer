"""Example environment: a holonomic (swerve-like) robot drives to a target and stops on it.

A deliberately small, readable env to copy when making your own. The four things every env defines:

1. observation_space: what the agent sees (here: where the target is, its own velocity and position)
2. action_space:      what it can do (here: a velocity command, like joystick x/y)
3. reset():           start a new episode
4. step(action):      apply the action, advance time, return (obs, reward, terminated, truncated, info)

The reward is where the behavior comes from: change it and you change what the robot learns.
"""

from __future__ import annotations

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class GoToTargetEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str | None = None,
        field_size: tuple[float, float] = (16.5, 8.1),  # meters, about an FRC field
        max_speed: float = 4.0,  # m/s
        max_accel: float = 8.0,  # m/s^2, so velocity can't change instantly
        dt: float = 0.05,  # seconds per step (20 Hz)
        goal_radius: float = 0.15,  # m
    ):
        self.field = np.array(field_size, dtype=np.float32)
        self.max_speed, self.max_accel, self.dt, self.goal_radius = max_speed, max_accel, dt, goal_radius
        self.render_mode = render_mode

        # Actions: desired (vx, vy) in [-1, 1], scaled by max_speed. [-1, 1] actions learn best.
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # Observations: target offset (2), velocity (2), position (2), all scaled to roughly [-1, 1].
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)

    def _obs(self) -> np.ndarray:
        return np.concatenate(
            [
                (self.target - self.pos) / self.field,
                self.vel / self.max_speed,
                self.pos / self.field * 2 - 1,
            ]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)  # seeds self.np_random: always use it for randomness
        margin = 0.5
        self.pos = self.np_random.uniform(margin, self.field - margin).astype(np.float32)
        self.target = self.np_random.uniform(margin, self.field - margin).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.prev_dist = float(np.linalg.norm(self.target - self.pos))
        return self._obs(), {}

    def step(self, action):
        # Physics: accelerate toward the commanded velocity, limited by max_accel.
        cmd = np.clip(action, -1, 1) * self.max_speed
        dv = np.clip(cmd - self.vel, -self.max_accel * self.dt, self.max_accel * self.dt)
        self.vel = (self.vel + dv).astype(np.float32)
        new_pos = self.pos + self.vel * self.dt
        hit_wall = bool(np.any(new_pos < 0) or np.any(new_pos > self.field))
        self.pos = np.clip(new_pos, 0, self.field).astype(np.float32)
        if hit_wall:
            self.vel[:] = 0

        dist = float(np.linalg.norm(self.target - self.pos))
        speed = float(np.linalg.norm(self.vel))
        reached = dist < self.goal_radius and speed < 0.5

        # Reward: progress toward the target, a cost per step (be fast), penalties, a bonus for arriving.
        reward = (self.prev_dist - dist) * 1.0
        reward -= 0.01
        reward -= 0.5 if hit_wall else 0.0
        reward += 10.0 if reached else 0.0
        self.prev_dist = dist

        terminated = reached  # the task ended (success here; could also be failure)
        truncated = False  # the time limit is added by max_episode_steps in envs/__init__.py
        info = {"distance": dist, "is_success": reached}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        ppm = 40  # pixels per meter
        w, h = (self.field * ppm).astype(int)
        img = np.full((h, w, 3), (30, 30, 30), np.uint8)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (200, 200, 200), 2)

        def px(p):  # field coords (y up) -> image coords (y down)
            return int(p[0] * ppm), int(h - p[1] * ppm)

        cv2.circle(img, px(self.target), int(self.goal_radius * ppm) + 4, (0, 200, 0), -1)
        size = int(0.8 * ppm / 2)  # ~0.8 m robot
        cx, cy = px(self.pos)
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), (60, 60, 230), -1)
        tip = px(self.pos + self.vel * 0.5)
        cv2.arrowedLine(img, (cx, cy), tip, (255, 255, 255), 2)
        return img
