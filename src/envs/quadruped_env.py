"""Quadruped environment wrapper.

Wrap your simulator (MuJoCo / PyBullet / Isaac Gym / ...) in the standard
Gymnasium API so the rest of the code does not depend on the simulator.
"""
import gymnasium as gym
import numpy as np


class QuadrupedEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, robot="go1", max_episode_steps=1000, render_mode=None):
        super().__init__()
        self.robot = robot
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self.step_count = 0

        # TODO: load the robot model in your simulator
        # TODO: define observation and action spaces correctly
        obs_dim, act_dim = 48, 12  # placeholder sizes (12 joints for a typical quadruped)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (act_dim,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        # TODO: reset robot pose in simulator
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, {}

    def step(self, action):
        self.step_count += 1
        # TODO: apply action, step the simulator, read new state
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        reward = self._compute_reward()
        terminated = False                      # e.g. robot has fallen
        truncated = self.step_count >= self.max_episode_steps
        return obs, reward, terminated, truncated, {}

    def _compute_reward(self):
        # TODO: design your reward, e.g.
        # forward_velocity - energy_penalty - orientation_penalty + alive_bonus
        return 0.0

    def render(self):
        # TODO: return an RGB frame (for video recording) or show a viewer
        pass

    def close(self):
        pass
