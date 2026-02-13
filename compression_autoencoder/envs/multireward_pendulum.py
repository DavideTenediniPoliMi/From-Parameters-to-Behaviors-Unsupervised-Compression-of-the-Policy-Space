from typing import Any

import gymnasium as gym
import numpy as np

from compression_autoencoder.envs.multireward_wrapper import MultiRewardWrapper


class MultiRewardPendulumWrapper(MultiRewardWrapper):
    """Computes multiple rewards for Pendulum-v1."""

    def __init__(self, env: gym.Env, reward_type: str = "standard") -> None:
        super().__init__(env, reward_type)
        self.observation_space = gym.spaces.Box(
            low=np.array([-np.pi, -8.0]), high=np.array([np.pi, 8.0]), dtype=np.float64
        )
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0]), high=np.array([1.0]), dtype=np.float64
        )

        self._cum_rot = 0.0
        self._prev_theta = 0.0
        self._prev_n_rot = 0

    @property
    def reward_keys(self) -> set[str]:
        return {"down", "energy", "rot_cw", "rot_ccw"}

    def _calculate_rewards(
        self, obs, reward, terminated, truncated, info, action
    ) -> dict[str, float]:
        theta = np.arctan2(obs[1], obs[0])
        theta_dot = obs[2]

        delta_theta = self._compute_delta_theta(theta)
        self._cum_rot += delta_theta
        n_rot = int(self._cum_rot / (2 * np.pi))

        rewards = {
            "down": 1.0 if abs(theta) > (3 * np.pi / 5) else 0.0,
            "energy": abs(theta_dot * action),
            "rot_cw": 1.0 if n_rot - self._prev_n_rot > 0 else 0.0,
            "rot_ccw": 1.0 if n_rot - self._prev_n_rot < 0 else 0.0,
        }

        self._prev_theta = theta
        self._prev_n_rot = n_rot
        return rewards

    def _modify_observation(self, obs: np.ndarray) -> np.ndarray:
        """Helper function to strip target info from the observation."""
        # Original obs: [cos, sin, vel]
        theta = np.arctan2(obs[1], obs[0])
        return np.array([theta, obs[2]], dtype=np.float64)

    def _compute_delta_theta(self, theta: float) -> float:
        """Compute change in angle, accounting for wrapping at ±π."""
        delta_theta = (theta - self._prev_theta + np.pi) % (2 * np.pi) - np.pi
        return delta_theta

    def step(self, action: np.ndarray):
        """
        Overrides the parent step method to modify the observation and scale action.
        """
        action *= 2.0  # Scale action from [-1, 1] to [-2, 2]
        original_obs, main_reward, term, trunc, info = super().step(action)

        modified_obs = self._modify_observation(original_obs)
        return modified_obs, main_reward, term, trunc, info

    def reset(self, **kwargs) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Overrides the parent reset method to modify the initial observation.
        """
        original_obs, info = super().reset(**kwargs)

        modified_obs = self._modify_observation(original_obs)
        self._cum_rot = 0.0
        self._prev_theta = modified_obs[0]
        self._prev_n_rot = 0
        return modified_obs, info
