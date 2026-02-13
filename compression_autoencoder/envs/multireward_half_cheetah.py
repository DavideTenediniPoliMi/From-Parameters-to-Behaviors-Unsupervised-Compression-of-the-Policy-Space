from typing import Any

import gymnasium as gym
import numpy as np

from compression_autoencoder.envs.multireward_wrapper import MultiRewardWrapper


class MultiRewardHalfCheetahWrapper(MultiRewardWrapper):
    """Computes multiple rewards for HalfCheetah-v5."""

    def __init__(self, env: gym.Env, reward_type: str = "standard") -> None:
        super().__init__(env, reward_type)

        self._prev_n_rot = 0

    @property
    def reward_keys(self) -> set[str]:
        return {
            "forward_2",
            "backward_2",
            "jump_05",
            "joint_vel_35",
            "frontflip",
            "backflip",
        }

    def _calculate_rewards(
        self, obs, reward, terminated, truncated, info, action
    ) -> dict[str, float]:
        z_pos = obs[0]
        y_rot = obs[1]
        x_vel = obs[8]
        joint_vels = obs[10:]

        n_rot = int(y_rot / (2 * np.pi))

        rewards = {
            "forward_2": 1.0 if x_vel > 2.0 else 0.0,
            "backward_2": 1.0 if x_vel < -2.0 else 0.0,
            "jump_05": 1.0 if z_pos > 0.5 else 0.0,
            "joint_vel_35": 1.0 if np.sum(joint_vels) > 35.0 else 0.0,
            "frontflip": 1.0 if n_rot - self._prev_n_rot > 0 else 0.0,
            "backflip": 1.0 if n_rot - self._prev_n_rot < 0 else 0.0,
        }

        self._prev_n_rot = n_rot
        return rewards

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self._prev_n_rot = 0
        return super().reset(seed=seed, options=options)
