from typing import Any

import gymnasium as gym
import numpy as np

from compression_autoencoder.envs.multireward_wrapper import MultiRewardWrapper


class MultiRewardReacherWrapper(MultiRewardWrapper):
    """
    Computes multiple rewards for Reacher-v5.
    """

    def __init__(self, env: gym.Env, reward_type: str = "standard"):
        super().__init__(env, reward_type)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float64
        )

    @property
    def reward_keys(self) -> set[str]:
        return {"speed", "rot_ccw", "rot_cw", "radial_speed"}

    def _calculate_rewards(
        self, obs, reward, terminated, truncated, info, action
    ) -> dict[str, float]:
        # Get relevant physics state from the environment
        fingertip_pos = self.unwrapped.get_body_com("fingertip")[:2]
        fingertip_vel = self.unwrapped.data.body("fingertip").cvel[
            3:5
        ]  # XY linear velocity
        fingertip_speed = np.linalg.norm(fingertip_vel)

        rewards = {}

        # 1. Fingertip Speed
        rewards["speed"] = 1.0 if fingertip_speed > 6 else 0.0

        # 2. Rotational Direction
        tangential_velocity = np.cross(fingertip_pos, fingertip_vel)
        rewards["rot_ccw"] = 1.0 if tangential_velocity > 1 else 0.0
        rewards["rot_cw"] = 1.0 if -tangential_velocity > 1 else 0.0

        # 3. Fast Extension & Retraction
        pos_norm = np.linalg.norm(fingertip_pos) + 1e-8
        unit_pos_vec = fingertip_pos / pos_norm
        rewards["radial_speed"] = (
            1.0 if abs(np.dot(fingertip_vel, unit_pos_vec)) > 3 else 0.0
        )

        return rewards

    def _modify_observation(self, obs: np.ndarray) -> np.ndarray:
        """Helper function to strip target info from the observation."""
        # Original obs: [cos, sin, target_pos, qvel, to_target_vec]
        return np.concatenate([obs[:4], obs[6:8]])

    def step(self, action: np.ndarray):
        """
        Overrides the parent step method to modify the observation.
        """
        original_obs, main_reward, term, trunc, info = super().step(action)

        modified_obs = self._modify_observation(original_obs)
        return modified_obs, main_reward, term, trunc, info

    def reset(self, **kwargs) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Overrides the parent reset method to modify the initial observation.
        """
        original_obs, info = super().reset(**kwargs)

        modified_obs = self._modify_observation(original_obs)
        return modified_obs, info
