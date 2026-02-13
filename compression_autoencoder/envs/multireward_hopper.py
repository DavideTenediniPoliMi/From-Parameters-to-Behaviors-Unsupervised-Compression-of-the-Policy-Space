from compression_autoencoder.envs.multireward_wrapper import MultiRewardWrapper


class MultiRewardHopperWrapper(MultiRewardWrapper):
    """Computes multiple rewards for Hopper-v5."""

    @property
    def reward_keys(self) -> set[str]:
        return {
            "forward_1",
            "backward_1",
            "jump_13",
            "stand_still",
        }

    def _calculate_rewards(
        self, obs, reward, terminated, truncated, info, action
    ) -> dict[str, float]:
        x_velocity = info.get("x_velocity", 0.0)
        z_position = obs[0]

        return {
            "forward_1": 1.0 if x_velocity > 1.0 else 0.0,
            "backward_1": 1.0 if x_velocity < -1.0 else 0.0,
            "jump_13": 1.0 if z_position > 1.3 else 0.0,
            "stand_still": 1.0 if abs(x_velocity) < 0.05 else 0.0,
        }
