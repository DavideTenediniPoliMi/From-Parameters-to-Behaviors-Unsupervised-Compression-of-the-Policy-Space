import sys
from collections.abc import Callable

import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise

sys.path.insert(0, ".")
from compression_autoencoder.autoencoders.rl_autoencoder import (
    RLAutoencoder,
)
from compression_autoencoder.envs.multireward_mountaincar import (
    MultiRewardMountainCarWrapper,
)
from compression_autoencoder.optim.sb3_utils import LatentCodeCallback, LatentTD3Policy
from compression_autoencoder.policies.policy import Policy

# Parallel environments
vec_env = make_vec_env(
    "MountainCarContinuous-v0",
    n_envs=8,
    wrapper_class=MultiRewardMountainCarWrapper,
    wrapper_kwargs={"reward_type": "height"},
)
eval_env = make_vec_env(
    "MountainCarContinuous-v0",
    n_envs=8,
    wrapper_class=MultiRewardMountainCarWrapper,
    wrapper_kwargs={"reward_type": "height"},
)

num_seeds = 1

device = "cuda:0"

USE_BIAS_IN_POLICY = True
sample_policy = Policy(
    layer_shapes=[(2, 32, True), (32, 32, True), (32, 1, True)],
    activation_func="elu",
    last_activation_func="tanh",
    learning_rate=1e-4,
    loss_func="mse",
)

USE_BIAS_IN_AUT = True
loss_f = "mse"
activation = "elu"
latent_dim = 2
input_dim, _ = sample_policy.count_params()
encoder_layers_shapes = [
    (input_dim, 32, USE_BIAS_IN_AUT),
    (32, 16, USE_BIAS_IN_AUT),
    (16, latent_dim, USE_BIAS_IN_AUT),
]
decoder_layers_shapes = [
    (latent_dim, 16, USE_BIAS_IN_AUT),
    (16, 32, USE_BIAS_IN_AUT),
    (32, input_dim, USE_BIAS_IN_AUT),
]
learning_rate = 0.01

ae = RLAutoencoder(
    sample_policy,
    latent_dim,
    encoder_layers_shapes,
    decoder_layers_shapes,
    activation,
    loss_f,
    learning_rate,
    device=device,
)
ae.load("results/big/32_16_2.pth")


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """Linear learning rate schedule.
    :param initial_value: Initial learning rate.
    :return: Schedule that computes current learning rate depending on remaining progress
    """

    def func(progress_remaining: float) -> float:
        """Progress will decrease from 1 (beginning) to 0.
        :param progress_remaining: Current progress status (in [0, 1])
        :return: Current learning rate
        """
        return progress_remaining * initial_value

    return func


for i in range(num_seeds):
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"./temp/seed_{i}",
        log_path=f"./temp/seed_{i}",
        eval_freq=1000,
        deterministic=True,
        render=False,
        n_eval_episodes=8,
    )
    code_callback = LatentCodeCallback(log_path=f"./temp/seed_{i}")
    model = TD3(
        LatentTD3Policy,
        vec_env,
        verbose=1,
        action_noise=OrnsteinUhlenbeckActionNoise(
            mean=np.zeros(1), sigma=np.array([0.9])
        ),  # 0.5
        gamma=0.9999,
        policy_kwargs={
            "ae": ae,
            "latent_dim": latent_dim,
            "sample_policy": sample_policy,
            "device": device,
        },
        # learning_rate=4e-4,  # orignal 1e-3
        learning_rate=1e-3,  # orignal 1e-3
        tau=0.002,  # original 0.005
        device=device,
    )
    model.learn(
        total_timesteps=300_000,
        progress_bar=True,
        callback=[eval_callback, code_callback],
    )
    model.save(f"td3_mountaincar_continuous_standard_seed_{i}")

# good were 0.5(4) noise, 5(4)e-4 lr, 0.001(2) tau

# try a different latent (smaller policy, bigger space 5)
# try other losses
