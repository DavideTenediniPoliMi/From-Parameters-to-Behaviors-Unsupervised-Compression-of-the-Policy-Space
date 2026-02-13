import gymnasium
import torch

from compression_autoencoder.envs.multireward_half_cheetah import (
    MultiRewardHalfCheetahWrapper,
)
from compression_autoencoder.envs.multireward_hopper import MultiRewardHopperWrapper
from compression_autoencoder.envs.multireward_mountaincar import (
    MultiRewardMountainCarWrapper,
)
from compression_autoencoder.envs.multireward_pendulum import MultiRewardPendulumWrapper
from compression_autoencoder.envs.multireward_reacher import MultiRewardReacherWrapper
from compression_autoencoder.utils.custom_layers import (
    MinMaxScaler,
    StandardScalerFromUniform,
)

OBS_BOUNDS = {
    "lb": {
        "MountainCarContinuous-v0": [-1.2, -0.07],
        "Reacher-v5": [-1, -1, -1, -1, -5, -5],
        "HalfCheetah-v5": [0, -torch.pi, -0.52, -0.785, -0.4, -1, -1.2, -0.5]
        + ([-5.0] * 9),
        "Pendulum-v1": [-torch.pi, -8.0],
        "Hopper-v5": [0.7, -0.2, -2.7, -2.7, -0.8, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
    },
    "ub": {
        "MountainCarContinuous-v0": [0.6, 0.07],
        "Reacher-v5": [1, 1, 1, 1, 5, 5],
        "HalfCheetah-v5": [1.5, torch.pi, 1.05, 0.785, 0.785, 0.7, 0.87, 0.5]
        + ([5.0] * 9),
        "Pendulum-v1": [torch.pi, 8.0],
        "Hopper-v5": [1.5, 0.2, 0.0, 0.0, 0.8, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
    },
}

ENV_TAG = {
    "MountainCarContinuous-v0": "MC",
    "Reacher-v5": "RC",
    "HalfCheetah-v5": "HC",
    "Pendulum-v1": "PD",
    "Hopper-v5": "HP",
}

INPUT_SCALERS = {
    "MountainCarContinuous-v0": StandardScalerFromUniform(
        lb=torch.tensor(
            OBS_BOUNDS["lb"]["MountainCarContinuous-v0"], dtype=torch.float32
        ),
        ub=torch.tensor(
            OBS_BOUNDS["ub"]["MountainCarContinuous-v0"], dtype=torch.float32
        ),
    ),
    "Pendulum-v1": StandardScalerFromUniform(
        lb=torch.tensor(OBS_BOUNDS["lb"]["Pendulum-v1"], dtype=torch.float32),
        ub=torch.tensor(OBS_BOUNDS["ub"]["Pendulum-v1"], dtype=torch.float32),
    ),
    "AutoencoderMountainCarContinuous-v0": StandardScalerFromUniform(
        lb=torch.tensor([-2.5], dtype=torch.float32),
        ub=torch.tensor([2.5], dtype=torch.float32),
    ),
    "AutoencoderReacher-v5": StandardScalerFromUniform(
        lb=torch.tensor([-2.5], dtype=torch.float32),
        ub=torch.tensor([2.5], dtype=torch.float32),
    ),
    "AutoencoderHalfCheetah-v5": StandardScalerFromUniform(
        lb=torch.tensor([-2.5], dtype=torch.float32),
        ub=torch.tensor([2.5], dtype=torch.float32),
    ),
    "AutoencoderPendulum-v1": StandardScalerFromUniform(
        lb=torch.tensor([-2.5], dtype=torch.float32),
        ub=torch.tensor([2.5], dtype=torch.float32),
    ),
    "AutoencoderHopper-v5": StandardScalerFromUniform(
        lb=torch.tensor([-2.5], dtype=torch.float32),
        ub=torch.tensor([2.5], dtype=torch.float32),
    ),
    "Reacher-v5": MinMaxScaler(
        lb=torch.tensor(OBS_BOUNDS["lb"]["Reacher-v5"], dtype=torch.float32),
        ub=torch.tensor(OBS_BOUNDS["ub"]["Reacher-v5"], dtype=torch.float32),
    ),
    "HalfCheetah-v5": MinMaxScaler(
        lb=torch.tensor(OBS_BOUNDS["lb"]["HalfCheetah-v5"], dtype=torch.float32),
        ub=torch.tensor(OBS_BOUNDS["ub"]["HalfCheetah-v5"], dtype=torch.float32),
    ),
    "Hopper-v5": MinMaxScaler(
        lb=torch.tensor(OBS_BOUNDS["lb"]["Hopper-v5"], dtype=torch.float32),
        ub=torch.tensor(OBS_BOUNDS["ub"]["Hopper-v5"], dtype=torch.float32),
    ),
}

WRAPPER_CLASSES: dict[str, gymnasium.Wrapper] = {
    "MountainCarContinuous-v0": MultiRewardMountainCarWrapper,  # type: ignore
    "HalfCheetah-v5": MultiRewardHalfCheetahWrapper,  # type: ignore
    "Reacher-v5": MultiRewardReacherWrapper,  # type: ignore
    "Pendulum-v1": MultiRewardPendulumWrapper,  # type: ignore
    "Hopper-v5": MultiRewardHopperWrapper,  # type: ignore
}
