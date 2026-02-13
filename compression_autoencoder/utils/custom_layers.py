import torch
from torch import nn


class TanhIdentity(nn.Module):
    """
    A custom module that applies tanh to the first feature and an
    identity function to the second feature of a 2D input tensor.

    This is useful for actor networks in RL that output parameters
    for a distribution, such as the mean (bounded by tanh) and the
    log standard deviation (unbounded) of a Gaussian policy.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the transformations.

        Args:
            x: The input tensor from the previous layer, expected to have
               a shape of (N, 2), where N is the batch size.

        Returns:
            The transformed tensor of shape (N, 2).
        """
        if len(x.shape) != 2:
            raise ValueError("Input tensor must be 2-dimensional.")
        if x.shape[1] != 2:
            raise ValueError("Input tensor must have 2 columns.")

        mean_part = torch.tanh(x[:, 0])
        log_std_part = torch.clamp(x[:, 1], min=-5, max=2)

        # Stack them back together into a (N, 2) tensor
        return torch.stack([mean_part, log_std_part], dim=1)


class StandardScalerFromUniform(nn.Module):
    """
    A layer to normalize input features using standard scaling. The input
    features are assumed to be uniformly distributed within given min and max
    values.

    Args:
        lb (torch.Tensor): A 1D tensor of lower bounds for each feature.
        ub (torch.Tensor): A 1D tensor of upper bounds for each feature.
    """

    lb: torch.Tensor
    ub: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, lb: torch.Tensor, ub: torch.Tensor):
        super().__init__()

        # Register min, max, and range as buffers
        self.register_buffer("lb", lb)
        self.register_buffer("ub", ub)

        mean = (self.ub + self.lb) / 2
        std = (self.ub - self.lb) / (12**0.5)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies standard normalization."""
        return (x - self.mean) / (self.std + 1e-8)


class MinMaxScaler(nn.Module):
    """
    A layer to normalize input features using min-max scaling to the range [-1, 1].

    Args:
        lb (torch.Tensor): A 1D tensor of lower bounds for each feature.
        ub (torch.Tensor): A 1D tensor of upper bounds for each feature.
    """

    lb: torch.Tensor
    ub: torch.Tensor
    range: torch.Tensor

    def __init__(self, lb: torch.Tensor, ub: torch.Tensor):
        super().__init__()

        # Register min, max as buffers
        self.register_buffer("lb", lb)
        self.register_buffer("ub", ub)
        self.register_buffer("range", self.ub - self.lb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies min-max normalization."""
        return 2 * (x - self.lb) / (self.range + 1e-8) - 1
