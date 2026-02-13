import torch
from torch import Tensor, nn

from compression_autoencoder.autoencoders.rl_autoencoder import RLAutoencoder
from compression_autoencoder.policies.policy import Policy
from compression_autoencoder.utils.losses import CustomLoss, VAEKLDivLoss


class RLVAE(RLAutoencoder):
    def __init__(
        self,
        sample_policy: Policy,
        latent_dim: int,
        encoder_layers_shapes: list[tuple[int, int, bool]],
        decoder_layers_shapes: list[tuple[int, int, bool]],
        beta: float = 1e-2,
        activation_func: nn.Module | str = "relu",
        loss_func: nn.Module | CustomLoss | str = "mse",
        learning_rate: float = 1e-3,
        scheduler_kwargs: dict[str, float] | None = None,
        early_stopping_kwargs: dict[str, float] | None = None,
        input_scaler: nn.Module | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        encoder_layers_shapes[-1] = (
            encoder_layers_shapes[-1][0],
            latent_dim * 2,
            encoder_layers_shapes[-1][2],
        )
        super().__init__(
            sample_policy=sample_policy,
            latent_dim=latent_dim,
            encoder_layers_shapes=encoder_layers_shapes,
            decoder_layers_shapes=decoder_layers_shapes,
            activation_func=activation_func,
            loss_func=loss_func,
            learning_rate=learning_rate,
            scheduler_kwargs=scheduler_kwargs,
            early_stopping_kwargs=early_stopping_kwargs,
            input_scaler=input_scaler,
            device=device,
        )
        self.beta = beta
        self.kl_loss = VAEKLDivLoss()

    def reparameterize(self, mu: Tensor, log_var: Tensor) -> Tensor:
        """
        Reparameterization trick to sample from the latent distribution.

        Args:
            mu (Tensor): the mean of the latent distribution.
            log_var (Tensor): the log variance of the latent distribution.

        Returns:
            Tensor: a sample from the latent distribution.
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x: Tensor) -> Tensor:
        result = self._forward_layers(x, self.encoder_layers, self.activation_func)
        self.mu, self.log_var = torch.chunk(result, 2, dim=-1)
        return self.reparameterize(self.mu, self.log_var)

    def compute_loss_on_batch(self, batch: dict[str, Tensor]) -> Tensor:
        rec_loss = super().compute_loss_on_batch(batch)
        kl_loss = self.kl_loss(self.mu, self.log_var)
        return rec_loss + self.beta * kl_loss
