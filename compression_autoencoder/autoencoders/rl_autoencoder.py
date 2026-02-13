import torch
from torch import Tensor, nn

from compression_autoencoder.autoencoders.autoencoder import Autoencoder
from compression_autoencoder.policies.policy import Policy
from compression_autoencoder.utils.losses import CustomLoss


class RLAutoencoder(Autoencoder):
    def __init__(
        self,
        sample_policy: Policy,
        latent_dim: int,
        encoder_layers_shapes: list[tuple[int, int, bool]],
        decoder_layers_shapes: list[tuple[int, int, bool]],
        activation_func: nn.Module | str = "relu",
        loss_func: nn.Module | CustomLoss | str = "mse",
        learning_rate: float = 1e-3,
        scheduler_kwargs: dict[str, float] | None = None,
        early_stopping_kwargs: dict[str, float] | None = None,
        input_scaler: nn.Module | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        n_params, _ = sample_policy.count_params()

        super().__init__(
            input_dim=n_params,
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
        self.sample_policy = sample_policy

    def encode(self, x: Tensor) -> Tensor:
        return self._forward_layers(x, self.encoder_layers, self.activation_func)

    def compute_loss_on_batch(self, batch: dict[str, Tensor]) -> Tensor:
        weights: Tensor = batch["weights"]  # [B, P]
        states: Tensor = batch["states"]  # [B, S, in_f]
        actions: Tensor = batch["actions"]  # [B, S, out_f]
        reconstructed_weights = self.forward(weights)
        reconstructed_actions = self.sample_policy.forward(
            states, reconstructed_weights
        )
        return self.loss_func(reconstructed_actions, actions)
