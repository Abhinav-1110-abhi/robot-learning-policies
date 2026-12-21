from dataclasses import dataclass


@dataclass
class ACTConfig:
    """Only the fields the CVAE encoder needs. Add more as the policy grows."""

    state_dim: int = 14  # ALOHA: 2 arms x (6 joints + 1 gripper)
    action_dim: int = 14
    chunk_size: int = 100

    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    dropout: float = 0.1

    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
