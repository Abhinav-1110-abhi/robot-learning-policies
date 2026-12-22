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
    n_encoder_layers: int = 4  # main encoder
    n_decoder_layers: int = 1  # the paper's code sets 7, but a bug means only the first one is used
    latent_dim: int = 32

    pretrained_backbone: bool = True  # start ResNet18 from ImageNet weights (downloaded once, ~45 MB)
    kl_weight: float = 10.0  # weight of the KL term in the loss
