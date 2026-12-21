"""ACT model. Shapes: B = batch, S = chunk_size, T = number of tokens, D = dim_model, L = latent_dim."""

import torch
from torch import Tensor, nn

from act.config import ACTConfig


def sinusoidal_positions(num_positions: int, dim: int) -> Tensor:
    """Fixed sin/cos position table, shape (num_positions, dim).

    pe[pos, 2i]     = sin(pos / 10000^(2i / dim))
    pe[pos, 2i + 1] = cos(pos / 10000^(2i / dim))
    """
    
    pos = torch.arange(0, num_positions, 1).unsqueeze(1).float()
    two_i = torch.arange(0, dim, 2)
    divisors = 10000 ** (two_i/dim)
    angle_grid = pos / divisors
    pe = torch.zeros(num_positions, dim)
    pe[:, 0::2] = torch.sin(angle_grid)
    pe[:, 1::2] = torch.cos(angle_grid)
    
    return pe



class EncoderLayer(nn.Module):
    """Self-attention + feed-forward, post-norm. Reused later by the main ACT encoder."""

    def __init__(self, config: ACTConfig):
        super().__init__()
        
        self.layer_norm1 = nn.LayerNorm(config.dim_model)
        self.multihead_attention = nn.MultiheadAttention(embed_dim=config.dim_model,
                                                         num_heads=config.n_heads,
                                                         batch_first=True,
                                                         dropout=config.dropout)
        self.layer_norm2 = nn.LayerNorm(config.dim_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(in_features=config.dim_model, out_features=config.dim_feedforward),
            nn.ReLU(),
            nn.Dropout(p=config.dropout),
            nn.Linear(in_features=config.dim_feedforward, out_features=config.dim_model)
        )
        self.dropout = nn.Dropout(p=config.dropout)

    def forward(self, x: Tensor, pos: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """x: (B, T, D), pos: (1, T, D), key_padding_mask: (B, T), True = ignore. Returns (B, T, D)."""
        
        q = k = x + pos
        attn_out = self.multihead_attention(q, k, x, key_padding_mask=key_padding_mask)[0]
        x = self.layer_norm1(x + self.dropout(attn_out)) 
        x = self.layer_norm2(x + self.dropout(self.feed_forward(x)))
        
        return x


class CVAEEncoder(nn.Module):
    """Compresses (state, action chunk) into the parameters of q(z | state, actions).

    Training only. At inference the policy skips this module and uses z = 0.
    """

    def __init__(self, config: ACTConfig):
        super().__init__()

        self.cls_token = nn.Parameter(torch.randn(1, 1, config.dim_model))
        self.state_embedding = nn.Linear(in_features=config.state_dim, 
                                         out_features=config.dim_model)
        self.action_embedding = nn.Linear(in_features=config.action_dim,
                                          out_features=config.dim_model)
        self.vae_transformer_encoder = nn.ModuleList([EncoderLayer(config) 
                                                      for _ in range(config.n_vae_encoder_layers)])
        self.output = nn.Linear(config.dim_model, 2 * config.latent_dim)
        self.register_buffer("pos_table", sinusoidal_positions(
                                                        num_positions=1 + 1 + config.chunk_size,
                                                        dim=config.dim_model).unsqueeze(0))

    def forward(self, state: Tensor, actions: Tensor, action_is_pad: Tensor) -> tuple[Tensor, Tensor]:
        """state: (B, state_dim), actions: (B, S, action_dim), action_is_pad: (B, S) bool.

        Returns mu and logvar, both (B, L). logvar is log(sigma^2).
        """

        bs = state.size(0) 
        state = self.state_embedding(state).unsqueeze(1) ## (bs, 1, dim_model)
        actions = self.action_embedding(actions) ## This will give (bs, chunck_size, dim_model)
        
        cls_token = self.cls_token.expand(bs, -1, -1) ## (bs, 1, dim_model)
        x = torch.cat((cls_token, state, actions), dim=1) ## (bs, 1+1+chunck_size, dim_model)
        

        front = torch.zeros(bs, 2, dtype=torch.bool, device=action_is_pad.device)
        is_pad = torch.cat((front, action_is_pad), dim=1)

        
        for layer in self.vae_transformer_encoder:
            x = layer(x, self.pos_table, is_pad)
        x = self.output(x[:, 0, :]) ## Only the cls token is passed through mlp head -->(bs, 2*latent_dim)
        mu, logvar = x.chunk(2, dim=-1) ### (bs, latent_dim)
        
        return mu, logvar


def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
    """Sample z ~ N(mu, sigma^2) so that gradients still reach mu and logvar."""
   
    eps = torch.randn_like(mu) 
    sigma = torch.exp(0.5 * logvar)
    z = mu + sigma * eps
    return z


def kl_divergence(mu: Tensor, logvar: Tensor) -> Tensor:
    """KL(N(mu, sigma^2) || N(0, I)) as a scalar."""
    
    kl_loss = -0.5 * torch.sum(1 + logvar - mu**2 - torch.exp(logvar), dim=1).mean(dim=0)
    
    return kl_loss
