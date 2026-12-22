"""ACT model. Shapes: B = batch, S = chunk_size, T = number of tokens, D = dim_model, L = latent_dim."""

import torch
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops.misc import FrozenBatchNorm2d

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
        
        
        self.multihead_attention = nn.MultiheadAttention(embed_dim=config.dim_model,
                                                         num_heads=config.n_heads,
                                                         batch_first=True,
                                                         dropout=config.dropout)
        self.layer_norm1 = nn.LayerNorm(config.dim_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(in_features=config.dim_model, out_features=config.dim_feedforward),
            nn.ReLU(),
            nn.Dropout(p=config.dropout),
            nn.Linear(in_features=config.dim_feedforward, out_features=config.dim_model)
        )
        self.layer_norm2 = nn.LayerNorm(config.dim_model)
        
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


class DecoderLayer(nn.Module):
    """Self-attention + cross-attention + feed-forward, post-norm. M = number of memory tokens."""

    def __init__(self, config: ACTConfig):
        super().__init__()
        
        self.multiheadSelf_attention = nn.MultiheadAttention(embed_dim=config.dim_model,
                                                             num_heads=config.n_heads,
                                                             dropout=config.dropout,
                                                             batch_first=True)
        self.multiheadCross_attention = nn.MultiheadAttention(embed_dim=config.dim_model,
                                                              num_heads=config.n_heads,
                                                              dropout=config.dropout,
                                                              batch_first=True)
        self.feed_forward = nn.Sequential(
                    nn.Linear(in_features=config.dim_model, out_features=config.dim_feedforward),
                    nn.ReLU(),
                    nn.Dropout(p=config.dropout),
                    nn.Linear(in_features=config.dim_feedforward, out_features=config.dim_model)
                )
        self.layernorm1  = nn.LayerNorm(config.dim_model)
        self.layernorm2  = nn.LayerNorm(config.dim_model)
        self.layernorm3  = nn.LayerNorm(config.dim_model)
        self.dropout = nn.Dropout(p=config.dropout)
        

    def forward(self, x: Tensor, memory: Tensor, query_pos: Tensor, memory_pos: Tensor) -> Tensor:
        """x: (B, S, D), memory: (B, M, D), query_pos: (1, S, D), memory_pos: (1, M, D).

        Returns (B, S, D).
        """
        
        qS = kS = x + query_pos
        self_attn = self.multiheadSelf_attention(qS, kS, x)[0]
        x = self.layernorm1(x + self.dropout(self_attn))
        
        qC = x + query_pos
        kC = memory + memory_pos
        cross_attn = self.multiheadCross_attention(qC, kC, memory)[0]
        x = self.layernorm2(x + self.dropout(cross_attn))
        
        x = self.layernorm3(x + self.dropout(self.feed_forward(x)))
        
        return x


class Decoder(nn.Module):
    """Turns S(its chunck size) learned action queries into S action features by reading from memory."""

    def __init__(self, config: ACTConfig):
        super().__init__()
        
        self.query_pos = nn.Parameter(torch.randn(1, config.chunk_size, config.dim_model))
        self.vae_transformer_decoder = nn.ModuleList([DecoderLayer(config)
                                                      for _ in range(config.n_decoder_layers)])
        self.layernorm = nn.LayerNorm(config.dim_model)

    def forward(self, memory: Tensor, memory_pos: Tensor) -> Tensor:
        """memory: (B, M, D), memory_pos: (1, M, D). Returns (B, S, D)."""
        
        B = memory.size(0)
        S, D = self.query_pos.size(1), self.query_pos.size(2)
        
        x = torch.zeros((B, S, D), device=memory.device)
        
        for layer in self.vae_transformer_decoder:
            x = layer(x, memory, self.query_pos, memory_pos)
        
        x = self.layernorm(x)
        
        return x


class Encoder(nn.Module):
    """Main encoder: mixes z, state and image tokens into the memory that the Decoder reads.

    N = number of image tokens = 300 per camera (1 camera: 300, 4 cameras: 1200), so M = N + 2.
    """

    def __init__(self, config: ACTConfig):
        super().__init__()
        
        self.embed_z = nn.Linear(in_features=config.latent_dim, 
                                 out_features=config.dim_model)
        self.embed_state = nn.Linear(in_features=config.state_dim,
                                     out_features=config.dim_model)
        self.learned_pos = nn.Parameter(torch.randn((1, 2, config.dim_model)))
        self.layers= nn.ModuleList([EncoderLayer(config)
                                                        for _ in range(config.n_encoder_layers)])

    def forward(
        self, z: Tensor, state: Tensor, image_tokens: Tensor, image_pos: Tensor
    ) -> tuple[Tensor, Tensor]:
        """z: (B, L), state: (B, state_dim), image_tokens: (B, N, D), image_pos: (1, N, D).

        Returns memory (B, N + 2, D) and memory_pos (1, N + 2, D).
        """
        
        token_z = self.embed_z(z).unsqueeze(1)
        token_state = self.embed_state(state).unsqueeze(1)
        memory = torch.cat((token_z, token_state, image_tokens), dim=1)
        
        memory_pos = torch.cat((self.learned_pos, image_pos), dim=1)
        
        for layer in self.layers:
            memory = layer(memory, memory_pos)
            
        return memory, memory_pos


class ACT(nn.Module):
    """The full model: CVAE encoder -> z -> main encoder -> decoder -> action head."""

    def __init__(self, config: ACTConfig):
        super().__init__()
        
        self.cvae_encoder = CVAEEncoder(config)
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.action_head = nn.Linear(in_features=config.dim_model, 
                                     out_features=config.action_dim)
        self.latent_dim = config.latent_dim

    def forward(
        self,
        state: Tensor,
        image_tokens: Tensor,
        image_pos: Tensor,
        actions: Tensor | None = None,
        action_is_pad: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """state: (B, state_dim), image_tokens: (B, N, D), image_pos: (1, N, D),
        actions: (B, S, action_dim), action_is_pad: (B, S) bool.

        Returns predicted actions (B, S, action_dim), mu (B, L), logvar (B, L).
        mu and logvar are None when z is not sampled.
        """
        
        bs = state.size(0)
        if actions is not None:
            mu, logvar = self.cvae_encoder(state, actions, action_is_pad)
            z = reparameterize(mu, logvar)
        else:
            mu = logvar = None
            z = torch.zeros((bs, self.latent_dim), device=image_tokens.device)

        memory, memory_pos = self.encoder(z, state, image_tokens, image_pos)
        x = self.decoder(memory, memory_pos)
        x = self.action_head(x)
        
        return x, mu, logvar


def sinusoidal_positions_2d(height: int, width: int, dim: int) -> Tensor:
    """Fixed positions for a height x width grid, shape (1, height * width, dim).

    The first dim / 2 numbers encode the row, the last dim / 2 encode the column.
    Tokens are ordered row by row: (row 0, col 0), (row 0, col 1), ..., (row 1, col 0), ...
    """
    # TODO 21: build the table from your own sinusoidal_positions.
    #   - a row table (height, dim / 2) and a column table (width, dim / 2)
    #   - give both the shape (height, width, dim / 2), then join them on the last dimension
    #   - flatten the grid into a sequence and add the batch dimension
    #   Hint: every column shares the same row encoding, so the row table must be REPEATED along
    #   the width, and the column table along the height. See unsqueeze and expand.
    #   Hint: draw a 2 x 3 grid on paper first.
    
    rows = sinusoidal_positions(height, dim//2).unsqueeze(1) ## (h, 1, dim/2)
    rows = rows.expand(-1, width, -1) ## (h, w, dim/2)
    cols = sinusoidal_positions(width, dim//2).unsqueeze(0) ## (1, w, dim/2)
    cols = cols.expand(height, -1, -1)
    
    pos = torch.cat((rows, cols), dim=2).flatten(0, 1).unsqueeze(0) ## (1, h*w, dim)
    
    return pos

class ImageEncoder(nn.Module):
    """Turns camera images into tokens for the main Encoder.

    C = number of cameras, h x w = size of the feature map = (H / 32) x (W / 32), N = C * h * w.
    """

    def __init__(self, config: ACTConfig):
        super().__init__()
        # TODO 22: create the sub-modules.
        #   - ResNet18 from torchvision.models, with norm_layer=FrozenBatchNorm2d (it is in
        #     torchvision.ops.misc). Only BatchNorm is frozen, the conv weights are still trained.
        #   - weights=ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_backbone, else None
        #   - drop its last two children (average pooling and the classifier).
        #     Hint: nn.Sequential(*list(resnet.children())[:-2])
        #   - a 1x1 nn.Conv2d: 512 channels -> D
        
        weights = ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_backbone else None

        self.resnet = resnet18(weights = weights, norm_layer = FrozenBatchNorm2d)
            
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-2])
        self.image_proj = nn.Conv2d(in_channels=512, out_channels=config.dim_model, kernel_size=1)
        
        

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """images: (B, C, 3, H, W), already normalized with the ImageNet mean and std.

        Returns image_tokens (B, N, D) and image_pos (1, N, D).
        """
        # TODO 23: images -> feature maps.
        #   Hint: ResNet takes 4 dimensions, so merge B and C first: (B * C, 3, H, W).
        #   Then backbone -> (B * C, 512, h, w) -> 1x1 conv -> (B * C, D, h, w).
        B, C = images.size(0), images.size(1)
        images = images.flatten(0, 1)
        images = self.resnet(images)
        images = self.image_proj(images)
        D, h, w = images.size(1), images.size(2), images.size(3)

        # TODO 24: feature maps -> tokens.
        #   (B * C, D, h, w) -> (B * C, D, h * w) -> (B * C, h * w, D) -> (B, C * h * w, D)
        #   Hint: flatten, then transpose, then reshape. A reshape alone cannot replace the
        #   transpose: the shape would be right, but the numbers would be scrambled.
        image_tokens = images.flatten(-2, -1).transpose(-1, -2).reshape(B, -1, D)

        # TODO 25: positions, using sinusoidal_positions_2d. Return both results.
        #   Hint: every camera gets the same h * w positions, so repeat them C times. See Tensor.repeat.
        #   Hint: read h and w from the feature map, and mind the device.
        
        image_pos =sinusoidal_positions_2d(h, w, D).to(images.device)
        image_pos = image_pos.repeat((1, C, 1))
        
        return image_tokens, image_pos


def act_loss(
    pred: Tensor,
    actions: Tensor,
    action_is_pad: Tensor,
    mu: Tensor | None,
    logvar: Tensor | None,
    kl_weight: float,
) -> tuple[Tensor, dict[str, float]]:
    """pred and actions: (B, S, action_dim), action_is_pad: (B, S) bool, mu and logvar: (B, L) or None.

    Returns the loss to call .backward() on, and a dict of plain numbers for logging.
    """
    # TODO 26: L1 loss that ignores padded steps.
    #   - the absolute error for every number: torch.abs, or F.l1_loss(..., reduction="none")
    #   - set the error at padded steps to 0, then take the mean over ALL numbers
    #   Hint: action_is_pad is (B, S) but the error is (B, S, action_dim). Add a dimension first;
    #   broadcasting would otherwise line them up from the right, which is wrong.
    #   Hint: True means padding, so you want to KEEP the steps where it is False. See ~ or logical_not.
    #   Note: dividing by ALL numbers (padded ones count as 0) is what the original code does, so we
    #   copy it. Dividing by the number of real steps would arguably be more correct.
    error = torch.nn.functional.l1_loss(pred, actions, reduction='none').mean(dim=2) ## (B, S)
    keep = ~action_is_pad
    l1 = (error * keep).mean()
    

    # TODO 27: add the KL term and return.
    #   - loss = l1 + kl_weight * KL, using your kl_divergence. Only when mu is not None
    #   - the dict: {"l1": ...} plus {"kl": ...} when there is one, as Python floats
    #   Hint: .item() turns a one-number tensor into a float. Use it only for the dict: the loss
    #   itself must stay a tensor, or backward() has nothing to work with.
    
    loss = l1
    info = {"l1":l1.item()}
    if mu is not None:
        kl = kl_divergence(mu, logvar)
        loss= l1 + kl_weight * kl
        info["kl"] = kl.item()
        
    return loss, info