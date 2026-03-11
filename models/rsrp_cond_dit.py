import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rsrp_cond_ddpm import (
    FeedForward,
    MultiHeadAttention,
    RSRPUserTokenEncoder,
    SinusoidalTimeEmbedding,
)


class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return self.norm(x) * (1 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock1D(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int = 8, dim_head: int = 32, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = AdaLayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, dim, heads=heads, dim_head=dim_head, dropout=dropout)

        self.norm2 = AdaLayerNorm(dim)
        self.cross_attn = MultiHeadAttention(dim, context_dim, heads=heads, dim_head=dim_head, dropout=dropout)

        self.norm3 = AdaLayerNorm(dim)
        self.ff = FeedForward(dim, mult=max(1, int(mlp_ratio)), dropout=dropout)

        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor, context_tokens: torch.Tensor) -> torch.Tensor:
        s1, sc1, s2, sc2, s3, sc3 = self.modulation(cond_vec).chunk(6, dim=-1)
        x = x + self.self_attn(self.norm1(x, s1, sc1), self.norm1(x, s1, sc1))
        x = x + self.cross_attn(self.norm2(x, s2, sc2), context_tokens)
        x = x + self.ff(self.norm3(x, s3, sc3))
        return x


class FinalAdaLN1D(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.norm = AdaLayerNorm(dim)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, out_dim)
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        shift, scale = self.modulation(cond_vec).chunk(2, dim=-1)
        return self.out(self.norm(x, shift, scale))


class ConvStem1D(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_size, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RSRPConditionalDiT1D(nn.Module):
    """
    First DiT version for this project:
    - main tokens are along the M=64 antenna / DFT axis
    - token features come from the 2K real-imag channels
    - rsrp prompt is encoded into user tokens and injected via cross-attention
    - timestep + pooled prompt create the global adaLN conditioning vector
    """
    def __init__(
        self,
        in_channels: int,
        prompt_dim: int,
        hidden_size: int = 256,
        depth: int = 8,
        heads: int = 8,
        dim_head: int = 32,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        time_dim: int = 256,
        context_dim: int = 256,
        max_seq_len: int = 256,
        use_conv_stem: bool = True,
        prompt_attn_depth: int = 2,
        context_layernorm: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len
        self.use_conv_stem = use_conv_stem

        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.user_tokens = RSRPUserTokenEncoder(
            prompt_dim,
            context_dim=context_dim,
            heads=heads,
            dim_head=dim_head,
            depth=max(1, prompt_attn_depth),
            dropout=dropout,
        )
        self.time_to_context = nn.Linear(hidden_size, context_dim)
        self.prompt_pool = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden_size),
        )
        self.context_norm = nn.LayerNorm(context_dim) if context_layernorm else nn.Identity()

        self.stem = ConvStem1D(in_channels, hidden_size) if use_conv_stem else None
        self.input_proj = nn.Linear(in_channels, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, hidden_size))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            DiTBlock1D(
                dim=hidden_size,
                context_dim=context_dim,
                heads=heads,
                dim_head=dim_head,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(depth)
        ])
        self.final = FinalAdaLN1D(hidden_size, in_channels)

    def _build_context(self, t_cond: torch.Tensor, rsrp_prompt: torch.Tensor):
        user_tokens = self.user_tokens(rsrp_prompt)
        time_token = self.time_to_context(t_cond)[:, None, :]
        context = torch.cat([time_token, user_tokens], dim=1)
        context = self.context_norm(context)
        pooled_prompt = user_tokens.mean(dim=1)
        cond_vec = t_cond + self.prompt_pool(pooled_prompt)
        return context, cond_vec

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, rsrp_prompt: torch.Tensor) -> torch.Tensor:
        b, c, m = x_t.shape
        if m > self.max_seq_len:
            raise ValueError(f"sequence length {m} exceeds max_seq_len={self.max_seq_len}")

        t_cond = self.time_mlp(self.time_emb(t))
        context, cond_vec = self._build_context(t_cond, rsrp_prompt)

        x_seq = x_t.transpose(1, 2)
        x = self.input_proj(x_seq)
        if self.stem is not None:
            x = x + self.stem(x_t).transpose(1, 2)
        x = x + self.pos_embed[:, :m, :]

        for blk in self.blocks:
            x = blk(x, cond_vec, context)

        out = self.final(x, cond_vec)
        return out.transpose(1, 2)
