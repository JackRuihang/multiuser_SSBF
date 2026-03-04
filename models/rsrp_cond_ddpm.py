import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def default(val, d):
    return val if val is not None else d


def make_gn(num_channels: int, max_groups: int = 8):
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g -= 1
    return nn.GroupNorm(g, num_channels)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb_scale = math.log(10000) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb_scale)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb      # (Batch_Size, Time_Dim)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        hidden = dim * mult
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim_q: int, dim_kv: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(dim_q, inner, bias=False)
        self.to_k = nn.Linear(dim_kv, inner, bias=False)
        self.to_v = nn.Linear(dim_kv, inner, bias=False)

        self.attn_drop = nn.Dropout(dropout)

        self.out = nn.Sequential(nn.Linear(inner, dim_q), nn.Dropout(dropout))

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, 
                key_mask: torch.Tensor | None = None, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, nq, _ = q_in.shape
        nk = kv_in.shape[1]

        q = self.to_q(q_in).view(b, nq, self.heads, self.dim_head).transpose(1, 2)
        k = self.to_k(kv_in).view(b, nk, self.heads, self.dim_head).transpose(1, 2)
        v = self.to_v(kv_in).view(b, nk, self.heads, self.dim_head).transpose(1, 2)

        # attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        # attn = attn.softmax(dim=-1)

        # out = torch.matmul(attn, v)
        # out = out.transpose(1, 2).contiguous().view(b, nq, self.heads * self.dim_head)
        # return self.out(out)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B,H,Nq,Nk)

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                scores = scores.masked_fill(~attn_mask[None, None, :, :], torch.finfo(scores.dtype).min)
            else:
                scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)

        if key_mask is not None:
            scores = scores.masked_fill(~key_mask[:, None, None, :], torch.finfo(scores.dtype).min)

        attn = scores.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, nq, self.heads * self.dim_head)
        return self.out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, dim, heads=heads, dim_head=dim_head, dropout=dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = MultiHeadAttention(dim, context_dim, heads=heads, dim_head=dim_head, dropout=dropout)

        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, mult=4, dropout=dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.self_attn(h, h)
        x = x + self.cross_attn(self.norm2(x), context)
        x = x + self.ff(self.norm3(x))
        return x


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, temb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = make_gn(in_ch, max_groups=8)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)

        self.temb_proj = nn.Linear(temb_dim, out_ch * 2)
        nn.init.zeros_(self.temb_proj.weight)
        nn.init.zeros_(self.temb_proj.bias)

        self.norm2 = make_gn(out_ch, max_groups=8)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))

        scale_shift = self.temb_proj(temb)
        scale, shift = torch.chunk(scale_shift, 2, dim=1)

        h = self.norm2(h)
        h = h * (1 + scale[:, :, None]) + shift[:, :, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class AttentionBridge1D(nn.Module):
    def __init__(self, channels: int, context_dim: int, heads: int = 8, dim_head: int = 64, depth: int = 1, dropout: float = 0.0):
        super().__init__()
        self.in_norm = make_gn(channels, max_groups=8)
        self.in_proj = nn.Conv1d(channels, channels, kernel_size=1)

        self.blocks = nn.ModuleList([
            TransformerBlock(dim=channels, context_dim=context_dim, heads=heads, dim_head=dim_head, dropout=dropout)
            for _ in range(depth)
        ])

        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, context_tokens: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.in_norm(x))
        h = h.transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, context_tokens)
        h = h.transpose(1, 2)
        return x + self.out_proj(h)


class Downsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv1d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


# class Upsample1D(nn.Module):
#     def __init__(self, ch: int):
#         super().__init__()
#         self.op = nn.ConvTranspose1d(ch, ch, kernel_size=4, stride=2, padding=1)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.op(x)


class Upsample1D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='linear')
        return self.conv(x)


class RSRPUserTokenEncoder(nn.Module):
    """
    Encode rsrp (B, U, K) into user tokens (B, U, context_dim),
    then model inter-user relations with self-attention blocks.
    """
    def __init__(self, user_feat_dim: int, context_dim: int, heads: int = 8, dim_head: int = 32, depth: int = 1, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(user_feat_dim, context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, context_dim),
        )
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(context_dim),
                "attn": MultiHeadAttention(context_dim, context_dim, heads=heads, dim_head=dim_head, dropout=dropout),
                "norm2": nn.LayerNorm(context_dim),
                "ff": FeedForward(context_dim, mult=4, dropout=dropout),
            })
            for _ in range(depth)
        ])

    def forward(self, rsrp: torch.Tensor) -> torch.Tensor:
        if rsrp.ndim != 3:
            raise ValueError(f"rsrp must be 3D [B,U,K], got shape={tuple(rsrp.shape)}")
        x = self.in_proj(rsrp)  # (B,U,context_dim)
        for blk in self.blocks:
            h = blk["norm1"](x)
            x = x + blk["attn"](h, h)
            x = x + blk["ff"](blk["norm2"](x))
        return x


def _align_1d(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    lx, lr = x.shape[-1], ref.shape[-1]
    if lx == lr:
        return x
    if lx > lr:
        start = (lx - lr) // 2
        return x[..., start:start+lr]
    pad_total = lr - lx
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return F.pad(x, (pad_left, pad_right))


# def _align_1d(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
#     """
#     Align x's length to ref's length by center-crop or right-pad (simple + robust).
#     x, ref: (B, C, L)
#     """
#     lx = x.shape[-1]
#     lr = ref.shape[-1]
#     if lx == lr:
#         return x
#     if lx > lr:
#         # crop extra on the right (or center crop if you prefer)
#         return x[..., :lr]
#     # lx < lr: pad zeros on the right
#     pad = lr - lx
#     return F.pad(x, (0, pad))


class RSRPConditionalUNet1D(nn.Module):
    """
    Loop-based conditional UNet1D:
    - temb (B, time_dim) conditions ResBlocks via FiLM
    - context_tokens (B, N_ctx, context_dim) conditions AttentionBridge via cross-attn
    """

    def __init__(
        self,
        in_channels: int,
        prompt_dim: int,
        base_channels: int = 128,
        channel_mults=(1, 2, 4),
        time_dim: int = 256,
        context_dim: int = 256,
        n_prompt_tokens: int = 8,
        attn_depth: int = 1,
        heads: int = 8,
        dim_head: int = 32,
        dropout: float = 0.0,
        res_blocks_per_level: int = 2,
        attn_levels: str | tuple[int, ...] = "all",
        context_layernorm: bool = True,
        use_attn_in_up: bool = True,
    ):
        """
        attn_levels:
          - "all": all levels (down + mid + up if enabled)
          - "none": no AttentionBridge except mid if you want
          - tuple of ints: which level indices (0..n_levels-1) use attention
            where level 0 is highest resolution (chs[0]), last is lowest (chs[-1]).
        """
        super().__init__()
        self.in_channels = in_channels
        self.time_dim = time_dim
        self.context_dim = context_dim
        _ = n_prompt_tokens  # kept for backward-compatible ctor signature

        # --- time embedding ---
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- rsrp user tokens (with inter-user self-attn) + time token -> context tokens ---
        self.user_tokens = RSRPUserTokenEncoder(prompt_dim, context_dim=context_dim, heads=heads, dim_head=dim_head, depth=max(1, attn_depth), dropout=dropout)
        self.time_to_context = nn.Linear(time_dim, context_dim)
        self.context_norm = nn.LayerNorm(context_dim) if context_layernorm else nn.Identity()

        # --- channels per level ---
        chs = [base_channels * m for m in channel_mults]
        self.chs = chs
        n_levels = len(chs)
        assert n_levels >= 1

        # Resolve attn_levels into a set of indices
        if isinstance(attn_levels, (tuple, list, set)):
            bad = [i for i in attn_levels if not (0 <= i < n_levels)]
            if bad:
                raise ValueError(f"attn_levels has out-of-range indices {bad}; valid range: [0, {n_levels-1}]")
        elif attn_levels not in ("all", "none"):
            raise ValueError(f"attn_levels must be 'all', 'none', or an iterable of ints; got {attn_levels}")
        
        if attn_levels == "all":
            self.attn_levels = set(range(n_levels))
        elif attn_levels == "none":
            self.attn_levels = set()
        else:
            self.attn_levels = set(attn_levels)

        # --- stem ---
        self.in_conv = nn.Conv1d(in_channels, chs[0], kernel_size=3, padding=1)

        # --- DOWN path ---
        # For each level i:
        #   - res_blocks_per_level ResBlocks (first may change channels if i>0)
        #   - optional attention
        #   - downsample (except last level)
        self.down_resblocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsample = nn.ModuleList()

        prev_ch = chs[0]
        for i in range(n_levels):
            level_ch = chs[i]

            blocks = nn.ModuleList()
            for b in range(res_blocks_per_level):
                in_ch = prev_ch if (b == 0) else level_ch
                blocks.append(ResBlock1D(in_ch, level_ch, time_dim, dropout))
            self.down_resblocks.append(blocks)

            if i in self.attn_levels:
                self.down_attn.append(
                    AttentionBridge1D(level_ch, context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth)
                )
            else:
                self.down_attn.append(nn.Identity())

            if i != n_levels - 1:
                self.downsample.append(Downsample1D(level_ch))
            else:
                self.downsample.append(nn.Identity())

            prev_ch = level_ch

        # --- MID / bottleneck ---
        mid_ch = chs[-1]
        self.mid_res1 = ResBlock1D(mid_ch, mid_ch, time_dim, dropout)
        self.mid_attn = AttentionBridge1D(
            mid_ch, context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth + 1
        ) if (n_levels - 1) in self.attn_levels else nn.Identity()
        self.mid_res2 = ResBlock1D(mid_ch, mid_ch, time_dim, dropout)

        # --- UP path ---
        # We go from level n_levels-1 down to 0.
        # For each level i (except last/lowest): upsample from chs[i] to length of chs[i-1] stage.
        # Then concat with skip from corresponding down level (chs[i-1]) -> channels = chs[i] + chs[i-1]
        # Then res_blocks_per_level ResBlocks to produce chs[i-1]
        self.upsample = nn.ModuleList()
        self.up_resblocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()

        for i in range(n_levels - 1, 0, -1):
            # upsample operates on current channels chs[i]
            self.upsample.append(Upsample1D(chs[i]))

            # After concat with skip (chs[i-1]), first resblock in_ch = chs[i] + chs[i-1], out = chs[i-1]
            blocks = nn.ModuleList()
            blocks.append(ResBlock1D(chs[i] + chs[i - 1], chs[i - 1], time_dim, dropout))
            for _ in range(res_blocks_per_level - 1):
                blocks.append(ResBlock1D(chs[i - 1], chs[i - 1], time_dim, dropout))
            self.up_resblocks.append(blocks)

            # optional attn at that target level (i-1)
            if use_attn_in_up and ((i - 1) in self.attn_levels):
                self.up_attn.append(
                    AttentionBridge1D(chs[i - 1], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth)
                )
            else:
                self.up_attn.append(nn.Identity())

        # --- final ---
        self.out_norm = make_gn(chs[0], max_groups=8)
        self.out_conv = nn.Conv1d(chs[0], in_channels, kernel_size=3, padding=1)

    def _build_context(self, t_emb: torch.Tensor, rsrp_prompt: torch.Tensor) -> torch.Tensor:
        """
        t_emb: (B, time_dim)
        rsrp_prompt: (B, U, K)
        returns context: (B, 1+U, context_dim)
        """
        user_tokens = self.user_tokens(rsrp_prompt)                   # (B, U, context_dim)
        time_token = self.time_to_context(t_emb)[:, None, :]          # (B, 1, context_dim)
        context = torch.cat([time_token, user_tokens], dim=1)         # (B, 1+U, context_dim)
        return self.context_norm(context)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, rsrp_prompt: torch.Tensor) -> torch.Tensor:
        """
        x_t: (B, in_channels, L)
        t:   (B,)
        rsrp_prompt: (B, U, K)
        """
        # time embedding
        t_emb = self.time_mlp(self.time_emb(t))                       # (B, time_dim)

        # context tokens for cross-attn
        context = self._build_context(t_emb, rsrp_prompt)             # (B, N_ctx, context_dim)

        # stem
        x = self.in_conv(x_t)                                         # (B, chs[0], L)

        # down path with skips
        skips = []
        for i in range(len(self.chs)):
            # ResBlocks
            for blk in self.down_resblocks[i]:
                x = blk(x, t_emb)
            # Attn at this level
            x = self.down_attn[i](x, context)
            # Save skip (before downsample)
            skips.append(x)
            # Downsample (identity at last)
            x = self.downsample[i](x)

        # mid
        x = self.mid_res1(x, t_emb)
        x = self.mid_attn(x, context)
        x = self.mid_res2(x, t_emb)

        # up path: iterate levels backwards, consume skips
        # We stored skips for all levels; after last downsample, x is already at lowest.
        # We'll pop skips in reverse. The last skip corresponds to lowest level; we usually don't concat it
        # because we're already at that level. So pop it once.
        _ = skips.pop()  # drop lowest-level skip (optional; keeps symmetry with your hand-written version)

        up_idx = 0
        for level in range(len(self.chs) - 1, 0, -1):
            x = self.upsample[up_idx](x)

            skip = skips.pop()  # skip for target level (level-1) in terms of length
            x = _align_1d(x, skip)  # make lengths match robustly
            x = torch.cat([x, skip], dim=1)

            for blk in self.up_resblocks[up_idx]:
                x = blk(x, t_emb)

            x = self.up_attn[up_idx](x, context)
            up_idx += 1

        # final
        x = self.out_conv(F.silu(self.out_norm(x)))
        return x


# class RSRPConditionalUNet1D(nn.Module):
#     def __init__(
#         self,
#         in_channels: int,
#         prompt_dim: int,
#         base_channels: int = 128,
#         channel_mults=(1, 2, 4),
#         time_dim: int = 256,
#         context_dim: int = 256,
#         n_prompt_tokens: int = 8,
#         attn_depth: int = 1,
#         heads: int = 8,
#         dim_head: int = 32,
#         dropout: float = 0.0,
#     ):
#         super().__init__()
#         self.in_channels = in_channels

#         self.time_emb = SinusoidalTimeEmbedding(time_dim)
#         self.time_mlp = nn.Sequential(
#             nn.Linear(time_dim, time_dim),
#             nn.SiLU(),
#             nn.Linear(time_dim, time_dim),
#         )

#         self.prompt_tokens = RSRPPromptTokenizer(prompt_dim, context_dim=context_dim, n_tokens=n_prompt_tokens)
#         self.time_to_context = nn.Linear(time_dim, context_dim)
#         self.context_norm = nn.LayerNorm(context_dim)

#         chs = [base_channels * m for m in channel_mults]

#         self.in_conv = nn.Conv1d(in_channels, chs[0], kernel_size=3, padding=1)

#         self.down1_res1 = ResBlock1D(chs[0], chs[0], time_dim, dropout)
#         self.down1_res2 = ResBlock1D(chs[0], chs[0], time_dim, dropout)
#         self.down1_attn = AttentionBridge1D(chs[0], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth, dropout=dropout)
#         self.down1_down = Downsample1D(chs[0])

#         self.down2_res1 = ResBlock1D(chs[0], chs[1], time_dim, dropout)
#         self.down2_res2 = ResBlock1D(chs[1], chs[1], time_dim, dropout)
#         self.down2_attn = AttentionBridge1D(chs[1], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth, dropout=dropout)
#         self.down2_down = Downsample1D(chs[1])

#         self.down3_res1 = ResBlock1D(chs[1], chs[2], time_dim, dropout)
#         self.down3_res2 = ResBlock1D(chs[2], chs[2], time_dim, dropout)
#         self.down3_attn = AttentionBridge1D(chs[2], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth, dropout=dropout)

#         self.mid_res1 = ResBlock1D(chs[2], chs[2], time_dim, dropout)
#         self.mid_attn = AttentionBridge1D(chs[2], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth + 1, dropout=dropout)
#         self.mid_res2 = ResBlock1D(chs[2], chs[2], time_dim, dropout)

#         self.up3_up = Upsample1D(chs[2])
#         self.up3_res1 = ResBlock1D(chs[2] + chs[1], chs[1], time_dim, dropout)
#         self.up3_res2 = ResBlock1D(chs[1], chs[1], time_dim, dropout)
#         self.up3_attn = AttentionBridge1D(chs[1], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth, dropout=dropout)

#         self.up2_up = Upsample1D(chs[1])
#         self.up2_res1 = ResBlock1D(chs[1] + chs[0], chs[0], time_dim, dropout)
#         self.up2_res2 = ResBlock1D(chs[0], chs[0], time_dim, dropout)
#         self.up2_attn = AttentionBridge1D(chs[0], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth, dropout=dropout)

#         self.up1_res1 = ResBlock1D(chs[0] + chs[0], chs[0], time_dim, dropout)
#         self.up1_res2 = ResBlock1D(chs[0], chs[0], time_dim, dropout)
#         self.up1_attn = AttentionBridge1D(chs[0], context_dim=context_dim, heads=heads, dim_head=dim_head, depth=attn_depth, dropout=dropout)

#         self.out_norm = make_gn(chs[0], max_groups=8)
#         self.out_conv = nn.Conv1d(chs[0], in_channels, kernel_size=3, padding=1)

#     def _build_context(self, t_emb: torch.Tensor, rsrp_prompt: torch.Tensor) -> torch.Tensor:
#         prompt_tokens = self.prompt_tokens(rsrp_prompt)     # (B, N_prompt, Context_Dim)
#         time_token = self.time_to_context(t_emb)[:, None, :]    # (B, 1, Context_Dim)
#         context = torch.cat([time_token, prompt_tokens], dim=1)     # (B, 1 + N_prompt, Context_Dim)
#         return self.context_norm(context)

#     def forward(self, x_t: torch.Tensor, t: torch.Tensor, rsrp_prompt: torch.Tensor) -> torch.Tensor:
#         t_emb = self.time_mlp(self.time_emb(t))
#         context = self._build_context(t_emb, rsrp_prompt)

#         x0 = self.in_conv(x_t)

#         d1 = self.down1_res1(x0, t_emb)
#         d1 = self.down1_res2(d1, t_emb)
#         d1 = self.down1_attn(d1, context)
#         x = self.down1_down(d1)

#         d2 = self.down2_res1(x, t_emb)
#         d2 = self.down2_res2(d2, t_emb)
#         d2 = self.down2_attn(d2, context)
#         x = self.down2_down(d2)

#         d3 = self.down3_res1(x, t_emb)
#         d3 = self.down3_res2(d3, t_emb)
#         d3 = self.down3_attn(d3, context)

#         x = self.mid_res1(d3, t_emb)
#         x = self.mid_attn(x, context)
#         x = self.mid_res2(x, t_emb)

#         x = self.up3_up(x)
#         x = torch.cat([x, d2], dim=1)
#         x = self.up3_res1(x, t_emb)
#         x = self.up3_res2(x, t_emb)
#         x = self.up3_attn(x, context)

#         x = self.up2_up(x)
#         x = torch.cat([x, d1], dim=1)
#         x = self.up2_res1(x, t_emb)
#         x = self.up2_res2(x, t_emb)
#         x = self.up2_attn(x, context)

#         x = torch.cat([x, x0], dim=1)
#         x = self.up1_res1(x, t_emb)
#         x = self.up1_res2(x, t_emb)
#         x = self.up1_attn(x, context)

#         return self.out_conv(F.silu(self.out_norm(x)))


class DDPMSampler:
    def __init__(self, generator: torch.Generator, num_training_steps=1000, beta_start=1e-4, beta_end=2e-2):
        # Keep schedule consistent with training (linear beta by default)
        self.betas = torch.linspace(beta_start, beta_end, num_training_steps, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.one = torch.tensor(1.0, dtype=torch.float32)
        self.generator = generator
        self.num_training_steps = num_training_steps
        self.timesteps = torch.from_numpy(np.arange(0, num_training_steps)[::-1].copy())

    def set_inference_steps(self, num_inference_steps=50):
        if not (1 <= int(num_inference_steps) <= int(self.num_training_steps)):
            raise ValueError(f"num_inference_steps must be in [1, {self.num_training_steps}], got {num_inference_steps}")
        self.num_inference_steps = int(num_inference_steps)
        # Build descending training-step indices with linspace; guarantee terminal step 0.
        t = np.linspace(0, self.num_training_steps - 1, self.num_inference_steps, dtype=np.float64)
        t = np.rint(t).astype(np.int64)[::-1]
        # keep order while dropping accidental duplicates
        seen = set()
        uniq = []
        for v in t.tolist():
            if v not in seen:
                uniq.append(v)
                seen.add(v)
        if uniq[-1] != 0:
            uniq.append(0)
        self.timesteps = torch.from_numpy(np.asarray(uniq, dtype=np.int64))

    def _get_previous_timestep(self, timestep: int) -> int:
        if not hasattr(self, "timesteps") or self.timesteps is None:
            raise RuntimeError("set_inference_steps() must be called before stepping")
        t = int(timestep)
        ts = self.timesteps.cpu().numpy().tolist()
        if t not in ts:
            raise ValueError(f"timestep {t} not found in inference schedule")
        idx = ts.index(t)
        if idx == len(ts) - 1:
            return -1
        return int(ts[idx + 1])

    def _get_variance(self, timestep: int, *, device=None, dtype=None) -> torch.Tensor:
        prev_t = self._get_previous_timestep(timestep)
        alpha_cumprod = self.alpha_cumprod
        one = self.one
        if device is not None or dtype is not None:
            alpha_cumprod = alpha_cumprod.to(device=device if device is not None else alpha_cumprod.device,
                                             dtype=dtype if dtype is not None else alpha_cumprod.dtype)
            one = one.to(device=device if device is not None else one.device,
                         dtype=dtype if dtype is not None else one.dtype)

        alpha_prod_t = alpha_cumprod[timestep]
        alpha_prod_t_prev = alpha_cumprod[prev_t] if prev_t >= 0 else one
        current_beta_t = 1 - alpha_prod_t / alpha_prod_t_prev
        variance = current_beta_t * (1 - alpha_prod_t_prev) / (1 - alpha_prod_t)
        return torch.clamp(variance, min=1e-20)

    def set_strength(self, strength=1):
        if not (0 < float(strength) <= 1.0):
            raise ValueError(f"strength must be in (0, 1], got {strength}")
        start_step = self.num_inference_steps - int(float(strength) * self.num_inference_steps)
        self.timesteps = self.timesteps[start_step:]
        self.start_step = start_step

    def step(self, timestep: int, latents: torch.Tensor, model_output: torch.Tensor) -> torch.Tensor:
        prev_t = self._get_previous_timestep(timestep)

        alpha_cumprod = self.alpha_cumprod.to(device=latents.device, dtype=latents.dtype)
        one = self.one.to(device=latents.device, dtype=latents.dtype)

        alpha_prod_t = alpha_cumprod[timestep]
        alpha_prod_t_prev = alpha_cumprod[prev_t] if prev_t >= 0 else one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        pred_x0 = (latents - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        pred_x0_coeff = (alpha_prod_t_prev.sqrt() * current_beta_t) / beta_prod_t
        curr_x_coeff = (current_alpha_t.sqrt() * beta_prod_t_prev) / beta_prod_t
        pred_prev = pred_x0_coeff * pred_x0 + curr_x_coeff * latents

        if prev_t >= 0:
            noise = torch.randn(model_output.shape, generator=self.generator, device=model_output.device, dtype=model_output.dtype)
            variance = self._get_variance(timestep, device=latents.device, dtype=latents.dtype)
            pred_prev = pred_prev + variance.sqrt() * noise
        return pred_prev

    def add_noise(self, original_samples: torch.FloatTensor, timesteps: torch.IntTensor) -> torch.FloatTensor:
        alpha_cumprod = self.alpha_cumprod.to(device=original_samples.device, dtype=original_samples.dtype)
        timesteps = timesteps.to(device=original_samples.device)

        sqrt_alpha_prod = alpha_cumprod[timesteps] ** 0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = (1 - alpha_cumprod[timesteps]) ** 0.5    # standard deviation
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        noise = torch.randn(original_samples.shape, generator=self.generator, device=original_samples.device, dtype=original_samples.dtype)
        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples




class DDIMSampler:
    def __init__(self, generator: torch.Generator, num_training_steps=1000, beta_start=1e-4, beta_end=2e-2, eta: float = 0.0):
        self.betas = torch.linspace(beta_start, beta_end, num_training_steps, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.one = torch.tensor(1.0, dtype=torch.float32)
        self.generator = generator
        self.num_training_steps = num_training_steps
        self.eta = float(eta)
        self.timesteps = torch.from_numpy(np.arange(0, num_training_steps)[::-1].copy())

    def set_inference_steps(self, num_inference_steps=50):
        if not (1 <= int(num_inference_steps) <= int(self.num_training_steps)):
            raise ValueError(f"num_inference_steps must be in [1, {self.num_training_steps}], got {num_inference_steps}")
        self.num_inference_steps = int(num_inference_steps)
        # Build descending training-step indices with linspace; guarantee terminal step 0.
        t = np.linspace(0, self.num_training_steps - 1, self.num_inference_steps, dtype=np.float64)
        t = np.rint(t).astype(np.int64)[::-1]
        # keep order while dropping accidental duplicates
        seen = set()
        uniq = []
        for v in t.tolist():
            if v not in seen:
                uniq.append(v)
                seen.add(v)
        if uniq[-1] != 0:
            uniq.append(0)
        self.timesteps = torch.from_numpy(np.asarray(uniq, dtype=np.int64))

    def _get_previous_timestep(self, timestep: int) -> int:
        t = int(timestep)
        ts = self.timesteps.cpu().numpy().tolist()
        if t not in ts:
            raise ValueError(f"timestep {t} not found in inference schedule")
        idx = ts.index(t)
        if idx == len(ts) - 1:
            return -1
        return int(ts[idx + 1])

    def step(self, timestep: int, latents: torch.Tensor, model_output: torch.Tensor) -> torch.Tensor:
        prev_t = self._get_previous_timestep(timestep)

        alpha_cumprod = self.alpha_cumprod.to(device=latents.device, dtype=latents.dtype)
        one = self.one.to(device=latents.device, dtype=latents.dtype)

        alpha_t = alpha_cumprod[timestep]
        alpha_prev = alpha_cumprod[prev_t] if prev_t >= 0 else one

        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

        pred_x0 = (latents - sqrt_one_minus_alpha_t * model_output) / torch.clamp(sqrt_alpha_t, min=1e-12)

        sigma_t = self.eta * torch.sqrt(
            torch.clamp((1 - alpha_prev) / torch.clamp(1 - alpha_t, min=1e-12) * (1 - alpha_t / torch.clamp(alpha_prev, min=1e-12)), min=0.0)
        )
        dir_coeff = torch.sqrt(torch.clamp(1 - alpha_prev - sigma_t ** 2, min=0.0))
        pred_prev = torch.sqrt(alpha_prev) * pred_x0 + dir_coeff * model_output

        if prev_t >= 0 and float(self.eta) > 0.0:
            noise = torch.randn(model_output.shape, generator=self.generator, device=model_output.device, dtype=model_output.dtype)
            pred_prev = pred_prev + sigma_t * noise
        return pred_prev

class RSRPConditionalDDPM(nn.Module):
    def __init__(self, eps_model: nn.Module, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 2e-2):
        super().__init__()
        self.eps_model = eps_model
        self.timesteps = timesteps

        beta = torch.linspace(beta_start, beta_end, timesteps)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)

        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        mean = self.alpha_bar[t].sqrt()[:, None, None] * x0
        var = (1 - self.alpha_bar[t])[:, None, None]
        return mean + var.sqrt() * eps

    def training_loss(self, x0: torch.Tensor, rsrp_prompt: torch.Tensor) -> torch.Tensor:
        b = x0.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x0.device)
        eps = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, eps)
        eps_pred = self.eps_model(x_t, t, rsrp_prompt)
        return F.mse_loss(eps_pred, eps)

    @torch.no_grad()
    def sample(self, rsrp_prompt: torch.Tensor, out_shape: tuple, num_inference_steps: int = 50, seed: int = 42, device: str = "cuda", sampler_type: str = "ddpm", ddim_eta: float = 0.0) -> torch.Tensor:
        device = torch.device(device)
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

        # Match both device and dtype to model parameters when possible (for AMP/mixed precision).
        model_param = next(self.eps_model.parameters(), None)
        target_dtype = model_param.dtype if model_param is not None else rsrp_prompt.dtype
        rsrp_prompt = rsrp_prompt.to(device=device, dtype=target_dtype)

        if str(sampler_type).lower() == "ddim":
            sampler = DDIMSampler(generator=generator, num_training_steps=self.timesteps,
                                  beta_start=float(self.beta[0].item()), beta_end=float(self.beta[-1].item()), eta=float(ddim_eta))
        else:
            sampler = DDPMSampler(generator=generator, num_training_steps=self.timesteps,
                                  beta_start=float(self.beta[0].item()), beta_end=float(self.beta[-1].item()))
        sampler.set_inference_steps(num_inference_steps)

        x = torch.randn(out_shape, generator=generator, device=device, dtype=target_dtype)
        b = x.shape[0]
        if rsrp_prompt.dim() == 1:
            rsrp_prompt = rsrp_prompt.unsqueeze(0)
        if rsrp_prompt.shape[0] == 1 and b > 1:
            rsrp_prompt = rsrp_prompt.expand(b, *rsrp_prompt.shape[1:])
        elif rsrp_prompt.shape[0] != b:
            raise ValueError(f"rsrp_prompt batch {rsrp_prompt.shape[0]} != sample batch {b}")

        for t in sampler.timesteps.to(device):
            t_batch = torch.full((x.shape[0],), int(t.item()), device=device, dtype=torch.long)
            eps_pred = self.eps_model(x, t_batch, rsrp_prompt)
            x = sampler.step(int(t.item()), x, eps_pred)
        return x


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    b, u, k, m = 2, 6, 8, 64
    x0 = torch.randn(b, 2 * k, m, device=device)
    rsrp = torch.randn(b, u, k, device=device)

    net = RSRPConditionalUNet1D(
        in_channels=2 * k,
        prompt_dim=k,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        time_dim=256,
        context_dim=256,
        n_prompt_tokens=8,
        attn_depth=1,
        heads=8,
        dim_head=32,
        dropout=0.0,
    )
    net = net.to(device)

    from torchinfo import summary

    summary(
        net,
        input_size=[
            (b, 2 * k, m),     # x_t
            (b,),            # t
            (b, u, k)  # rsrp_prompt
        ],
        col_names=["input_size", "output_size", "num_params", "trainable"],
        device=device
    )
    ddpm = RSRPConditionalDDPM(net, timesteps=1000).to(device)

    loss = ddpm.training_loss(x0, rsrp)
    print("loss:", float(loss.detach().cpu().item()))

    x_gen = ddpm.sample(rsrp_prompt=rsrp, out_shape=(b, 2 * k, m), num_inference_steps=20, seed=123, device=device)
    print("sample shape:", tuple(x_gen.shape))
