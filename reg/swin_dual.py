"""Dual-stream Swin encoder (ProMA-Net style), built from MONAI Swin components.

Each position holds two feature vectors, one per modality ("stream a" and "stream b").
LayerNorms and MLPs are separate per stream (modality-specific). Window attention runs on
the two streams concatenated along channels, so attention weights depend on both
modalities (modality-common).

``cross_attention=True`` reproduces ProMA-Net's Window Self-Cross Mixed Attention (WSCMA):
in shifted-window blocks a second attention branch runs on a "chessboard-shuffled" copy of
the streams, and its output is added back through a learned per-window gate.
``cross_attention=False`` gives the plain joint self-attention variant.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from monai.networks.blocks import MLPBlock, PatchEmbed
from monai.networks.layers import DropPath
from monai.networks.nets.swin_unetr import PatchMergingV2, WindowAttention, compute_mask, window_partition, window_reverse

__all__ = ["chessboard_shuffle", "GateMLP", "DualStreamSwinBlock", "DualStreamSwinEncoder"]


def chessboard_shuffle(xa: torch.Tensor, xb: torch.Tensor, grid: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap every other window between the two streams, in a 3D chessboard pattern.

    Args:
        xa, xb: windows from ``window_partition``, shape (B * nW, N, C), window order (B, gd, gh, gw).
        grid: number of windows along each spatial axis (gd, gh, gw).

    Returns:
        (xa', xb') where "black" windows keep their own stream and "white" windows hold the
        other stream. Applying the function twice restores the input.
    """
    gd, gh, gw = grid
    n_win = gd * gh * gw
    bnw, n, c = xa.shape
    b = bnw // n_win
    i = torch.arange(gd, device=xa.device)[:, None, None]
    j = torch.arange(gh, device=xa.device)[None, :, None]
    k = torch.arange(gw, device=xa.device)[None, None, :]
    keep = ((i + j + k) % 2 == 0).reshape(1, n_win, 1, 1)
    xa_ = xa.view(b, n_win, n, c)
    xb_ = xb.view(b, n_win, n, c)
    out_a = torch.where(keep, xa_, xb_).reshape(bnw, n, c)
    out_b = torch.where(keep, xb_, xa_).reshape(bnw, n, c)
    return out_a, out_b


class GateMLP(nn.Module):
    """Per-window scalar gate in (0, 1). Bias starts at -2, so the gate starts near 0.12."""

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False), nn.ReLU(inplace=True), nn.Linear(dim // reduction, 1, bias=True)
        )
        nn.init.constant_(self.fc[-1].bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B*nW, N, C)
        return torch.sigmoid(self.fc(x.mean(1))).view(-1, 1, 1)


class DualStreamSwinBlock(nn.Module):
    """One Swin block acting on two streams of ``dim // 2`` channels each."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        shift_size: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        cross_attention: bool = True,
    ):
        super().__init__()
        c = dim // 2
        self.window_size = tuple(window_size)
        self.shift_size = tuple(shift_size)
        self.shifted = min(self.shift_size) > 0
        self.use_cross = cross_attention and self.shifted

        self.norm1_a, self.norm1_b = nn.LayerNorm(c), nn.LayerNorm(c)
        self.attn_a = WindowAttention(dim, num_heads, self.window_size, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        if self.use_cross:
            self.attn_b = WindowAttention(dim, num_heads, self.window_size, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
            self.gate_mlp = GateMLP(c)
        self.drop_path_a = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path_b = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2_a, self.norm2_b = nn.LayerNorm(c), nn.LayerNorm(c)
        hidden = int(dim * mlp_ratio)
        self.mlp_a = MLPBlock(c, hidden, drop, act="GELU", dropout_mode="swin")
        self.mlp_b = MLPBlock(c, hidden, drop, act="GELU", dropout_mode="swin")

    def _roll(self, x: torch.Tensor, sign: int) -> torch.Tensor:
        if not self.shifted:
            return x
        return torch.roll(x, shifts=tuple(sign * s for s in self.shift_size), dims=(1, 2, 3))

    def _attend(self, attn: WindowAttention, xa: torch.Tensor, xb: torch.Tensor, mask, dims_p):
        """Window attention on the channel-concatenated streams; returns the two halves (channels-last 5D)."""
        c = xa.shape[-1]
        wa = window_partition(self._roll(xa, -1), self.window_size)
        wb = window_partition(self._roll(xb, -1), self.window_size)
        out = attn(torch.cat([wa, wb], dim=-1), mask)
        oa = self._roll(window_reverse(out[..., :c].contiguous(), self.window_size, dims_p), +1)
        ob = self._roll(window_reverse(out[..., c:].contiguous(), self.window_size, dims_p), +1)
        return oa, ob

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """xa, xb: (B, D, H, W, C) channels-last. ``mask``: shifted-window mask from ``compute_mask``."""
        b, d, h, w, c = xa.shape
        ws = self.window_size
        sa, sb = xa, xb
        xa, xb = self.norm1_a(xa), self.norm1_b(xb)
        pad = [(ws[i] - s % ws[i]) % ws[i] for i, s in enumerate((d, h, w))]
        if any(pad):
            xa = F.pad(xa, (0, 0, 0, pad[2], 0, pad[1], 0, pad[0]))
            xb = F.pad(xb, (0, 0, 0, pad[2], 0, pad[1], 0, pad[0]))
        _, dp, hp, wp, _ = xa.shape
        dims_p = (b, dp, hp, wp)
        attn_mask = mask if self.shifted else None

        ya, yb = self._attend(self.attn_a, xa, xb, attn_mask, dims_p)

        if self.use_cross:
            grid = (dp // ws[0], hp // ws[1], wp // ws[2])
            # Chessboard-swap windows on the unshifted grid, then attend with shifted windows,
            # so each shifted window straddles MR and TRUS content.
            ca, cb = chessboard_shuffle(window_partition(xa, ws), window_partition(xb, ws), grid)
            ca, cb = window_reverse(ca, ws, dims_p), window_reverse(cb, ws, dims_p)
            za, zb = self._attend(self.attn_b, ca, cb, attn_mask, dims_p)
            za, zb = chessboard_shuffle(window_partition(za, ws), window_partition(zb, ws), grid)  # undo the swap
            ya_w, yb_w = window_partition(ya, ws), window_partition(yb, ws)
            ya_w = ya_w + self.gate_mlp(za) * za
            yb_w = yb_w + self.gate_mlp(zb) * zb
            ya, yb = window_reverse(ya_w, ws, dims_p), window_reverse(yb_w, ws, dims_p)

        if any(pad):
            ya, yb = ya[:, :d, :h, :w, :].contiguous(), yb[:, :d, :h, :w, :].contiguous()
        xa = sa + self.drop_path_a(ya)
        xb = sb + self.drop_path_b(yb)
        xa = xa + self.drop_path_a(self.mlp_a(self.norm2_a(xa)))
        xb = xb + self.drop_path_b(self.mlp_b(self.norm2_b(xb)))
        return xa, xb


class _Stage(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size, drop_path, downsample, cross_attention, **kw):
        super().__init__()
        self.window_size = tuple(window_size)
        self.shift_size = tuple(s // 2 for s in window_size)
        self.blocks = nn.ModuleList(
            [
                DualStreamSwinBlock(
                    dim,
                    num_heads,
                    window_size,
                    (0, 0, 0) if i % 2 == 0 else self.shift_size,
                    drop_path=drop_path[i],
                    cross_attention=cross_attention,
                    **kw,
                )
                for i in range(depth)
            ]
        )
        self.downsample = PatchMergingV2(dim // 2, norm_layer=nn.LayerNorm, spatial_dims=3) if downsample else None

    def forward(self, xa, xb):
        _, d, h, w, _ = xa.shape
        dp, hp, wp = (-(-s // ws) * ws for s, ws in zip((d, h, w), self.window_size))
        mask = compute_mask([dp, hp, wp], self.window_size, self.shift_size, xa.device)
        for blk in self.blocks:
            xa, xb = blk(xa, xb, mask)
        if self.downsample is None:
            return xa, xb, xa, xb
        return xa, xb, self.downsample(xa), self.downsample(xb)


class DualStreamSwinEncoder(nn.Module):
    """Returns the stream-a feature pyramid (channels-first), one tensor per stage.

    With ``embed_dim=96`` and 4 stages the per-stream channels are 48, 96, 192, 384 at 1/4 ... 1/32
    resolution (patch size 4). Call it twice with the inputs swapped to get both modalities' views.
    """

    def __init__(
        self,
        in_chans: int = 1,
        embed_dim: int = 96,
        patch_size: int = 4,
        depths: Sequence[int] = (2, 2, 4, 2),
        num_heads: Sequence[int] = (4, 4, 8, 8),
        window_size: Sequence[int] = (4, 4, 4),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.3,
        cross_attention: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.patch_embed_a = PatchEmbed(patch_size, in_chans, embed_dim // 2, norm_layer=nn.LayerNorm, spatial_dims=3)
        self.patch_embed_b = PatchEmbed(patch_size, in_chans, embed_dim // 2, norm_layer=nn.LayerNorm, spatial_dims=3)
        self.pos_drop = nn.Dropout(drop_rate)
        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.layers = nn.ModuleList()
        self.num_features = [int(embed_dim * 2**i) // 2 for i in range(len(depths))]
        for i, depth in enumerate(depths):
            self.layers.append(
                _Stage(
                    int(embed_dim * 2**i),
                    depth,
                    num_heads[i],
                    window_size,
                    dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    downsample=i < len(depths) - 1,
                    cross_attention=cross_attention,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                )
            )
        self.norms = nn.ModuleList([nn.LayerNorm(c) for c in self.num_features])

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> list[torch.Tensor]:
        xa = self.pos_drop(self.patch_embed_a(a).permute(0, 2, 3, 4, 1))
        xb = self.pos_drop(self.patch_embed_b(b).permute(0, 2, 3, 4, 1))
        outs = []
        for i, layer in enumerate(self.layers):
            if self.use_checkpoint and self.training:
                out_a, _, xa, xb = torch.utils.checkpoint.checkpoint(layer, xa, xb, use_reentrant=False)
            else:
                out_a, _, xa, xb = layer(xa, xb)
            outs.append(self.norms[i](out_a).permute(0, 4, 1, 2, 3).contiguous())
        return outs
