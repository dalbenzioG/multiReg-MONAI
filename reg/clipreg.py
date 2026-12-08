"""CLIP-style MR-TRUS registration network, built from MONAI components.

Replaces ProMA-Net's chessboard cross-attention with:
  1. two independent MONAI Swin encoders (self-attention only, one per modality);
  2. CLIP-style projection heads mapping each modality into a shared, L2-normalised embedding
     space, trained with contrastive losses (see ``reg.losses``);
  3. an explicit cross-modal step: a local correlation volume between the TRUS and MR embeddings
     (cosine similarity to MR tokens within +-r positions), fed to the decoder.

    MR  ─ Swin_MR ──┬── proj_MR ──┐
                    │             ├─ local correlation (1/16, 1/8) ─┐
    TRUS─ Swin_US ──┼── proj_US ──┘                                 ├─ decoder ─ flow ─ Warp(MR)
                    └── multi-scale skips (both modalities) ────────┘
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import Convolution, DVF2DDF, Warp
from monai.networks.nets.swin_unetr import SwinTransformer

from .losses import MINDSSC
from .promanet import ConvNormAct, FlowHead

__all__ = ["local_correlation", "ProjectionHead", "CLIPRegNet"]


def local_correlation(f: torch.Tensor, m: torch.Tensor, radius: int) -> torch.Tensor:
    """Cosine similarity between each fixed token and the moving tokens within +-radius.

    f, m: (B, C, d, h, w), L2-normalised along C. Returns (B, (2r+1)^3, d, h, w).
    """
    d, h, w = f.shape[2:]
    mp = F.pad(m, (radius,) * 6)
    k = 2 * radius + 1
    return torch.cat(
        [(f * mp[:, :, z : z + d, y : y + h, x : x + w]).sum(1, keepdim=True) for z in range(k) for y in range(k) for x in range(k)],
        dim=1,
    )


class ProjectionHead(nn.Module):
    """CLIP-style projection: 1x1x1 conv -> GELU -> 1x1x1 conv, then L2-normalise."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(cin, cin, 1), nn.GELU(), nn.Conv3d(cin, cout, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.up = Convolution(3, cin, cin, kernel_size=2, strides=2, padding=0, output_padding=0, is_transposed=True, conv_only=True)
        self.conv = nn.Sequential(ConvNormAct(cin + cskip, cout), ConvNormAct(cout, cout))

    def forward(self, x, *skips):
        return self.conv(torch.cat([self.up(x), *skips], 1))


def _swin(fs, patch, window, depths, heads, drop_path, use_checkpoint, in_chans=1):
    return SwinTransformer(
        in_chans=in_chans, embed_dim=fs, window_size=window, patch_size=(patch,) * 3, depths=depths, num_heads=heads,
        mlp_ratio=4.0, qkv_bias=True, drop_path_rate=drop_path, patch_norm=True, use_checkpoint=use_checkpoint,
        spatial_dims=3, downsample="mergingv2",
    )


class CLIPRegNet(nn.Module):
    """Registration network with per-modality encoders, CLIP-style embeddings and local correlation.

    Args:
        feature_size: Swin embed dim; encoder features have fs, 2fs, 4fs, 8fs, 16fs channels at 1/2 ... 1/32.
        embed_dim: dimension of the shared (CLIP) embedding space.
        embed_levels: encoder levels that get projection heads + correlation (3 -> 1/16, 2 -> 1/8).
        corr_radius: correlation neighbourhood, in tokens (2 -> +-32 voxels at 1/16, +-16 at 1/8).
        shared_encoder: one Swin encoder and one set of projection heads for both modalities
            (Siamese, as in Dual-PRNet / VoxelMorph-style shared feature pyramids) instead of one per modality.
        mind_input: feed the encoder(s) MIND-SSC descriptors (12 channels, Heinrich et al. 2012) instead of
            raw intensities, so both modalities enter in a modality-independent representation.

    ``forward(moving, fixed)`` returns ``(warped, ddf)``; with ``return_aux=True`` also a dict with the
    embeddings ``{"emb_moving": {level: tensor}, "emb_fixed": {level: tensor}}`` for the contrastive losses.
    """

    def __init__(
        self,
        feature_size: int = 24,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: Sequence[int] = (4, 4, 4),
        embed_dim: int = 64,
        embed_levels: Sequence[int] = (3, 2),
        corr_radius: int = 2,
        drop_path_rate: float = 0.1,
        integrate_steps: int = 0,
        use_checkpoint: bool = False,
        shared_encoder: bool = False,
        mind_input: bool = False,
    ):
        super().__init__()
        fs = feature_size
        self.mind_input = mind_input
        cin = 12 if mind_input else 1
        self.enc_mr = _swin(fs, 2, window_size, depths, num_heads, drop_path_rate, use_checkpoint, cin)
        self.enc_us = self.enc_mr if shared_encoder else _swin(fs, 2, window_size, depths, num_heads, drop_path_rate, use_checkpoint, cin)
        ch = [fs * 2**i for i in range(5)]  # channels at levels 0..4 (1/2 ... 1/32)
        self.embed_levels = tuple(embed_levels)
        self.corr_radius = corr_radius
        self.proj_mr = nn.ModuleDict({str(l): ProjectionHead(ch[l], embed_dim) for l in self.embed_levels})
        self.proj_us = self.proj_mr if shared_encoder else nn.ModuleDict({str(l): ProjectionHead(ch[l], embed_dim) for l in self.embed_levels})
        nc = (2 * corr_radius + 1) ** 3

        def extra(l):
            return nc if l in self.embed_levels else 0

        self.bottom = ConvNormAct(2 * ch[4], ch[3])
        self.up3 = _Up(ch[3], 2 * ch[3] + extra(3), ch[2])  # -> 1/16
        self.up2 = _Up(ch[2], 2 * ch[2] + extra(2), ch[1])  # -> 1/8
        self.up1 = _Up(ch[1], 2 * ch[1] + extra(1), ch[0])  # -> 1/4
        self.up0 = _Up(ch[0], 2 * ch[0] + extra(0), 16)     # -> 1/2
        self.img_skip = ConvNormAct(2, 8)
        self.upf = _Up(16, 8, 8)                            # -> full resolution
        self.flow = FlowHead(8)
        self.integrate = DVF2DDF(num_steps=integrate_steps) if integrate_steps > 0 else None
        self.warp = Warp(mode="bilinear", padding_mode="zeros")

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor, return_aux: bool = False, reverse: bool = False):
        """``reverse=True``: the moving image is the second modality (US) and the fixed one the first
        (MR/CT), e.g. the backward pass of GradICON. Each image still goes to its own modality's
        encoder and projection head; only the roles (moving / fixed) in the decoder are swapped."""
        enc_m, enc_f = (self.enc_us, self.enc_mr) if reverse else (self.enc_mr, self.enc_us)
        proj_m, proj_f = (self.proj_us, self.proj_mr) if reverse else (self.proj_mr, self.proj_us)
        if self.mind_input:
            with torch.no_grad():
                im_m, im_f = MINDSSC(moving.float()), MINDSSC(fixed.float())
        else:
            im_m, im_f = moving, fixed
        fm = enc_m(im_m)  # list of 5: levels 0..4
        fu = enc_f(im_f)
        emb_m = {l: proj_m[str(l)](fm[l]) for l in self.embed_levels}
        emb_u = {l: proj_f[str(l)](fu[l]) for l in self.embed_levels}

        def skips(l):
            s = [fm[l], fu[l]]
            if l in self.embed_levels:
                s.append(local_correlation(emb_u[l], emb_m[l], self.corr_radius))
            return s

        x = self.bottom(torch.cat([fm[4], fu[4]], 1))
        x = self.up3(x, *skips(3))
        x = self.up2(x, *skips(2))
        x = self.up1(x, *skips(1))
        x = self.up0(x, *skips(0))
        x = self.upf(x, self.img_skip(torch.cat([moving, fixed], 1)))
        ddf = self.flow(x)
        if self.integrate is not None:
            ddf = self.integrate(ddf)
        warped = self.warp(moving, ddf)
        if return_aux:
            return warped, ddf, {"emb_moving": emb_m, "emb_fixed": emb_u}
        return warped, ddf
