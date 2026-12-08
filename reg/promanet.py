"""ProMA-Net (Kang et al., Neural Networks 2026) re-implemented with MONAI building blocks.

Architecture follows the official code (github.com/Hongzunhei/ProMA-NET) exactly, so weights
from the original can be loaded with ``reg.convert.convert_original_state_dict``.

    MR (moving) ─┐                         ┌─ features A (MR-led)  ─┐
                 ├─ dual-stream Swin ×2 ───┤                        ├─ CNN decoder ─ flow ─ Warp(MR)
    TRUS (fixed)─┘   (shared weights)      └─ features B (TRUS-led) ┘
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from monai.networks.blocks import Convolution, DVF2DDF, Warp

from .swin_dual import DualStreamSwinEncoder

__all__ = ["ConvNormAct", "DecoderBlock", "FlowHead", "ProMANet"]


def ConvNormAct(cin: int, cout: int) -> Convolution:
    """3x3x3 conv (no bias) + InstanceNorm + LeakyReLU, as ``Conv3dReLU(use_batchnorm=False)`` in the original."""
    return Convolution(3, cin, cout, kernel_size=3, act=("leakyrelu", {"inplace": True}), norm="instance", bias=False)


class DecoderBlock(nn.Module):
    """×2 transposed-conv upsampling, concatenate up to two skips, then two ConvNormAct."""

    def __init__(self, cin: int, cout: int, skip: int = 0, n_skips: int = 2):
        super().__init__()
        self.up = Convolution(
            3, cin, cin, kernel_size=2, strides=2, padding=0, output_padding=0,
            is_transposed=True, conv_only=True, bias=True,
        )
        self.conv1 = ConvNormAct(cin + n_skips * skip, cout)
        self.conv3 = ConvNormAct(cout, cout)

    def forward(self, x: torch.Tensor, *skips: torch.Tensor | None) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, *[s for s in skips if s is not None]], dim=1)
        return self.conv3(self.conv1(x))


class FlowHead(nn.Module):
    """3x3x3 conv to a 3-channel displacement field, initialised near zero (identity warp)."""

    def __init__(self, cin: int):
        super().__init__()
        self.conv = nn.Conv3d(cin, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.conv.weight, 0.0, 1e-5)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ProMANet(nn.Module):
    """Dual-stream Swin registration network.

    Args:
        cross_attention: True = original WSCMA (self + chessboard cross branch + gate);
            False = joint self-attention only (simpler, ~40% faster).
        integrate_steps: 0 = use the predicted field as a displacement (original behaviour);
            >0 = treat it as a stationary velocity field and integrate (diffeomorphic).

    ``forward(moving, fixed)`` returns ``(warped_moving, ddf)``; ddf is in voxels, MONAI ``Warp`` convention.
    """

    def __init__(
        self,
        embed_dim: int = 96,
        depths: Sequence[int] = (2, 2, 4, 2),
        num_heads: Sequence[int] = (4, 4, 8, 8),
        window_size: Sequence[int] = (4, 4, 4),
        patch_size: int = 4,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.3,
        reg_head_chan: int = 16,
        cross_attention: bool = True,
        integrate_steps: int = 0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        e = embed_dim
        self.transformer = DualStreamSwinEncoder(
            1, e, patch_size, depths, num_heads, window_size, mlp_ratio,
            drop_path_rate=drop_path_rate, cross_attention=cross_attention, use_checkpoint=use_checkpoint,
        )
        self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1)
        self.c1 = ConvNormAct(2, e // 4)               # half-resolution image skip
        self.c2 = ConvNormAct(2, reg_head_chan // 2)   # full-resolution image skip
        self.c3 = ConvNormAct(e * 8, e * 4)            # fuse deepest A and B features
        self.up0 = DecoderBlock(e * 4, e * 2, skip=e * 2)
        self.up1 = DecoderBlock(e * 2, e, skip=e)
        self.up2 = DecoderBlock(e, e // 2, skip=e // 2)
        self.up3 = DecoderBlock(e // 2, e // 4, skip=e // 4)
        self.up4 = DecoderBlock(e // 4, reg_head_chan // 2, skip=reg_head_chan // 2)
        self.flow = FlowHead(reg_head_chan // 2)
        self.integrate = DVF2DDF(num_steps=integrate_steps) if integrate_steps > 0 else None
        self.warp = Warp(mode="bilinear", padding_mode="zeros")

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor, reverse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """``reverse`` is accepted for a uniform interface and has no effect: the dual-stream encoder
        already runs on both orders (MR-led and TRUS-led), so its streams follow the role
        (leader / follower), not the modality."""
        xa0, xb0 = torch.cat([moving, fixed], 1), torch.cat([fixed, moving], 1)
        f5a, f5b = self.c2(xa0), self.c2(xb0)
        f4a, f4b = self.c1(self.avg_pool(xa0)), self.c1(self.avg_pool(xb0))
        fa = self.transformer(moving, fixed)   # MR-led pyramid
        fb = self.transformer(fixed, moving)   # TRUS-led pyramid
        x = self.c3(torch.cat([fa[-1], fb[-1]], 1))
        x = self.up0(x, fa[-2], fb[-2])
        x = self.up1(x, fa[-3], fb[-3])
        x = self.up2(x, fa[-4], fb[-4])
        x = self.up3(x, f4a, f4b)
        x = self.up4(x, f5a, f5b)
        ddf = self.flow(x)
        if self.integrate is not None:
            ddf = self.integrate(ddf)
        return self.warp(moving, ddf), ddf
