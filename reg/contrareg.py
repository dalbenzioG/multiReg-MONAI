"""ContraReg: a learned multi-modal similarity loss (Dey et al., MICCAI 2022, arXiv:2206.13434).

Port of the implementation in uniGradICON (``contrareg.py``, ``patch_contrastive.py``, ``encoders.py``),
so the two code bases behave the same:

* one small convolutional autoencoder per modality, pretrained on reconstruction (L1 + local NCC,
  ``scripts/pretrain_contrareg_ae.py``) and then **frozen**;
* the fixed image and the *warped moving* image are each encoded by their own modality's encoder
  (routing by modality, not by role, so the backward pass of GradICON works too);
* features at 3 scales are sampled at the same positions, projected by trainable per-modality MLPs
  and compared with PatchNCE: position i in the fixed image and position i in the warped moving
  image are the positive pair, the other sampled positions are negatives.

The encoders are frozen but run *with* autograd, so the gradient reaches the warped image and
therefore the deformation. That is the difference with CLIP-Reg's losses, which train the network's
own encoders on (by default detached) warped features.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["AutoEncoder3D", "PatchProjector3D", "multi_scale_patch_nce_loss", "ContraRegLoss", "load_autoencoder", "save_autoencoder"]

MODALITIES = ("moving", "fixed")  # e.g. moving = CT / MR, fixed = US


def _block(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv3d(cin, cout, k, s, p), nn.InstanceNorm3d(cout), nn.LeakyReLU(0.2, inplace=True))


class AutoEncoder3D(nn.Module):
    """Same architecture as uniGradICON's ``AutoEncoder`` (features: 32 @ 1/2, 64 @ 1/4, 128 @ 1/8)."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32, feature_dim: int = 128):
        super().__init__()
        b = base_channels
        self.conv1 = _block(in_channels, b, 3, 2, 1)
        self.conv2 = _block(b, b * 2, 3, 2, 1)
        self.conv3 = _block(b * 2, feature_dim, 3, 2, 1)
        up = lambda cin, cout: nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), _block(cin, cout))  # noqa: E731
        self.upconv1, self.upconv2, self.upconv3 = up(feature_dim, b * 2), up(b * 2, b), up(b, b)
        self.conv4 = _block(b, b * 2)
        self.conv5 = nn.Conv3d(b * 2, in_channels, 3, 1, 1)

    def encode(self, x):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        return [f1, f2, self.conv3(f2)]

    def forward(self, x):
        feats = self.encode(x)
        return self.conv5(self.conv4(self.upconv3(self.upconv2(self.upconv1(feats[-1]))))), feats


def save_autoencoder(model: AutoEncoder3D, path: str, **metadata):
    """Same bundle layout as uniGradICON's encoder checkpoints."""
    torch.save({"arch": "AutoEncoder", "arch_kwargs": {}, "state_dict": model.state_dict(), "feature_level": -2,
                "metadata": metadata}, path)


def load_autoencoder(path: str, map_location="cpu") -> AutoEncoder3D:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model = AutoEncoder3D(**ck.get("arch_kwargs", {}))
    model.load_state_dict(ck["state_dict"])
    return model


class PatchProjector3D(nn.Module):
    """Per-level 2-layer MLP (Linear - ReLU - Linear, L2-normalised), applied at sampled positions."""

    def __init__(self, feature_channels: Sequence[int] = (32, 64, 128), embed_dim: int = 256):
        super().__init__()
        self.mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(c, embed_dim), nn.ReLU(inplace=True), nn.Linear(embed_dim, embed_dim)) for c in feature_channels]
        )

    def forward(self, features, ids):
        out = []
        for f, i, mlp in zip(features, ids, self.mlps):
            flat = f.flatten(2)[:, :, i].permute(0, 2, 1)  # (B, n, C)
            out.append(F.normalize(mlp(flat), dim=-1))
        return out


def sample_patch_ids(shapes, num_patches: int, mask: torch.Tensor | None, device) -> list[torch.Tensor]:
    """Flattened positions per level; restricted to the (downsampled) mask when one is given."""
    ids = []
    for shape in shapes:
        n = int(torch.Size(shape).numel())
        if mask is not None:
            m = F.interpolate((mask[:1, :1] > 0.5).float(), size=tuple(shape), mode="nearest").flatten()
            valid = m.nonzero().squeeze(1)
            if valid.numel() >= 2:
                ids.append(valid[torch.randperm(valid.numel(), device=device)[:num_patches]])
                continue
        ids.append(torch.randperm(n, device=device)[:num_patches])
    return ids


def patch_nce(q: torch.Tensor, k: torch.Tensor, temperature: float) -> torch.Tensor:
    """q, k: (B, n, D). Row i of q matches row i of k."""
    logits = torch.bmm(q, k.transpose(1, 2)) / temperature
    target = torch.arange(q.shape[1], device=q.device).expand(q.shape[0], -1)
    return F.cross_entropy(logits.flatten(0, 1), target.flatten())


def multi_scale_patch_nce_loss(q_levels, k_levels, temperature: float = 0.07, bidirectional: bool = False):
    losses = []
    for q, k in zip(q_levels, k_levels):
        l = patch_nce(q, k, temperature)
        if bidirectional:
            l = 0.5 * (l + patch_nce(k, q, temperature))
        losses.append(l)
    return torch.stack(losses).mean()


class ContraRegLoss(nn.Module):
    """PatchNCE between the fixed image and the warped moving image, through frozen per-modality encoders.

    Args:
        encoder_moving, encoder_fixed: pretrained ``AutoEncoder3D`` for the moving (CT/MR) and fixed (US)
            modality. They are frozen and kept in eval mode.
        num_patches: positions sampled per level (uniGradICON default 512).
        temperature: NCE temperature (uniGradICON default 0.07; the paper uses 0.007).
        bidirectional: average both NCE directions, as in the paper.

    ``forward(fixed, warped, fixed_modality="fixed", warped_modality="moving", mask=None)``: the
    modality names choose the encoder and projector of each image; pass them swapped for the
    backward (US -> CT) direction. ``mask`` (fixed-grid ROI, e.g. the fixed organ mask) restricts the
    sampled positions, like uniGradICON's ``contrareg_roi_patches``.
    """

    def __init__(self, encoder_moving: nn.Module, encoder_fixed: nn.Module, feature_channels=(32, 64, 128),
                 embed_dim: int = 256, num_patches: int = 512, temperature: float = 0.07, bidirectional: bool = False):
        super().__init__()
        self.encoders = nn.ModuleDict({"moving": encoder_moving, "fixed": encoder_fixed})
        for p in self.encoders.parameters():
            p.requires_grad = False
        self.projectors = nn.ModuleDict({m: PatchProjector3D(feature_channels, embed_dim) for m in MODALITIES})
        self.num_patches, self.temperature, self.bidirectional = num_patches, temperature, bidirectional

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoders.eval()
        return self

    def forward(self, fixed, warped, fixed_modality: str = "fixed", warped_modality: str = "moving", mask=None):
        ff = self.encoders[fixed_modality].encode(fixed)
        fw = self.encoders[warped_modality].encode(warped)  # no torch.no_grad(): the gradient reaches the warp
        losses = []
        for b in range(fixed.shape[0]):
            ids = sample_patch_ids([f.shape[2:] for f in ff], self.num_patches,
                                   None if mask is None else mask[b : b + 1], fixed.device)
            q = self.projectors[fixed_modality]([f[b : b + 1] for f in ff], ids)
            k = self.projectors[warped_modality]([f[b : b + 1] for f in fw], ids)
            losses.append(multi_scale_patch_nce_loss(q, k, self.temperature, self.bidirectional))
        return torch.stack(losses).mean()
