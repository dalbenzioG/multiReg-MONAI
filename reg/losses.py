"""Losses for MR-TRUS registration, written as MONAI-style ``_Loss`` modules.

* ``MINDSSC`` / ``MultiScaleMINDContrastiveLoss`` - ProMA-Net's MSPN-MIND contrastive loss
  (numerically identical to the original, but device-agnostic instead of hard-coded CUDA).
* ``VoxelMorphGradLoss`` - the smoothness penalty the original code uses (MONAI's
  ``DiffusionLoss`` is the MONAI-native alternative; it is scaled differently).
* ``DenseCLIPLoss`` - CLIP-style symmetric InfoNCE between TRUS tokens and warped-MR tokens.
* ``CrossModalSupConLoss`` - label-supervised contrastive loss across modalities (needs no
  correspondence, so it works from the first iteration).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiffusionLoss  # noqa: F401  (re-exported for convenience)
from monai.networks.blocks import Warp
from torch.nn.modules.loss import _Loss

__all__ = [
    "MINDSSC",
    "MultiScaleMINDContrastiveLoss",
    "VoxelMorphGradLoss",
    "warp_embedding",
    "DenseCLIPLoss",
    "CrossModalSupConLoss",
]


# --------------------------------------------------------------------------- MIND-SSC
def _pdist_squared(x: torch.Tensor) -> torch.Tensor:
    xx = (x**2).sum(dim=1).unsqueeze(2)
    dist = xx + xx.permute(0, 2, 1) - 2.0 * torch.bmm(x.permute(0, 2, 1), x)
    dist[dist != dist] = 0
    return dist.clamp_min(0.0)


_MIND_KERNELS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _mind_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device not in _MIND_KERNELS:
        six = torch.tensor([[0, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 2], [2, 1, 1], [1, 2, 1]]).long()
        dist = _pdist_squared(six.t().unsqueeze(0).float()).squeeze(0)
        x, y = torch.meshgrid(torch.arange(6), torch.arange(6), indexing="ij")
        mask = (x > y).view(-1) & (dist == 2).view(-1)
        i1 = six.unsqueeze(1).repeat(1, 6, 1).view(-1, 3)[mask]
        i2 = six.unsqueeze(0).repeat(6, 1, 1).view(-1, 3)[mask]
        k1, k2 = torch.zeros(12, 1, 3, 3, 3), torch.zeros(12, 1, 3, 3, 3)
        k1.view(-1)[torch.arange(12) * 27 + i1[:, 0] * 9 + i1[:, 1] * 3 + i1[:, 2]] = 1
        k2.view(-1)[torch.arange(12) * 27 + i2[:, 0] * 9 + i2[:, 1] * 3 + i2[:, 2]] = 1
        _MIND_KERNELS[device] = (k1.to(device), k2.to(device))
    return _MIND_KERNELS[device]


def MINDSSC(img: torch.Tensor, radius: int = 2, dilation: int = 2) -> torch.Tensor:
    """MIND-SSC descriptor (Heinrich et al., MICCAI 2013): (B, 1, D, H, W) -> (B, 12, D, H, W)."""
    k1, k2 = _mind_kernels(img.device)
    k1, k2 = k1.to(img.dtype), k2.to(img.dtype)
    p = F.pad(img, (dilation,) * 6, mode="replicate")
    ssd = (F.conv3d(p, k1, dilation=dilation) - F.conv3d(p, k2, dilation=dilation)) ** 2
    ssd = F.avg_pool3d(F.pad(ssd, (radius,) * 6, mode="replicate"), 2 * radius + 1, stride=1)
    mind = ssd - ssd.min(dim=1, keepdim=True)[0]
    var = mind.mean(dim=1, keepdim=True)
    var = torch.clamp(var, (var.mean() * 0.001).item(), (var.mean() * 1000).item())
    mind = torch.exp(-mind / var)
    return mind[:, torch.tensor([6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3], device=img.device)]


class MultiScaleMINDContrastiveLoss(_Loss):
    """ProMA-Net's MSPN-MIND loss: patch-level InfoNCE on MIND-SSC descriptors.

    For each fixed (TRUS) patch, the warped-MR patch at the same location is the positive and the
    warped-MR patches within ``radius`` patches are the negatives. Three patch sizes, softmax-weighted.

    Note: in the original code the scale weights are "learnable" but never reach the optimizer.
    Here they are an ``nn.Parameter``; pass ``loss.parameters()`` to your optimizer if you want them learned.
    """

    def __init__(
        self,
        patch_sizes: Sequence[int] = (3, 5, 9),
        radius_map: Sequence[int] = (3, 2, 1),
        scale_weights: Sequence[float] | None = None,
        learnable: bool = True,
        chunk_size: int = 1024,
        temperature: float = 1.0,
    ):
        super().__init__()
        assert len(patch_sizes) == len(radius_map) and temperature > 0
        self.ps, self.radii, self.chunk, self.tau = list(patch_sizes), list(radius_map), chunk_size, float(temperature)
        w = torch.tensor(scale_weights or [1 / len(self.ps)] * len(self.ps), dtype=torch.float32)
        if learnable:
            self.scale_w = nn.Parameter(w)
        else:
            self.register_buffer("scale_w", w)
        self.learnable = learnable

    @staticmethod
    def _unfold(x: torch.Tensor, p: int):
        b, c, d, h, w = x.shape
        pads = [(p - s % p) % p for s in (d, h, w)]
        if any(pads):
            # Replicate-pad at the far end. (The original pads both ends but only counts one side,
            # so it crashes whenever a size is not divisible by p - e.g. 128^3 with p = 3.)
            x = F.pad(x, (0, pads[2], 0, pads[1], 0, pads[0]), mode="replicate")
            d, h, w = d + pads[0], h + pads[1], w + pads[2]
        nz, ny, nx = d // p, h // p, w // p
        patches = x.view(b, c, nz, p, ny, p, nx, p).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, nz * ny * nx, c * p**3)
        return patches, (nz, ny, nx)

    def _local_loss(self, pa, pb, grid, radius):
        pa, pb = F.normalize(pa, dim=-1), F.normalize(pb, dim=-1)
        b, n, _ = pa.shape
        pbt = pb.transpose(1, 2)
        tot, cnt = 0.0, 0
        for s in range(0, n, self.chunk):
            pa_c = pa[:, s : s + self.chunk]
            bc = pa_c.size(1)
            sim = torch.einsum("bnc,bcm->bnm", pa_c, pbt)
            gi = grid[s : s + bc]
            keep = ((gi[:, None, :] - grid[None, :, :]).abs() <= radius).all(-1)
            sim = sim.masked_fill(~keep[None], -1e9) / self.tau
            lse = torch.logsumexp(sim, -1)
            col = torch.arange(s, s + bc, device=sim.device).clamp_max(pb.size(1) - 1)
            aligned = sim[torch.arange(b, device=sim.device)[:, None], torch.arange(bc, device=sim.device)[None, :], col[None, :]]
            loss = -(aligned - lse)
            tot, cnt = tot + loss.sum(), cnt + loss.numel()
        return tot / cnt

    def forward(self, fixed: torch.Tensor, warped: torch.Tensor) -> torch.Tensor:
        mf, mm = MINDSSC(fixed), MINDSSC(warped)
        weights = F.softmax(self.scale_w, 0) if self.learnable else self.scale_w
        total = 0.0
        for p, r, w in zip(self.ps, self.radii, weights):
            pf, (nz, ny, nx) = self._unfold(mf, p)
            pm, _ = self._unfold(mm, p)
            gz, gy, gx = torch.meshgrid(
                torch.arange(nz, device=fixed.device), torch.arange(ny, device=fixed.device),
                torch.arange(nx, device=fixed.device), indexing="ij",
            )
            grid = torch.stack([gz, gy, gx], -1).reshape(-1, 3)
            total = total + w * self._local_loss(pf, pm, grid, r)
        return total


# --------------------------------------------------------------------------- smoothness
class VoxelMorphGradLoss(_Loss):
    """Mean squared forward difference of the field (the original ``Grad('l2', loss_mult)``)."""

    def __init__(self, penalty: str = "l2", loss_mult: float | None = 2.0):
        super().__init__()
        self.penalty, self.loss_mult = penalty, loss_mult

    def forward(self, ddf: torch.Tensor) -> torch.Tensor:
        terms = []
        for d in range(2, ddf.ndim):
            df = ddf.diff(dim=d)
            df = df * df if self.penalty == "l2" else df.abs()
            terms.append(df.flatten(1).mean(-1))
        g = sum(terms) / len(terms)
        if self.loss_mult is not None:
            g = g * self.loss_mult
        return g.mean()


# --------------------------------------------------------------------------- CLIP-style feature losses
_warp_feat = Warp(mode="bilinear", padding_mode="border")


def warp_embedding(emb: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
    """Warp a coarse embedding map with a full-resolution ddf (voxels), then re-normalise channels."""
    size_f, size_e = ddf.shape[2:], emb.shape[2:]
    ddf_s = F.interpolate(ddf, size=size_e, mode="trilinear", align_corners=True)
    scale = torch.tensor([(e - 1) / max(f - 1, 1) for e, f in zip(size_e, size_f)], device=ddf.device, dtype=ddf.dtype)
    ddf_s = ddf_s * scale.view(1, 3, 1, 1, 1)
    return F.normalize(_warp_feat(emb, ddf_s), dim=1)


def _sample_idx(n: int, k: int, weight: torch.Tensor | None, device) -> torch.Tensor:
    k = min(k, n)
    if weight is None:
        return torch.randperm(n, device=device)[:k]
    return torch.multinomial(weight.flatten() + 1e-3, k, replacement=False)


class DenseCLIPLoss(_Loss):
    """Symmetric InfoNCE (the CLIP objective) between fixed tokens and warped-moving tokens.

    ``num_samples`` positions are drawn per volume; position i in TRUS and position i in the warped
    MR form the positive pair, every other drawn position is a negative - exactly CLIP's
    image-text matrix, with voxel positions in place of image-caption pairs.
    """

    def __init__(self, num_samples: int = 512, temperature: float = 0.07):
        super().__init__()
        self.k, self.tau = num_samples, temperature

    def forward(self, emb_fixed: torch.Tensor, emb_warped: torch.Tensor, sample_weight: torch.Tensor | None = None):
        b, c = emb_fixed.shape[:2]
        f, m = emb_fixed.flatten(2), emb_warped.flatten(2)
        losses = []
        for i in range(b):
            w = None if sample_weight is None else sample_weight[i]
            idx = _sample_idx(f.shape[-1], self.k, w, f.device)
            q, k = f[i][:, idx].t(), m[i][:, idx].t()
            logits = q @ k.t() / self.tau
            target = torch.arange(len(idx), device=f.device)
            losses.append(0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target)))
        return torch.stack(losses).mean()


class CrossModalSupConLoss(_Loss):
    """Supervised contrastive loss across modalities, using label maps instead of correspondence.

    TRUS tokens are pulled toward MR tokens with the same label (background / prostate / each
    landmark) and pushed from the others. Works before the registration is any good, but on its
    own it only teaches "which structure", not "which point" - use it to warm up ``DenseCLIPLoss``.
    """

    def __init__(self, samples_per_class: int = 64, temperature: float = 0.1):
        super().__init__()
        self.k, self.tau = samples_per_class, temperature

    def _draw(self, lab: torch.Tensor, classes: torch.Tensor):
        idx, cls = [], []
        for c in classes:
            pos = (lab == c).nonzero().squeeze(1)
            pick = pos[torch.randperm(len(pos), device=lab.device)[: self.k]]
            idx.append(pick)
            cls.append(torch.full_like(pick, int(c)))
        return torch.cat(idx), torch.cat(cls)

    def _one_way(self, q, qc, k, kc):
        logits = q @ k.t() / self.tau
        pos = (qc[:, None] == kc[None, :]).float()
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        return -(pos * logp).sum(1).div(pos.sum(1).clamp_min(1)).mean()

    def forward(self, emb_fixed, emb_moving, label_fixed, label_moving):
        """emb_*: (B, C, d, h, w) normalised. label_*: (B, 1, D, H, W) integer label maps (0 = background)."""
        size = emb_fixed.shape[2:]
        lf = F.interpolate(label_fixed.float(), size=size, mode="nearest").long().flatten(1)
        lm = F.interpolate(label_moving.float(), size=size, mode="nearest").long().flatten(1)
        f, m = emb_fixed.flatten(2), emb_moving.flatten(2)
        losses = []
        for i in range(f.shape[0]):
            classes = torch.tensor(sorted(set(lf[i].unique().tolist()) & set(lm[i].unique().tolist())), device=f.device)
            if len(classes) < 2:
                continue
            fi, fc = self._draw(lf[i], classes)
            mi, mc = self._draw(lm[i], classes)
            q, k = f[i][:, fi].t(), m[i][:, mi].t()
            losses.append(0.5 * (self._one_way(q, fc, k, mc) + self._one_way(k, mc, q, fc)))
        if not losses:
            return emb_fixed.sum() * 0.0
        return torch.stack(losses).mean()
