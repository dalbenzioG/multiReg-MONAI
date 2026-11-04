"""Registration metrics: prostate Dice, landmark TRE (mm) and folding fraction."""

from __future__ import annotations

import torch


def voxel_spacing(affine: torch.Tensor) -> torch.Tensor:
    """Voxel size (mm) along each array axis from a 4x4 affine."""
    return torch.linalg.norm(torch.as_tensor(affine, dtype=torch.float64)[:3, :3], dim=0)


def dice(a: torch.Tensor, b: torch.Tensor, thr: float = 0.5) -> float:
    a, b = a > thr, b > thr
    denom = a.sum() + b.sum()
    return float(2 * (a & b).sum() / denom) if denom > 0 else float("nan")


def _centroid(m: torch.Tensor) -> torch.Tensor | None:
    w = m.clamp_min(0).double()
    s = w.sum()
    if s < 1e-3:
        return None
    grids = torch.meshgrid(*[torch.arange(n, device=m.device, dtype=torch.float64) for n in m.shape], indexing="ij")
    return torch.stack([(g * w).sum() / s for g in grids])


def landmark_tre(warped_labels: torch.Tensor, fixed_labels: torch.Tensor, spacing: torch.Tensor, first: int = 1) -> list[float]:
    """Centroid distance (mm) per landmark channel. Labels: (L, D, H, W) for one case."""
    out = []
    for c in range(first, fixed_labels.shape[0]):
        cw, cf = _centroid(warped_labels[c]), _centroid(fixed_labels[c])
        if cw is not None and cf is not None:
            out.append(float(torch.linalg.norm((cw - cf) * spacing.to(cw))))
    return out


def folding_fraction(ddf: torch.Tensor) -> float:
    """Fraction of voxels with a non-positive Jacobian determinant. ddf: (B, 3, D, H, W) in voxels."""
    j = []
    for d in range(3):
        g = torch.gradient(ddf, dim=d + 2)[0]
        j.append(g)
    jac = torch.stack(j, dim=2)  # (B, 3 comps, 3 dirs, D, H, W)
    eye = torch.eye(3, device=ddf.device, dtype=ddf.dtype).view(1, 3, 3, 1, 1, 1)
    det = torch.det((jac + eye).permute(0, 3, 4, 5, 1, 2))
    return float((det <= 0).float().mean())
