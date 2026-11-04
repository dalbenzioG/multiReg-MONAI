"""MONAI data pipeline for paired MR (moving) / TRUS (fixed) volumes, e.g. muProReg.

Expected layout (same as the official ProMA-Net code):

    data_dir/
      train/ moving_images/*.nii.gz  fixed_images/*.nii.gz  moving_labels/*.nii.gz  fixed_labels/*.nii.gz
      val/   ...
      test/  ...

Files are paired by sorted filename. Labels may be 3D (prostate only) or 4D with channels last:
channel 0 = prostate gland, channels 1.. = landmarks that correspond between MR and TRUS.
"""

from __future__ import annotations

import glob
import os

import torch
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    ResizeWithPadOrCropd,
    ScaleIntensityd,
)

KEYS = ("moving", "fixed", "moving_label", "fixed_label")
_FOLDERS = {"moving": "moving_images", "fixed": "fixed_images", "moving_label": "moving_labels", "fixed_label": "fixed_labels"}


def find_pairs(data_dir: str, split: str) -> list[dict[str, str]]:
    files = {k: sorted(glob.glob(os.path.join(data_dir, split, f, "*.nii*"))) for k, f in _FOLDERS.items()}
    n = {k: len(v) for k, v in files.items()}
    if len(set(n.values())) != 1:
        raise ValueError(f"{split}: unequal file counts {n}")
    if n["moving"] == 0:
        raise FileNotFoundError(f"no NIfTI files under {os.path.join(data_dir, split)}")
    return [{k: files[k][i] for k in KEYS} for i in range(n["moving"])]


def get_transforms(img_size: int | None = 128, normalize: str = "minmax") -> Compose:
    t = [LoadImaged(KEYS, image_only=True), EnsureChannelFirstd(KEYS)]
    if normalize == "minmax":
        t.append(ScaleIntensityd(("moving", "fixed"), minv=0.0, maxv=1.0))
    if img_size:
        t.append(ResizeWithPadOrCropd(KEYS, spatial_size=(img_size,) * 3))
    t.append(EnsureTyped(KEYS, dtype=torch.float32, track_meta=True))
    return Compose(t)


def get_loader(data_dir, split, img_size=128, normalize="minmax", batch_size=1, shuffle=False, num_workers=4, cache_rate=1.0):
    ds = CacheDataset(find_pairs(data_dir, split), get_transforms(img_size, normalize), cache_rate=cache_rate, num_workers=num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers if cache_rate < 1 else 0)


def labels_to_index(label: torch.Tensor) -> torch.Tensor:
    """(B, L, D, H, W) binary channels -> (B, 1, D, H, W) index map: 0 bg, 1 prostate, 1 + l for landmark l."""
    idx = torch.zeros_like(label[:, :1], dtype=torch.long)
    for c in range(label.shape[1]):
        idx[label[:, c : c + 1] > 0.5] = c + 1
    return idx
