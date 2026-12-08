"""MONAI data pipeline for paired MR (moving) / TRUS (fixed) volumes, e.g. muProReg.

Expected layout (same as the official ProMA-Net code):

    data_dir/
      train/ moving_images/*.nii.gz  fixed_images/*.nii.gz  moving_labels/*.nii.gz  fixed_labels/*.nii.gz
      val/   ...
      test/  ...

Files are paired by sorted filename. Labels may be 3D (prostate only) or 4D with channels last:
channel 0 = prostate gland (or the organ, e.g. kidney), channels 1.. = landmarks that correspond
between the two modalities.

If there is no ``val/`` folder, a validation set is held out of ``train/`` by patient
(``split_train_val``), so left/right kidneys of one patient never sit on both sides.
"""

from __future__ import annotations

import glob
import os
import random
import re

import torch
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Resized,
    ResizeWithPadOrCropd,
    ScaleIntensityd,
    ScaleIntensityRanged,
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
    return [{**{k: files[k][i] for k in KEYS}, "case": _case_id(files["fixed"][i])} for i in range(n["moving"])]


def _case_id(path: str) -> str:
    return os.path.basename(path).split(".nii")[0]


def _patient_id(case: str) -> str:
    """'206L' -> '206': cases that differ only by a trailing side letter belong to one patient."""
    return re.sub(r"[LR]$", "", case)


def split_train_val(pairs: list[dict], val_fraction: float = 0.1, val_cases: list[str] | None = None, seed: int = 0):
    """Hold out whole patients from the training pairs (used when the dataset has no val/ folder)."""
    if val_cases:
        held = set(val_cases)
    else:
        patients = sorted({_patient_id(p["case"]) for p in pairs})
        k = max(1, round(val_fraction * len(patients)))
        held_p = set(random.Random(seed).sample(patients, k))
        held = {p["case"] for p in pairs if _patient_id(p["case"]) in held_p}
    return [p for p in pairs if p["case"] not in held], [p for p in pairs if p["case"] in held]


def get_transforms(
    img_size: int | None = 128,
    normalize: str = "minmax",
    spatial: str = "padcrop",
    moving_window: tuple[float, float] | None = None,
) -> Compose:
    """Load, normalise and bring to an ``img_size`` cube.

    spatial: ``padcrop`` keeps the voxel size and pads/crops around the centre (original behaviour);
        ``resample`` resizes the whole volume to the cube (area-averaging when shrinking, so a
        landmark sphere keeps its centroid), which changes the voxel size and updates the affine.
    moving_window: clip the moving image to this intensity range before scaling, e.g. a CT
        soft-tissue window (-160, 240) HU, so min-max scaling does not squash the organ contrast.
    """
    t = [LoadImaged(KEYS, image_only=True), EnsureChannelFirstd(KEYS)]
    if normalize == "minmax":
        if moving_window is not None:
            t.append(ScaleIntensityRanged("moving", *moving_window, 0.0, 1.0, clip=True))
            t.append(ScaleIntensityd("fixed", minv=0.0, maxv=1.0))
        else:
            t.append(ScaleIntensityd(("moving", "fixed"), minv=0.0, maxv=1.0))
    if img_size:
        if spatial == "resample":
            t.append(Resized(KEYS, spatial_size=(img_size,) * 3, mode="area"))
        else:
            t.append(ResizeWithPadOrCropd(KEYS, spatial_size=(img_size,) * 3))
    t.append(EnsureTyped(("moving", "fixed"), dtype=torch.float32, track_meta=True))
    # labels are cached as float16 to halve RAM (8 channels per volume); cast with .float() on the GPU
    t.append(EnsureTyped(("moving_label", "fixed_label"), dtype=torch.float16, track_meta=True))
    return Compose(t)


def get_pairs(data_dir: str, split: str, val_fraction: float = 0.1, val_cases=None, seed: int = 0) -> list[dict]:
    """Pairs for train / val / test; falls back to a patient-wise split of train/ if val/ is missing."""
    if split in ("train", "val") and not os.path.isdir(os.path.join(data_dir, "val")):
        tr, va = split_train_val(find_pairs(data_dir, "train"), val_fraction, val_cases, seed)
        return tr if split == "train" else va
    return find_pairs(data_dir, split)


def get_loader(data_dir, split, img_size=128, normalize="minmax", batch_size=1, shuffle=False, num_workers=4,
               cache_rate=1.0, spatial="padcrop", moving_window=None, val_fraction=0.1, val_cases=None, seed=0):
    pairs = get_pairs(data_dir, split, val_fraction, val_cases, seed)
    ds = CacheDataset(pairs, get_transforms(img_size, normalize, spatial, moving_window), cache_rate=cache_rate, num_workers=num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers if cache_rate < 1 else 0)


def labels_to_index(label: torch.Tensor) -> torch.Tensor:
    """(B, L, D, H, W) binary channels -> (B, 1, D, H, W) index map: 0 bg, 1 prostate, 1 + l for landmark l."""
    idx = torch.zeros_like(label[:, :1], dtype=torch.long)
    for c in range(label.shape[1]):
        idx[label[:, c : c + 1] > 0.5] = c + 1
    return idx
