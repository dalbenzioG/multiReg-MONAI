"""Register one MR volume to one TRUS volume with a trained checkpoint.

    python register.py --checkpoint runs/clipreg-.../best.pt --moving mr.nii.gz --fixed trus.nii.gz \
        --moving-label mr_label.nii.gz --out-dir results/case01

Writes, on the fixed (TRUS) image grid:
    moved.nii.gz        warped MR
    moved_label.nii.gz  warped MR label (if given)
    ddf.nii.gz          displacement field, voxels, shape (D, H, W, 3)
"""

from __future__ import annotations

import argparse
import os

import nibabel as nib
import numpy as np
import torch
from monai.networks.blocks import Warp
from monai.transforms import Compose, EnsureChannelFirst, LoadImage, ResizeWithPadOrCrop, ScaleIntensity

from reg import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--moving", required=True, help="MR image")
    p.add_argument("--fixed", required=True, help="TRUS image")
    p.add_argument("--moving-label", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    ck = torch.load(a.checkpoint, map_location=a.device, weights_only=False)
    targs = ck["args"]
    model = build_model(targs["model"], targs.get("integrate_steps", 0)).to(a.device).eval()
    model.load_state_dict(ck["model"])

    load = Compose([LoadImage(image_only=True), EnsureChannelFirst()])
    fixed_raw = load(a.fixed)
    orig_shape = tuple(fixed_raw.shape[1:])
    size = targs.get("img_size") or None
    pad = ResizeWithPadOrCrop((size,) * 3) if size else (lambda x: x)
    if size and any(s > size for s in orig_shape):
        print(f"warning: fixed image {orig_shape} is larger than the training size {size}; the outside is cropped away")
    norm = ScaleIntensity(0.0, 1.0) if targs.get("normalize", "minmax") == "minmax" else (lambda x: x)

    def prep(path, is_image=True):
        x = load(path)
        x = norm(x) if is_image else x
        return pad(x).float().unsqueeze(0).to(a.device)

    mov, fix = prep(a.moving), prep(a.fixed)
    with torch.no_grad():
        moved, ddf = model(mov, fix)
        outputs = {"moved": moved}
        if a.moving_label:
            outputs["moved_label"] = Warp("bilinear", "zeros")(prep(a.moving_label, False), ddf)
        outputs["ddf"] = ddf

    unpad = ResizeWithPadOrCrop(orig_shape) if size else (lambda x: x)
    affine = np.asarray(fixed_raw.affine)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, t in outputs.items():
        arr = unpad(t[0].cpu()).numpy()
        if name == "moved_label":
            arr = (arr > 0.5).astype(np.uint8)
        arr = arr[0] if arr.shape[0] == 1 else np.moveaxis(arr, 0, -1)
        nib.save(nib.Nifti1Image(arr, affine), os.path.join(a.out_dir, f"{name}.nii.gz"))
        print("saved", os.path.join(a.out_dir, f"{name}.nii.gz"), arr.shape)


if __name__ == "__main__":
    main()
