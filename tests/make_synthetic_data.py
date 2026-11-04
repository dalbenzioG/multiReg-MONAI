"""Write a small synthetic MR/TRUS dataset in the expected folder layout, for testing the pipeline.

The "TRUS" is the "MR" warped by a known smooth deformation, with inverted, non-linear intensities and
speckle, so the pair is multi-modal and the correct answer is known. Labels: channel 0 = "prostate"
ellipsoid, channels 1-3 = small landmark spheres inside it.

    python tests/make_synthetic_data.py --out synthetic_data --size 64
"""

import argparse
import os
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from monai.networks.blocks import Warp  # noqa: E402


def smooth_noise(shape, sigma, rng):
    x = torch.from_numpy(rng.standard_normal((1, 3, *shape)).astype(np.float32))
    k = int(3 * sigma) * 2 + 1
    g = torch.exp(-((torch.arange(k) - k // 2) ** 2) / (2 * sigma**2)); g = g / g.sum()
    for d in range(3):
        shape_k = [1, 1, 1, 1, 1]; shape_k[2 + d] = k
        x = F.conv3d(x.reshape(3, 1, *shape), g.view(shape_k), padding=[k // 2 if i == d else 0 for i in range(3)]).reshape(1, 3, *shape)
    return x / x.abs().max()


def make_case(size, rng):
    zz, yy, xx = np.meshgrid(*[np.linspace(-1, 1, size)] * 3, indexing="ij")
    c = rng.uniform(-0.1, 0.1, 3)
    r = rng.uniform(0.35, 0.5, 3)
    prostate = (((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2) < 1
    lms = []
    for _ in range(3):
        p = c + rng.uniform(-0.5, 0.5, 3) * r
        lms.append(((zz - p[0]) ** 2 + (yy - p[1]) ** 2 + (xx - p[2]) ** 2) < 0.07**2)
    tex = smooth_noise((size,) * 3, 2.0, rng)[0, 0].numpy()
    mr = 0.3 + 0.4 * prostate + 0.15 * tex + 0.3 * np.any(lms, 0)
    labels = np.stack([prostate, *lms]).astype(np.float32)
    ddf = smooth_noise((size,) * 3, 6.0, rng) * 4.0 + torch.tensor(rng.uniform(-3, 3, 3), dtype=torch.float32).view(1, 3, 1, 1, 1)
    w = Warp("bilinear", "zeros")
    mr_t = torch.from_numpy(mr.astype(np.float32))[None, None]
    us = w(mr_t, ddf)[0, 0].numpy()
    us = (1 - us) ** 2 * rng.gamma(4, 0.25, us.shape)  # inverted, non-linear, speckle
    lab_us = (w(torch.from_numpy(labels)[None], ddf)[0].numpy() > 0.5).astype(np.float32)
    return mr.astype(np.float32), us.astype(np.float32), labels, lab_us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=8)
    ap.add_argument("--n-val", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    aff = np.diag([0.8, 0.8, 0.8, 1.0])
    for split, n in (("train", a.n_train), ("val", a.n_val), ("test", a.n_val)):
        for f in ("moving_images", "fixed_images", "moving_labels", "fixed_labels"):
            os.makedirs(os.path.join(a.out, split, f), exist_ok=True)
        dices = []
        for i in range(n):
            mr, us, lm, lu = make_case(a.size, rng)
            name = f"case{i:03d}.nii.gz"
            for arr, f in ((mr, "moving_images"), (us, "fixed_images"), (np.moveaxis(lm, 0, -1), "moving_labels"), (np.moveaxis(lu, 0, -1), "fixed_labels")):
                nib.save(nib.Nifti1Image(arr, aff), os.path.join(a.out, split, f, name))
            dices.append(2 * (lm[0] * lu[0]).sum() / (lm[0].sum() + lu[0].sum()))
        print(f"{split}: {n} pairs, prostate Dice before registration {np.mean(dices):.3f}")


if __name__ == "__main__":
    main()
