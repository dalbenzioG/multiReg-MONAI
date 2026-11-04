"""Sanity check that each network can learn: overfit one synthetic multi-modal pair.

    python tests/test_overfit.py --model clipreg --steps 150

Passes if the prostate Dice after training is clearly above the Dice before registration.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_synthetic_data import make_case  # noqa: E402
from monai.losses import DiceLoss  # noqa: E402
from monai.networks.blocks import Warp  # noqa: E402

from reg import MODELS, build_model  # noqa: E402
from reg.losses import MultiScaleMINDContrastiveLoss, VoxelMorphGradLoss  # noqa: E402
from reg.metrics import dice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="clipreg")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    torch.manual_seed(0)
    mr, us, lm, lu = make_case(a.size, np.random.default_rng(1))
    mov, fix = torch.from_numpy(mr)[None, None], torch.from_numpy(us)[None, None]
    fix = (fix - fix.min()) / (fix.max() - fix.min())
    ml, fl = torch.from_numpy(lm)[None], torch.from_numpy(lu)[None]
    model = build_model(a.model)
    mind, smooth, dl, warp = MultiScaleMINDContrastiveLoss(), VoxelMorphGradLoss(), DiceLoss(), Warp("bilinear", "zeros")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    before = dice(ml[0, 0], fl[0, 0])
    for step in range(a.steps):
        warped, ddf = model(mov, fix)
        loss = 0.5 * mind(fix, warped) + 0.3 * smooth(ddf) + dl(warp(ml[:, :1], ddf), fl[:, :1])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % max(1, a.steps // 5) == 0 or step == a.steps - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}  Dice {dice(warp(ml[:, :1], ddf.detach())[0, 0], fl[0, 0]):.3f}")
    with torch.no_grad():
        _, ddf = model(mov, fix)
    after = dice(warp(ml[:, :1], ddf)[0, 0], fl[0, 0])
    ok = after > before + 0.05
    print(f"\n{a.model}: prostate Dice {before:.3f} -> {after:.3f}  [{'PASS' if ok else 'FAIL'}]")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
