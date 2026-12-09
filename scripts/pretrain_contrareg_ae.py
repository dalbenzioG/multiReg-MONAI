"""Pretrain the two ContraReg autoencoders (one per modality) on the training images.

    python scripts/pretrain_contrareg_ae.py --data-dir /path/to/data --out-dir runs/contrareg_ae \
        --spatial resample --img-size 128 --moving-window -160 240

Uses exactly the training preprocessing and the training split (the validation patients are held
out the same way as in train.py), and the ContraReg / uniGradICON recipe: L1 + alpha * local NCC
(alpha 1.0 for the moving modality, 0.5 for US). Writes ``moving_encoder.ckpt`` and ``fixed_encoder.ckpt``.
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F
from monai.losses import LocalNormalizedCrossCorrelationLoss

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from reg.contrareg import AutoEncoder3D, save_autoencoder  # noqa: E402
from reg.data import get_loader  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="runs/contrareg_ae")
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--spatial", default="resample")
    p.add_argument("--moving-window", type=float, nargs=2, default=None)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--alpha-moving", type=float, default=1.0)
    p.add_argument("--alpha-fixed", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device(a.device)
    loader = get_loader(a.data_dir, "train", a.img_size, "minmax", 1, True, 4, 1.0, spatial=a.spatial,
                        moving_window=a.moving_window, val_fraction=a.val_fraction, seed=a.seed)
    lncc = LocalNormalizedCrossCorrelationLoss(spatial_dims=3, kernel_size=9)
    for key, alpha in (("moving", a.alpha_moving), ("fixed", a.alpha_fixed)):
        model = AutoEncoder3D().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        for ep in range(a.epochs):
            t0, tot = time.time(), 0.0
            for batch in loader:
                x = batch[key].to(dev).as_tensor()
                rec, _ = model(x)
                loss = F.l1_loss(rec, x) + alpha * lncc(rec, x)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            if ep % 10 == 0 or ep == a.epochs - 1:
                print(f"{key} encoder  epoch {ep + 1}/{a.epochs}  loss {tot / len(loader):.4f}  [{time.time() - t0:.0f}s]", flush=True)
        save_autoencoder(model.cpu(), os.path.join(a.out_dir, f"{key}_encoder.ckpt"), modality=key, epochs=a.epochs,
                         img_size=a.img_size, spatial=a.spatial, moving_window=a.moving_window, alpha=alpha)
        print("saved", os.path.join(a.out_dir, f"{key}_encoder.ckpt"))


if __name__ == "__main__":
    main()
