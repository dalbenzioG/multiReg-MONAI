"""Train ProMA-Net (MONAI port), its self-attention variant, or the CLIP-style network.

    python train.py --data-dir /path/to/data --model promanet       # original WSCMA
    python train.py --data-dir /path/to/data --model promanet-self  # self-attention only
    python train.py --data-dir /path/to/data --model clipreg        # CLIP-style + correlation

Defaults follow the official ProMA-Net code (lr 1e-4, image-loss weight 0.5, smoothness 0.3 with the
VoxelMorph gradient penalty, Dice 1.0, 128^3 input, batch size 1) with the MSPN-MIND loss switched on.

GradICON (``--gradicon-weight LAMBDA``, as in uniGradICON): the network also registers fixed -> moving,
the image, Dice and smoothness terms become the mean of both directions, and LAMBDA times the
gradient inverse-consistency loss is added. uniGradICON uses LAMBDA = 1.5 and no smoothness term.

ContraReg (``--contrareg-weight W --contrareg-ae DIR``, as in uniGradICON's ContraReg branch): a learned
similarity, PatchNCE between the fixed image and the warped moving image through frozen per-modality
autoencoders (pretrain them with scripts/pretrain_contrareg_ae.py). Works with every model.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceLoss, DiffusionLoss, GlobalMutualInformationLoss, LocalNormalizedCrossCorrelationLoss
from monai.networks.blocks import Warp

from reg import MODELS, build_model
from reg.contrareg import ContraRegLoss, load_autoencoder
from reg.data import get_loader, labels_to_index
from reg.losses import (
    CrossModalSupConLoss,
    DenseCLIPLoss,
    GradICONLoss,
    MultiScaleMINDContrastiveLoss,
    VoxelMorphGradLoss,
    warp_embedding,
)
from reg.metrics import dice, folding_fraction, landmark_tre, voxel_spacing


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--model", choices=MODELS, default="promanet")
    p.add_argument("--out-dir", default=None, help="default: runs/<model>-<timestamp>")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--steps-per-epoch", type=int, default=None, help="default: one pass over the training set")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=128, help="pad/crop volumes to this cube (0 = keep size)")
    p.add_argument("--spatial", choices=["padcrop", "resample"], default="padcrop",
                   help="padcrop: keep voxel size, pad/crop around the centre; resample: resize the whole volume to --img-size")
    p.add_argument("--normalize", choices=["minmax", "none"], default="minmax")
    p.add_argument("--moving-window", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                   help="clip the moving image to this range before scaling (e.g. CT soft tissue: -160 240)")
    p.add_argument("--val-fraction", type=float, default=0.15, help="patients held out of train/ when there is no val/ folder")
    p.add_argument("--val-cases", nargs="*", default=None, help="explicit validation cases (overrides --val-fraction)")
    p.add_argument("--image-loss", choices=["mind", "ncc", "mi", "mse"], default="mind")
    p.add_argument("--image-weight", type=float, default=0.5)
    p.add_argument("--mind-weights", choices=["learned", "fixed"], default="learned",
                   help="fixed = exactly what the original code does (its 'learnable' weights never reach the optimizer)")
    p.add_argument("--smooth-loss", choices=["vxm", "diffusion"], default="vxm")
    p.add_argument("--smooth-weight", type=float, default=0.3)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--integrate-steps", type=int, default=0, help=">0: diffeomorphic (scaling and squaring)")
    p.add_argument("--gradicon-weight", type=float, default=0.0,
                   help="lambda of the GradICON loss (uniGradICON: 1.5); >0 also trains the reverse direction")
    # CLIP-style feature losses (clipreg only)
    p.add_argument("--clip-weight", type=float, default=0.1)
    p.add_argument("--clip-warmup-epochs", type=int, default=50,
                   help="blend from label-supervised contrast (epoch 0) to warp-based CLIP loss (after warm-up)")
    p.add_argument("--clip-temperature", type=float, default=0.07)
    p.add_argument("--clip-samples", type=int, default=512)
    p.add_argument("--clip-through-flow", action="store_true",
                   help="let the CLIP loss also push the deformation (default: it only trains the encoders/heads)")
    # ContraReg learned similarity (any model)
    p.add_argument("--contrareg-weight", type=float, default=0.0, help="weight of the ContraReg PatchNCE loss (0 = off)")
    p.add_argument("--contrareg-ae", default="runs/contrareg_ae", help="folder with moving_encoder.ckpt and fixed_encoder.ckpt")
    p.add_argument("--contrareg-patches", type=int, default=512)
    p.add_argument("--contrareg-temperature", type=float, default=0.07)
    p.add_argument("--contrareg-bidirectional", action="store_true", help="average both NCE directions (as in the paper)")
    p.add_argument("--contrareg-roi", choices=["fixed-mask", "none"], default="fixed-mask",
                   help="sample positions inside the fixed organ mask (uniGradICON: contrareg_roi_patches)")
    # system
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--use-checkpoint", action="store_true", help="gradient checkpointing (less GPU memory)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--cache-rate", type=float, default=1.0)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def make_image_loss(args):
    if args.image_loss == "mind":
        loss = MultiScaleMINDContrastiveLoss(learnable=args.mind_weights == "learned")
        return loss, lambda fixed, warped: loss(fixed, warped)
    if args.image_loss == "ncc":
        loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=3, kernel_size=9)
    elif args.image_loss == "mi":
        loss = GlobalMutualInformationLoss()
    else:
        loss = torch.nn.MSELoss()
    return loss, lambda fixed, warped: loss(warped, fixed)


@torch.no_grad()
def validate(model, loader, device, warp):
    model.eval()
    dices, tres, folds = [], [], []
    for batch in loader:
        mov, fix = batch["moving"].to(device), batch["fixed"].to(device)
        ml, fl = batch["moving_label"].to(device).float(), batch["fixed_label"].to(device).float()
        _, ddf = model(mov, fix)
        wl = warp(ml, ddf)
        for i in range(mov.shape[0]):
            dices.append(dice(wl[i, 0], fl[i, 0]))
            tres += landmark_tre(wl[i], fl[i], voxel_spacing(batch["fixed"].affine[i]))
        folds.append(folding_fraction(ddf))
    model.train()
    return {
        "dice": float(np.nanmean(dices)),
        "tre_mm": float(np.mean(tres)) if tres else float("nan"),
        "n_landmarks": len(tres),
        "fold_frac": float(np.mean(folds)),
    }


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = args.out_dir or os.path.join("runs", f"{args.model}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    device = torch.device(args.device)

    size = args.img_size or None
    data_kw = dict(spatial=args.spatial, moving_window=args.moving_window, val_fraction=args.val_fraction,
                   val_cases=args.val_cases, seed=args.seed)
    train_loader = get_loader(args.data_dir, "train", size, args.normalize, args.batch_size, True, args.num_workers, args.cache_rate, **data_kw)
    val_loader = get_loader(args.data_dir, "val", size, args.normalize, 1, False, args.num_workers, args.cache_rate, **data_kw)
    print("validation cases:", [d["case"] for d in val_loader.dataset.data])

    model = build_model(args.model, args.integrate_steps, args.use_checkpoint).to(device)
    img_loss_mod, image_loss = make_image_loss(args)
    img_loss_mod.to(device)
    smooth = VoxelMorphGradLoss("l2", 2.0) if args.smooth_loss == "vxm" else DiffusionLoss()
    dice_loss = DiceLoss(smooth_nr=1e-5, smooth_dr=1e-5)
    warp = Warp("bilinear", "zeros")
    clip_loss, supcon = DenseCLIPLoss(args.clip_samples, args.clip_temperature), CrossModalSupConLoss()
    gradicon = GradICONLoss() if args.gradicon_weight > 0 else None
    contrareg = None
    if args.contrareg_weight > 0:
        contrareg = ContraRegLoss(load_autoencoder(os.path.join(args.contrareg_ae, "moving_encoder.ckpt")),
                                  load_autoencoder(os.path.join(args.contrareg_ae, "fixed_encoder.ckpt")),
                                  num_patches=args.contrareg_patches, temperature=args.contrareg_temperature,
                                  bidirectional=args.contrareg_bidirectional).to(device)
    params = list(model.parameters()) + [p for p in img_loss_mod.parameters() if p.requires_grad]
    if contrareg is not None:
        params += list(contrareg.projectors.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start, best = 0, None
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if "image_loss" in ck:
            img_loss_mod.load_state_dict(ck["image_loss"])
        if contrareg is not None and "contrareg" in ck:
            contrareg.load_state_dict(ck["contrareg"])
        start, best = ck["epoch"] + 1, ck.get("best")
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val pairs, device {device}")

    log_path = os.path.join(out, "log.csv")
    new_log = not os.path.exists(log_path)
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["epoch", "loss", "image", "smooth", "dice_loss", "feature", "gradicon", "contrareg", "val_dice", "val_tre_mm", "val_fold_frac", "sec"])

    for epoch in range(start, args.epochs):
        t0 = time.time()
        sums = np.zeros(7)
        n = 0
        mix = min(1.0, epoch / max(1, args.clip_warmup_epochs))  # 0 = all SupCon, 1 = all CLIP
        it = iter(train_loader)
        steps = args.steps_per_epoch or len(train_loader)
        for _ in range(steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader); batch = next(it)
            mov, fix = batch["moving"].to(device), batch["fixed"].to(device)
            ml, fl = batch["moving_label"].to(device).float(), batch["fixed_label"].to(device).float()
            with torch.autocast(device.type, enabled=args.amp and device.type == "cuda"):
                if args.model in ("clipreg", "siamese-mind"):
                    warped, ddf, aux = model(mov, fix, return_aux=True)
                else:
                    warped, ddf = model(mov, fix)
                if gradicon is not None:  # backward direction: register the fixed image to the moving one
                    warped_b, ddf_b = model(fix, mov, reverse=True)[:2]
            warped, ddf = warped.float(), ddf.float()
            l_img = image_loss(fix, warped)
            l_smooth = smooth(ddf)
            l_dice = dice_loss(warp(ml[:, :1], ddf), fl[:, :1])
            l_icon = torch.zeros((), device=device)
            l_cr = torch.zeros((), device=device)
            if contrareg is not None:
                roi_f = fl[:, :1] if args.contrareg_roi == "fixed-mask" else None
                l_cr = contrareg(fix, warped, "fixed", "moving", roi_f)
                if gradicon is not None:  # backward direction: CT is fixed, warped US is compared with it
                    roi_m = ml[:, :1] if args.contrareg_roi == "fixed-mask" else None
                    l_cr = 0.5 * (l_cr + contrareg(mov, warped_b.float(), "moving", "fixed", roi_m))
            if gradicon is not None:
                warped_b, ddf_b = warped_b.float(), ddf_b.float()
                l_img = 0.5 * (l_img + image_loss(mov, warped_b))
                l_smooth = 0.5 * (l_smooth + smooth(ddf_b))
                l_dice = 0.5 * (l_dice + dice_loss(warp(fl[:, :1], ddf_b), ml[:, :1]))
                l_icon = gradicon(ddf, ddf_b)
            loss = args.image_weight * l_img + args.smooth_weight * l_smooth + args.dice_weight * l_dice
            loss = loss + args.gradicon_weight * l_icon + args.contrareg_weight * l_cr
            l_feat = torch.zeros((), device=device)
            if args.model in ("clipreg", "siamese-mind"):
                lab_m, lab_f = labels_to_index(ml), labels_to_index(fl)
                for lvl in aux["emb_fixed"]:
                    ef, em = aux["emb_fixed"][lvl].float(), aux["emb_moving"][lvl].float()
                    sc = supcon(ef, em, lab_f, lab_m) if mix < 1 else 0.0
                    cl = 0.0
                    if mix > 0:
                        ew = warp_embedding(em, ddf if args.clip_through_flow else ddf.detach())
                        focus = F.max_pool3d(F.interpolate(fl[:, :1], size=ef.shape[2:], mode="trilinear"), 3, 1, 1)
                        cl = clip_loss(ef, ew, focus)
                    l_feat = l_feat + ((1 - mix) * sc + mix * cl) / len(aux["emb_fixed"])
                loss = loss + args.clip_weight * l_feat
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sums += np.array([loss.item(), l_img.item(), l_smooth.item(), l_dice.item(), l_feat.item(), l_icon.item(), l_cr.item()])
            n += 1
        sums /= max(n, 1)
        row = [epoch, *sums.round(5)]
        msg = f"epoch {epoch + 1}/{args.epochs}  loss {sums[0]:.4f} (img {sums[1]:.4f} smooth {sums[2]:.4f} dice {sums[3]:.4f} feat {sums[4]:.4f} gradicon {sums[5]:.4f} contrareg {sums[6]:.4f})"
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            v = validate(model, val_loader, device, warp)
            row += [round(v["dice"], 4), round(v["tre_mm"], 3), round(v["fold_frac"], 5)]
            msg += f"  | val Dice {v['dice']:.4f}  TRE {v['tre_mm']:.2f} mm ({v['n_landmarks']} lm)  folds {100 * v['fold_frac']:.3f}%"
            score = v["tre_mm"] if v["n_landmarks"] else -v["dice"]  # lower is better
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "image_loss": img_loss_mod.state_dict(),
                  "epoch": epoch, "args": vars(args), "val": v}
            if contrareg is not None:
                ck["contrareg"] = contrareg.state_dict()
            if best is None or score < best:
                best = score
                ck["best"] = best
                torch.save(ck, os.path.join(out, "best.pt"))
                msg += "  * best"
            ck["best"] = best
            torch.save(ck, os.path.join(out, "last.pt"))
        else:
            row += ["", "", ""]
        row.append(round(time.time() - t0, 1))
        writer.writerow(row); log.flush()
        print(msg + f"  [{time.time() - t0:.0f}s]", flush=True)
    log.close()


if __name__ == "__main__":
    main()
