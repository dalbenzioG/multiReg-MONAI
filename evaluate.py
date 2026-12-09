"""Evaluate several trained models on the same cases and draw like-for-like registration figures.

    python evaluate.py --data-dir /path/to/data --split test --out-dir results/kidney \
        --run ProMA-Net=runs/promanet-.../best.pt --run "CLIP-Reg + GradICON"=runs/clipreg-gi/best.pt

Every method sees exactly the same pairs, preprocessing (taken from the checkpoints, which must
agree), slices and colour scales. "Initial" (no deformable registration) is always included as the
reference row. Writes:

  metrics_per_case.csv   one row per (method, case): Dice, TRE (all landmarks and a subset), folding, |J| spread
  summary.md             mean +- std per method
  boxplots.png           TRE and Dice per method
  gallery_<plane>.png    rows = methods, columns = cases: fixed image with fixed (green) and warped (red) contours
  case_<id>.png          one case, rows = methods: contours in 3 planes, checkerboard, landmarks, grid + Jacobian
  field_<id>.png         clean view zoomed on the organ, rows = methods: fixed image, warped moving,
                         displacement field (magnitude in mm + arrows) and Jacobian determinant
"""

from __future__ import annotations

import argparse
import csv
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from monai.networks.blocks import Warp  # noqa: E402

from reg import build_model  # noqa: E402
from reg.data import get_loader  # noqa: E402
from reg.metrics import _centroid, dice, voxel_spacing  # noqa: E402

warnings.filterwarnings("ignore", message=".*grid_sample.*")
PREP_KEYS = ("img_size", "spatial", "normalize", "moving_window")
PLANES = {"axial": 2, "coronal": 1, "sagittal": 0}  # plane name -> array axis held fixed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--run", action="append", default=[], metavar="NAME=CHECKPOINT", help="repeat for each method")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--landmark-subset", type=int, nargs="*", default=[3, 4, 5],
                   help="label channels reported separately (TRUSTED paper subset: lateral border, superior and inferior pole)")
    p.add_argument("--vis-cases", nargs="*", default=None, help="cases for the figures (default: 4 spread over the initial-TRE range)")
    p.add_argument("--gallery-plane", default="coronal", choices=list(PLANES))
    p.add_argument("--fig-methods", nargs="*", default=None, help="methods shown in field_<case>.png (default: all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # used only when no run is given (initial alignment only)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--spatial", default="resample")
    p.add_argument("--moving-window", type=float, nargs=2, default=None)
    return p.parse_args(argv)


def jacobian_det(ddf: torch.Tensor) -> torch.Tensor:
    """(1, 3, D, H, W) voxel ddf -> (D, H, W) Jacobian determinant of x + ddf(x)."""
    jac = torch.stack([torch.gradient(ddf, dim=d + 2)[0] for d in range(3)], dim=2)[0]  # (3, 3, D, H, W)
    jac = jac + torch.eye(3, device=ddf.device).view(3, 3, 1, 1, 1)
    return torch.det(jac.permute(2, 3, 4, 0, 1))


def landmarks(lab: torch.Tensor) -> dict[int, np.ndarray]:
    """Centroid (voxels) of every non-empty landmark channel (1..L-1)."""
    out = {}
    for c in range(1, lab.shape[0]):
        cen = _centroid(lab[c].float())
        if cen is not None:
            out[c] = cen.cpu().numpy()
    return out


def load_runs(specs, device):
    runs, prep = [], None
    for spec in specs:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        a = ck["args"]
        p = {k: (tuple(a[k]) if isinstance(a.get(k), list) else a.get(k)) for k in PREP_KEYS}
        if prep is not None and p != prep:
            raise SystemExit(f"{name}: preprocessing {p} differs from the other runs {prep}; the comparison would not be fair")
        prep = p
        model = build_model(a["model"], a.get("integrate_steps", 0)).to(device).eval()
        model.load_state_dict(ck["model"])
        runs.append((name, model))
        print(f"{name}: {a['model']}, epoch {ck['epoch'] + 1}, gradicon {a.get('gradicon_weight', 0)}, val {ck.get('val')}")
    return runs, prep


def contour(ax, m2d, color, lw=1.0):
    if m2d.max() > 0.5 and m2d.min() < 0.5:
        ax.contour(m2d, levels=[0.5], colors=color, linewidths=lw)


def sl(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """2D slice shown with the first remaining axis vertical (rotated so it reads like a scan)."""
    return np.rot90(np.take(vol, idx, axis=axis))


def main(argv=None):
    a = parse_args(argv)
    dev = torch.device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    runs, prep = load_runs(a.run, dev)
    if prep is None:
        prep = {"img_size": a.img_size, "spatial": a.spatial, "normalize": "minmax",
                "moving_window": tuple(a.moving_window) if a.moving_window else None}
    loader = get_loader(a.data_dir, a.split, prep["img_size"], prep["normalize"] or "minmax", 1, False, 0, 1.0,
                        spatial=prep["spatial"] or "padcrop", moving_window=prep["moving_window"])
    warp = Warp("bilinear", "zeros")
    methods = ["Initial"] + [n for n, _ in runs]
    rows, cache = [], {}
    sub = set(a.landmark_subset)

    with torch.no_grad():
        for batch in loader:
            case = batch["case"][0]
            mov, fix = batch["moving"].to(dev), batch["fixed"].to(dev)
            ml, fl = batch["moving_label"].to(dev).float(), batch["fixed_label"].to(dev).float()
            sp = voxel_spacing(batch["fixed"].affine[0]).numpy()
            lf = landmarks(fl[0])
            cache[case] = {"fixed": fix[0, 0].cpu().numpy(), "fixed_label": fl[0, 0].cpu().numpy(), "lm_fixed": lf,
                           "spacing": sp, "methods": {}}
            for name in methods:
                if name == "Initial":
                    ddf = torch.zeros(1, 3, *fix.shape[2:], device=dev)
                else:
                    model = dict(runs)[name]
                    ddf = model(mov, fix)[1].float()
                wl = warp(ml, ddf)
                lw = landmarks(wl[0])
                err = {c: float(np.linalg.norm((lw[c] - lf[c]) * sp)) for c in lf if c in lw}
                det = jacobian_det(ddf)
                logj = torch.log(det.clamp_min(1e-6))
                rows.append({
                    "method": name, "case": case,
                    "dice": dice(wl[0, 0], fl[0, 0]),
                    "tre_mm": np.mean(list(err.values())) if err else np.nan,
                    "tre_subset_mm": np.mean([e for c, e in err.items() if c in sub]) if any(c in sub for c in err) else np.nan,
                    "n_landmarks": len(err),
                    "fold_pct": float((det <= 0).float().mean()) * 100,
                    "std_log_jac": float(logj.std()),
                })
                cache[case]["methods"][name] = {
                    "warped": warp(mov, ddf)[0, 0].cpu().numpy(), "warped_label": wl[0, 0].cpu().numpy(),
                    "ddf": ddf[0].cpu().numpy(), "det": det.cpu().numpy(), "lm": lw,
                }
            print(case, "  ".join(f"{r['method']}: Dice {r['dice']:.3f} TRE {r['tre_mm']:.2f}" for r in rows[-len(methods):]), flush=True)

    # ---------------------------------------------------------------- tables
    keys = ["method", "case", "dice", "tre_mm", "tre_subset_mm", "n_landmarks", "fold_pct", "std_log_jac"]
    with open(os.path.join(a.out_dir, "metrics_per_case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    lines = [f"Split `{a.split}`, {len(cache)} cases, preprocessing {prep}.", "",
             "| Method | Dice | TRE all (mm) | TRE subset " + str(sorted(sub)) + " (mm) | Folding (%) | std log|J| |",
             "|---|---|---|---|---|---|"]
    summary = {}
    for m in methods:
        r = [x for x in rows if x["method"] == m]

        def ms(k):
            v = np.array([x[k] for x in r], float)
            return np.nanmean(v), np.nanstd(v)
        summary[m] = {k: ms(k) for k in ("dice", "tre_mm", "tre_subset_mm", "fold_pct", "std_log_jac")}
        s = summary[m]
        lines.append(f"| {m} | {s['dice'][0]:.3f} ± {s['dice'][1]:.3f} | {s['tre_mm'][0]:.2f} ± {s['tre_mm'][1]:.2f} | "
                     f"{s['tre_subset_mm'][0]:.2f} ± {s['tre_subset_mm'][1]:.2f} | {s['fold_pct'][0]:.3f} | {s['std_log_jac'][0]:.3f} |")
    open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------------------------------------------------------- box plots
    fig, axs = plt.subplots(1, 2, figsize=(4 + 1.3 * len(methods), 4))
    for ax, k, title in [(axs[0], "tre_mm", "TRE, all landmarks (mm)  lower = better"), (axs[1], "dice", "Kidney Dice  higher = better")]:
        data = [[x[k] for x in rows if x["method"] == m and not np.isnan(x[k])] for m in methods]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks(range(1, len(methods) + 1), methods, rotation=30, ha="right")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "boxplots.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- figures (same cases, slices and scales for all)
    cases = sorted(cache)
    if a.vis_cases:
        vis = [c for c in a.vis_cases if c in cache]
    else:
        init = {x["case"]: x["tre_mm"] for x in rows if x["method"] == "Initial" and not np.isnan(x["tre_mm"])}
        order = sorted(init, key=init.get) or cases
        vis = [order[i] for i in np.unique(np.linspace(0, len(order) - 1, min(4, len(order))).round().astype(int))]

    def centre(case):
        m = cache[case]["fixed_label"]
        idx = np.argwhere(m > 0.5)
        return idx.mean(0).round().astype(int) if len(idx) else np.array(m.shape) // 2

    ax_g = PLANES[a.gallery_plane]
    fig, axs = plt.subplots(len(methods), len(vis), figsize=(2.6 * len(vis), 2.6 * len(methods)), squeeze=False)
    for j, case in enumerate(vis):
        c = centre(case)
        for i, m in enumerate(methods):
            ax = axs[i, j]
            ax.imshow(sl(cache[case]["fixed"], ax_g, c[ax_g]), cmap="gray", vmin=0, vmax=1)
            contour(ax, sl(cache[case]["fixed_label"], ax_g, c[ax_g]), "lime")
            contour(ax, sl(cache[case]["methods"][m]["warped_label"], ax_g, c[ax_g]), "red")
            r = next(x for x in rows if x["method"] == m and x["case"] == case)
            ax.text(2, 10, f"Dice {r['dice']:.3f}\nTRE {r['tre_mm']:.1f} mm", color="yellow", fontsize=7, va="top")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(case, fontsize=10)
            if j == 0:
                ax.set_ylabel(m, fontsize=9)
    fig.suptitle(f"{a.gallery_plane} slice through the fixed kidney centre: fixed (US) with fixed mask (green) "
                 f"and warped moving mask (red)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, f"gallery_{a.gallery_plane}.png"), dpi=150)
    plt.close(fig)

    for case in vis:
        cc = cache[case]
        c = centre(case)
        cols = ["axial", "coronal", "sagittal", "checkerboard (coronal)", "landmarks (coronal, projected)", "grid + Jacobian (coronal)"]
        fig, axs = plt.subplots(len(methods), len(cols), figsize=(2.7 * len(cols), 2.7 * len(methods)), squeeze=False)
        ac = PLANES["coronal"]
        for i, m in enumerate(methods):
            mm = cc["methods"][m]
            for j, pl in enumerate(["axial", "coronal", "sagittal"]):
                ax = axs[i, j]
                k = PLANES[pl]
                ax.imshow(sl(mm["warped"], k, c[k]), cmap="gray", vmin=0, vmax=1)
                contour(ax, sl(cc["fixed_label"], k, c[k]), "lime")
                contour(ax, sl(mm["warped_label"], k, c[k]), "red")
            # checkerboard of fixed US and warped moving
            f2, w2 = sl(cc["fixed"], ac, c[ac]), sl(mm["warped"], ac, c[ac])
            yy, xx = np.indices(f2.shape) // 16
            axs[i, 3].imshow(np.where((yy + xx) % 2 == 0, f2, w2), cmap="gray", vmin=0, vmax=1)
            # landmarks projected onto the coronal plane: fixed (green o) and warped moving (red x)
            ax = axs[i, 4]
            ax.imshow(f2, cmap="gray", vmin=0, vmax=1)
            contour(ax, sl(cc["fixed_label"], ac, c[ac]), "lime", 0.6)
            n0 = cc["fixed"].shape[2]  # rot90 maps (row, col) of the slice to (n0-1-col, row)
            for lm_id, pf in cc["lm_fixed"].items():
                if lm_id not in mm["lm"]:
                    continue
                pw = mm["lm"][lm_id]
                fx, fy = pf[0], n0 - 1 - pf[2]
                wx, wy = pw[0], n0 - 1 - pw[2]
                ax.plot([fx, wx], [fy, wy], color="yellow", lw=0.8)
                ax.plot(fx, fy, "o", mfc="none", mec="lime", ms=5)
                ax.plot(wx, wy, "x", color="red", ms=5)
            # deformation grid on the coronal plane coloured by the Jacobian determinant
            ax = axs[i, 5]
            ax.imshow(sl(mm["det"], ac, c[ac]), cmap="RdBu_r", vmin=0, vmax=2)
            d = mm["ddf"]
            u = np.take(d[0], c[ac], axis=ac)  # displacement along axis 0
            v = np.take(d[2], c[ac], axis=ac)  # displacement along axis 2
            n_a, n_b = u.shape
            ga, gb = np.meshgrid(np.arange(n_a), np.arange(n_b), indexing="ij")
            pa, pb = ga + u, gb + v
            # same rot90 as the images: display x = axis-0 index, display y = n_b - 1 - axis-2 index
            step = 6
            for r_ in range(0, n_a, step):
                ax.plot(pa[r_, :], n_b - 1 - pb[r_, :], color="k", lw=0.4)
            for c_ in range(0, n_b, step):
                ax.plot(pa[:, c_], n_b - 1 - pb[:, c_], color="k", lw=0.4)
            ax.set_xlim(0, n_a - 1); ax.set_ylim(n_b - 1, 0)
            r = next(x for x in rows if x["method"] == m and x["case"] == case)
            axs[i, 0].set_ylabel(f"{m}\nDice {r['dice']:.3f}  TRE {r['tre_mm']:.1f} mm\nfolds {r['fold_pct']:.2f}%", fontsize=8)
            for ax in axs[i]:
                ax.set_xticks([]); ax.set_yticks([])
        for j, t in enumerate(cols):
            axs[0, j].set_title(t, fontsize=9)
        fig.suptitle(f"Case {case}: warped moving (CT) with fixed mask (green) and warped mask (red); "
                     f"Jacobian: blue < 1 < red, 0 = folding", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, f"case_{case}.png"), dpi=130)
        plt.close(fig)
    fig_methods = [m for m in methods if m != "Initial" and (not a.fig_methods or m in a.fig_methods)]
    for case in vis:
        field_figure(cache[case], case, fig_methods, rows, centre(case), os.path.join(a.out_dir, f"field_{case}.png"))
    print("figures for", vis, "->", a.out_dir)


def field_figure(cc, case, methods, rows, c, path, plane="coronal", margin=14, step=4):
    """Zoomed coronal view per method: fixed, warped moving, displacement (mm, arrows), Jacobian."""
    k = PLANES[plane]
    sp = cc["spacing"]
    lab = sl(cc["fixed_label"], k, c[k]) > 0.5
    ys, xs = np.nonzero(lab)
    if len(ys) == 0:
        ys, xs = np.array([0, lab.shape[0] - 1]), np.array([0, lab.shape[1] - 1])
    h = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + margin
    cy, cx = (ys.max() + ys.min()) // 2, (xs.max() + xs.min()) // 2
    y0, y1 = max(cy - h, 0), min(cy + h, lab.shape[0])
    x0, x1 = max(cx - h, 0), min(cx + h, lab.shape[1])
    crop = lambda im: im[y0:y1, x0:x1]  # noqa: E731
    mags = {m: np.sqrt(sum((cc["methods"][m]["ddf"][i] * sp[i]) ** 2 for i in range(3))) for m in methods}
    vmax = max(float(np.percentile(crop(sl(mags[m], k, c[k])), 99)) for m in methods) or 1.0
    n2 = cc["fixed"].shape[2]
    cols = ["Fixed US", "Warped CT", "Displacement (mm)", "Jacobian determinant"]
    fig, axs = plt.subplots(len(methods), 4, figsize=(12, 3.1 * len(methods)), squeeze=False)
    for i, m in enumerate(methods):
        mm = cc["methods"][m]
        f2, w2 = crop(sl(cc["fixed"], k, c[k])), crop(sl(mm["warped"], k, c[k]))
        fl2, wl2 = crop(sl(cc["fixed_label"], k, c[k])), crop(sl(mm["warped_label"], k, c[k]))
        for j, im in enumerate((f2, w2)):
            axs[i, j].imshow(im, cmap="gray", vmin=0, vmax=1)
            contour(axs[i, j], fl2, "lime", 1.5)
            contour(axs[i, j], wl2, "red", 1.5)
        ax = axs[i, 2]
        im = ax.imshow(crop(sl(mags[m], k, c[k])), cmap="magma", vmin=0, vmax=vmax)
        contour(ax, fl2, "white", 0.8)
        # in-plane arrows; display x = axis 0, display y = n2 - 1 - axis 2 (same rot90 as the images)
        d0 = crop(sl(mm["ddf"][0], k, c[k]))
        d2 = crop(sl(mm["ddf"][2], k, c[k]))
        yy, xx = np.mgrid[0:d0.shape[0]:step, 0:d0.shape[1]:step]
        ax.quiver(xx, yy, d0[::step, ::step], -d2[::step, ::step], color="cyan", angles="xy", scale_units="xy",
                  scale=1 / 3, width=0.004, headwidth=3)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax = axs[i, 3]
        det = crop(sl(mm["det"], k, c[k]))
        im = ax.imshow(det, cmap="RdBu_r", vmin=0.5, vmax=1.5)
        if (det <= 0).any():
            ax.contour(det <= 0, levels=[0.5], colors="black", linewidths=1.0)
        contour(ax, fl2, "lime", 0.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        r = next(x for x in rows if x["method"] == m and x["case"] == case)
        axs[i, 0].set_ylabel(f"{m}\nDice {r['dice']:.3f} | TRE {r['tre_mm']:.1f} mm", fontsize=10)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
    for j, t in enumerate(cols):
        axs[0, j].set_title(t, fontsize=11)
    fig.suptitle(f"Case {case}, {plane} slice: green = US kidney, red = warped CT kidney; arrows = in-plane displacement x3 "
                 f"(exaggerated); Jacobian < 1 compresses, > 1 expands, black = folding", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
