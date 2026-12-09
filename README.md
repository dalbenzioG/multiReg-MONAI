# ProMA-Net and CLIP-style MR–TRUS registration in MONAI

Three MR → TRUS deformable registration networks that share the same data pipeline, losses,
training script and evaluation, so they can be compared directly on μProReg:

| `--model` | What it is | Parameters |
|---|---|---|
| `promanet` | Faithful MONAI port of ProMA-Net (Kang et al., *Neural Networks* 2026), including the chessboard window self + cross mixed attention (WSCMA) | 43.2M |
| `promanet-self` | Same network with joint self-attention only (no chessboard cross branch, no gate) | 39.4M |
| `clipreg` | New CLIP-style design: one MONAI Swin encoder per modality, CLIP projection heads into a shared embedding space, an explicit local correlation volume, and contrastive feature losses | 11.3M |

## Install

```bash
pip install -r requirements.txt
```

Python ≥ 3.9 and PyTorch ≥ 2.1. A GPU is strongly recommended for training: on CPU one 128³ forward pass takes about 5–7 s.

## Data layout

Same as the official ProMA-Net code. Files are paired by sorted filename; MR = moving, TRUS = fixed.

```
data_dir/
  train/  moving_images/  fixed_images/  moving_labels/  fixed_labels/     (*.nii.gz)
  val/    ...
  test/   ...
```

Labels can be 3D (prostate only) or 4D with channels last: **channel 0 = prostate gland**, channels 1+ =
landmarks that correspond between MR and TRUS (as in μProReg). The prostate channel drives the Dice loss;
landmarks are used for TRE and, in `clipreg`, as extra classes for the label-supervised contrastive loss.
Volumes are min–max normalised to [0, 1] and padded/cropped to 128³ (`--img-size`; must be divisible by 32 and at least 64).

## Train

```bash
python train.py --data-dir /path/to/data --model promanet
python train.py --data-dir /path/to/data --model promanet-self
python train.py --data-dir /path/to/data --model clipreg
```

Defaults follow the official code: Adam lr 1e-4, batch 1, image loss weight 0.5, smoothness 0.3
(VoxelMorph L2 gradient ×2), Dice 1.0. The MSPN-MIND contrastive image loss is on by default
(`--image-loss mind`; alternatives `ncc`, `mi`, `mse`). Each run writes `args.json`, `log.csv`,
`best.pt` (lowest validation TRE, or highest Dice if there are no landmarks) and `last.pt` to
`runs/<model>-<timestamp>/`. Useful flags: `--amp`, `--use-checkpoint` (less GPU memory),
`--integrate-steps 7` (diffeomorphic), `--resume runs/.../last.pt`.

### GradICON (as in uniGradICON)

`--gradicon-weight LAMBDA` adds the gradient inverse-consistency loss of GradICON
(Tian et al., CVPR 2023), computed exactly as uniGradICON's `GradientICONSparse`: the network also
registers fixed → moving, and the loss penalises the Jacobian of `I − φ_AB∘φ_BA` (finite differences
with step 1e-3 on a jittered half-resolution identity grid, coordinates normalised to [0, 1], so
LAMBDA means the same as uniGradICON's `lmbda`; uniGradICON uses 1.5). The image, Dice and
smoothness terms become the mean of the two directions, so their weights keep their meaning.
uniGradICON itself uses no smoothness term: add `--smooth-weight 0` to reproduce that.
In the backward pass `clipreg` still sends each image to its own modality's encoder
(`model(fixed, moving, reverse=True)`); ProMA-Net's dual-stream encoder already sees both orders.

### ContraReg (learned similarity, as in uniGradICON)

`--contrareg-weight W` adds ContraReg (Dey et al., MICCAI 2022), ported from uniGradICON's ContraReg
branch (`reg/contrareg.py`): the fixed image and the *warped moving* image go through two frozen,
pretrained autoencoders (one per modality), features at 3 scales are sampled at the same positions
(inside the fixed organ mask by default), projected by trainable per-modality MLPs and compared with
PatchNCE. The encoders are frozen but not detached, so the loss trains the deformation. It works with
every model. Pretrain the autoencoders first (L1 + local NCC, on the training split):

```bash
python scripts/pretrain_contrareg_ae.py --data-dir DATA --out-dir runs/contrareg_ae --moving-window -160 240
python train.py --data-dir DATA --model promanet --contrareg-weight 0.5 --contrareg-ae runs/contrareg_ae ...
```

How it differs from `clipreg`: there the per-modality encoders are part of the network and the
contrastive losses train *those* features (the warp is detached by default); ContraReg leaves the
network unchanged and acts as an image similarity on the warped image.

`--model siamese-mind` is CLIP-Reg with one shared encoder fed MIND-SSC descriptors.

### Other datasets (e.g. TRUSTED kidney CT → US)

* `--spatial resample` resizes the whole volume to `--img-size` (area averaging, so landmark spheres
  keep their centroid) instead of padding/cropping around the centre.
* `--moving-window LOW HIGH` clips the moving image before min–max scaling (CT soft tissue: `-160 240`).
* Without a `val/` folder, `--val-fraction` (default 0.15) of the patients in `train/` are held out
  (cases `206L`/`206R` count as one patient); `--val-cases` names them explicitly.
* `bash scripts/run_kidney.sh PYTHON DATA_DIR EPOCHS` trains the whole comparison.

## Evaluate and compare

```bash
python evaluate.py --data-dir /path/to/data --split test --out-dir results/compare     --run "CLIP-Reg=runs/kidney/clipreg/best.pt" --run "CLIP-Reg + GradICON=runs/kidney/clipreg-gradicon/best.pt"
```

All methods (plus "Initial", no deformable registration) run on the same cases with the same
preprocessing (checked from the checkpoints), slices and colour scales. Output: per-case CSV,
`summary.md`, box plots, a gallery (rows = methods, columns = cases) and one figure per case with
contours in three planes, a checkerboard, landmark errors and the deformation grid coloured by the
Jacobian determinant.

Validation reports prostate **Dice**, landmark **TRE (mm)** and the **fraction of folded voxels**
(Jacobian determinant ≤ 0). Judge models on TRE, not just Dice: once masks guide training, a network
can line up the outline without aligning the inside.

## Register a new pair

```bash
python register.py --checkpoint runs/clipreg-.../best.pt --moving mr.nii.gz --fixed trus.nii.gz \
    --moving-label mr_label.nii.gz --out-dir results/case01
```

Writes `moved.nii.gz`, `moved_label.nii.gz` and `ddf.nii.gz` (displacement in voxels, D×H×W×3) on the TRUS grid.

## How the CLIP-style network works (`reg/clipreg.py`)

```
MR  ─ Swin_MR ──┬── proj_MR ──┐
                │             ├─ local correlation at 1/16 and 1/8 ─┐
TRUS─ Swin_US ──┼── proj_US ──┘                                     ├─ CNN decoder ─ flow ─ Warp(MR)
                └── skips from both encoders ───────────────────────┘
```

* **Encoders**: two independent `monai.networks.nets.swin_unetr.SwinTransformer`s (plain self-attention).
* **Shared embedding space**: per-modality projection heads (1×1×1 conv – GELU – 1×1×1 conv, L2-normalised), as in CLIP.
* **Cross-modal step**: for every TRUS token, cosine similarity to MR tokens within ±2 positions
  (±32 voxels at 1/16, ±16 at 1/8): 125 channels per level, fed to the decoder. This replaces the
  chessboard cross-attention with an explicit "compare MR here with TRUS nearby" operation.
* **Feature losses** (`--clip-weight`, default 0.1), blended over `--clip-warmup-epochs` (default 50):
  * `CrossModalSupConLoss` first: TRUS tokens attract MR tokens with the same label (background /
    prostate / each landmark). It needs no correspondence, so it is meaningful from step one.
  * `DenseCLIPLoss` after warm-up: CLIP's symmetric InfoNCE between TRUS tokens and the *warped* MR
    tokens at the same positions (512 sampled positions, temperature 0.07, sampling focused around
    the prostate). By default the warp is detached, so this loss trains the encoders/heads but cannot
    distort the deformation to make features agree; `--clip-through-flow` lets it push the flow too.
* The registration itself is still driven by MSPN-MIND + Dice + smoothness, exactly as in ProMA-Net.

These hyperparameters are reasonable starting points, not tuned values.

## Tests

```bash
git clone https://github.com/Hongzunhei/ProMA-NET
python tests/test_against_original.py --orig ProMA-NET    # port == original (needs timm, ml_collections)
python tests/make_synthetic_data.py --out synthetic_data  # small multi-modal dataset with known deformation
python tests/test_overfit.py --model clipreg              # each model can learn a pair
python train.py --data-dir synthetic_data --model clipreg --img-size 64 --epochs 2 --num-workers 0
```

`test_against_original.py` loads identical weights into the official model and this port and compares
outputs: on our run the flows differed by at most 2.7e-7 and the MONAI `Warp`, MIND-SSC descriptor and
MSPN-MIND loss matched exactly. `reg/convert.py` does the weight conversion, so official checkpoints
can be loaded if the authors release any.

## Differences from the official code

These are fixes; everything else is kept identical.

1. **MSPN-MIND memory.** The original compares every patch with every other patch and masks the
   ones outside the radius (O(n²): about 25 GB at 128³). The port computes only the (2r+1)³ neighbours
   with batched matmuls and checkpointing; value and gradient are identical (checked to 1e-18).
2. **MSPN-MIND loss crash.** The original pads both ends of each axis but counts only one, so it raises an
   error whenever a dimension is not divisible by 3, 5 and 9, including the paper's 128³. The port pads correctly.
3. **"Learnable" MIND scale weights.** They are never passed to the optimizer in the original, so they stay at 1/3.
   Here they are optimised; `--mind-weights fixed` reproduces the original behaviour.
4. **Batch size.** The original chessboard shuffle only works for batch size 1; the port supports any batch size.
5. **Device.** The original MIND and NCC losses hard-code `.cuda()`; the port runs on any device.
6. `--image-loss mind` in the original calls a class that doesn't exist; here `mind` is the MSPN-MIND loss.

## Files

```
reg/swin_dual.py    dual-stream Swin encoder + WSCMA (chessboard cross branch, gate)
reg/promanet.py     ProMA-Net decoder and model
reg/clipreg.py      CLIP-style network (encoders, projection heads, correlation, decoder)
reg/losses.py       MIND-SSC, MSPN-MIND, VoxelMorph gradient, DenseCLIP, cross-modal SupCon, GradICON
reg/contrareg.py    ContraReg: frozen per-modality autoencoders, patch projectors, multi-scale PatchNCE
reg/data.py         MONAI transforms / loaders for the folder layout above
reg/metrics.py      Dice, landmark TRE, folding fraction
reg/convert.py      official-checkpoint → port weight conversion
train.py, evaluate.py, register.py, scripts/run_kidney.sh, scripts/pretrain_contrareg_ae.py, tests/
```
