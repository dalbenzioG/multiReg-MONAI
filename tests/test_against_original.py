"""Check the MONAI port against the official ProMA-Net code.

    git clone https://github.com/Hongzunhei/ProMA-NET
    python tests/test_against_original.py --orig path/to/ProMA-NET

Needs ``timm`` and ``ml_collections`` (the original code imports them). Runs on CPU.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def original_config(size):
    import ml_collections

    c = ml_collections.ConfigDict()
    c.if_transskip = True; c.if_convskip = True; c.patch_size = 4; c.in_chans = 1; c.embed_dim = 96
    c.depths = (2, 2, 4, 2); c.num_heads = (4, 4, 8, 8); c.window_size = (4, 4, 4); c.mlp_ratio = 4
    c.pat_merg_rf = 4; c.qkv_bias = False; c.drop_rate = 0; c.drop_path_rate = 0.3; c.ape = False
    c.spe = False; c.rpe = True; c.patch_norm = True; c.use_checkpoint = False
    c.out_indices = (0, 1, 2, 3); c.reg_head_chan = 16; c.img_size = (size, size, size)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="path to the cloned official ProMA-NET repo")
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()
    sys.path.insert(0, args.orig)
    from ProMA_net import ProMA_NET as O
    from ProMA_net import layers as OL
    from ProMA_net import losses as OLoss

    from reg.convert import convert_original_state_dict
    from reg.losses import MINDSSC, MultiScaleMINDContrastiveLoss
    from reg.promanet import ProMANet
    from monai.networks.blocks import Warp

    torch.manual_seed(0)
    s = args.size
    ok = True

    def report(name, a, b, tol):
        nonlocal ok
        err = (a - b).abs().max().item()
        passed = err < tol
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: max abs diff {err:.2e} (tol {tol:.0e})")

    # 1) Warp convention
    img = torch.rand(1, 1, s, s, s)
    flow = torch.randn(1, 3, s, s, s) * 3
    report("Warp vs original SpatialTransformer", Warp("bilinear", "zeros")(img, flow), OL.SpatialTransformer((s, s, s))(img, flow), 1e-5)

    # 2) MIND-SSC descriptor and the multi-scale contrastive loss (original MINDSSC needs CUDA, use its CPU twin)
    # 45^3: divisible by 3, 5 and 9, so no padding (the original crashes when padding is needed)
    a, b = torch.rand(1, 1, 45, 45, 45), torch.rand(1, 1, 45, 45, 45)
    report("MINDSSC vs original MINDSSC_cpu", MINDSSC(a), OLoss.MINDSSC_cpu(a), 1e-5)
    OLoss.MINDSSC = OLoss.MINDSSC_cpu
    report(
        "MSPN-MIND loss vs original MultiScaleMINDCosine",
        MultiScaleMINDContrastiveLoss()(a, b), OLoss.MultiScaleMINDCosine()(a, b), 1e-4,
    )

    # 3) Whole network with identical weights, WSCMA on
    orig = O.ProMANET(original_config(s)).eval()
    port = ProMANet(cross_attention=True).eval()
    port.load_state_dict(convert_original_state_dict(orig.state_dict(), port), strict=False)
    with torch.no_grad():
        # perturb so the random-init flow head is not ~0 (otherwise the comparison is trivial)
        for m in (orig, port):
            m.flow.weight.data.normal_(0, 1e-2) if hasattr(m.flow, "weight") else m.flow.conv.weight.data.normal_(0, 1e-2)
        port.load_state_dict(convert_original_state_dict(orig.state_dict(), port), strict=False)
        mov, fix = torch.rand(1, 1, s, s, s), torch.rand(1, 1, s, s, s)
        wo, fo = orig(mov, fix)
        wp, fp = port(mov, fix)
    print(f"      flow magnitude for reference: mean |flow| = {fo.abs().mean():.3e}")
    report("ProMA-Net flow: port vs original (same weights)", fp, fo, 1e-4 * max(1.0, fo.abs().max().item()))
    report("ProMA-Net warped image: port vs original", wp, wo, 1e-4)

    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
