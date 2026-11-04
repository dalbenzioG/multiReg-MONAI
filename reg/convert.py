"""Convert a state_dict from the official ProMA-Net code to ``reg.promanet.ProMANet``.

Useful if the authors release trained weights, and used by the tests to check that the
MONAI port gives the same output as the original for the same weights.
"""

from __future__ import annotations

import itertools
import re

import torch

# Order in which the original PatchMerging concatenates the 8 sub-volumes (offsets along D, H, W)...
_ORIG_MERGE_ORDER = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
# ...and the order MONAI's PatchMergingV2 uses.
_MONAI_MERGE_ORDER = list(itertools.product(range(2), range(2), range(2)))


def _permute_merge(t: torch.Tensor, dim: int) -> torch.Tensor:
    c = t.shape[dim] // 8
    blocks = t.split(c, dim=dim)
    return torch.cat([blocks[_ORIG_MERGE_ORDER.index(o)] for o in _MONAI_MERGE_ORDER], dim=dim)


def convert_original_state_dict(sd: dict[str, torch.Tensor], target: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Map original parameter names/layouts onto ``target`` (a ProMANet). Unused original weights are dropped."""
    wanted = set(target.state_dict().keys())
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        k = k.removeprefix("module.")
        nk = k
        nk = re.sub(r"\.mlp_([ab])\.fc1\.", r".mlp_\1.linear1.", nk)
        nk = re.sub(r"\.mlp_([ab])\.fc2\.", r".mlp_\1.linear2.", nk)
        nk = re.sub(r"^transformer\.norm(\d+)\.", r"transformer.norms.\1.", nk)
        nk = re.sub(r"^(c[123])\.0\.", r"\1.conv.", nk)
        nk = re.sub(r"^(up\d)\.(conv[13])\.0\.", r"\1.\2.conv.", nk)
        nk = re.sub(r"^(up\d)\.up\.", r"\1.up.conv.", nk)
        nk = re.sub(r"^flow\.", "flow.conv.", nk)
        if ".downsample." in nk:
            v = _permute_merge(v, dim=1 if nk.endswith("reduction.weight") else 0)
        if nk in wanted:
            out[nk] = v
    missing = sorted(k for k in wanted - out.keys() if not k.endswith("relative_position_index"))
    if missing:
        raise KeyError(f"could not map {len(missing)} parameters, e.g. {missing[:5]}")
    return out
