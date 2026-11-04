from .clipreg import CLIPRegNet
from .promanet import ProMANet

MODELS = ("promanet", "promanet-self", "clipreg")


def build_model(name: str, integrate_steps: int = 0, use_checkpoint: bool = False):
    """promanet = original WSCMA; promanet-self = joint self-attention only; clipreg = CLIP-style network."""
    if name == "promanet":
        return ProMANet(cross_attention=True, integrate_steps=integrate_steps, use_checkpoint=use_checkpoint)
    if name == "promanet-self":
        return ProMANet(cross_attention=False, integrate_steps=integrate_steps, use_checkpoint=use_checkpoint)
    if name == "clipreg":
        return CLIPRegNet(integrate_steps=integrate_steps, use_checkpoint=use_checkpoint)
    raise ValueError(f"unknown model {name!r}, choose from {MODELS}")
