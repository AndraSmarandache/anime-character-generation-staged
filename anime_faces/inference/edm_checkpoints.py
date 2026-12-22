"""Build inference denoisers from local EMA checkpoints."""
import torch

from anime_faces.models.edm import Denoiser


def replace_adapter_base(adapter_weights, base_weights):
    base_names = {name for name in adapter_weights if not name.startswith(("net.layout.", "net.layout_pyramid."))}
    if set(base_weights) != base_names or any(base_weights[key].shape != adapter_weights[key].shape for key in base_names):
        raise ValueError("the replacement EMA must have the same unconditional architecture")
    return {**adapter_weights, **base_weights}


def unconditional_options(config):
    return {"base": config["base"], "dropout": config["dropout"],
            "attention32": config.get("attention32", False),
            "bottleneck_blocks": config.get("bottleneck_blocks", 0)}


def ema_denoiser(config, weights, device="cpu"):
    model = Denoiser(
        **unconditional_options(config),
        layout_channels=config.get("layout_channels", 0),
        multiscale_layout=config.get("multiscale_layout", False),
    ).to(device).eval()
    model.load_state_dict(weights)
    return model


def load_ema(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    return ema_denoiser(config, state["ema"], device), state["step"], config
