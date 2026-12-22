"""Construct native GANs and restore EMA weights from saved checkpoints."""

import torch

from anime_faces.models.native_gan import CleanGenerator
from anime_faces.models.stylegan import Generator as StyleGenerator


def safe_save(path, state):
    # Replace the checkpoint only after the new file is fully written.
    tmp = path.with_suffix(".pending")
    # A failed write leaves the previous checkpoint file in place.
    torch.save(state, tmp)
    tmp.replace(path)


def make_generator(config):
    # Older checkpoints predate the architecture flag and use the native DCGAN.
    if config.get("architecture", "dcgan") == "style-ada":
        # The matched 64 px GAN uses the filtered demodulated variant.
        return StyleGenerator(resolution=64, kind="filtered-demod")
    return CleanGenerator(config["width"])


def checkpoint_model(path, device):
    # Read the saved config to rebuild the architecture before loading EMA.
    record = torch.load(path, map_location="cpu", weights_only=True)
    # Disable training behavior and gradients in the inference model.
    net = make_generator(record["config"]).to(device).eval().requires_grad_(False)
    # Use the smoothed generator weights stored under ema.
    net.load_state_dict(record["ema"])
    # Return the record as well so callers can inspect checkpoint provenance.
    return net, record
