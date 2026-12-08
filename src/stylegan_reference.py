"""Construct the pinned NVIDIA research networks without vendoring their source."""
from pathlib import Path
import sys

import torch
from .stylegan import Discriminator as CompactDiscriminator
from .stylegan import normal

REVISION = "d72cc7d041b42ec8e806021a205ed9349f87c6a4"
FFHQ_SHA256 = "7aa4ddeee38e007ce92a1a0bccd386fc6abba6b5c8692bdbe813d3f1987c0722"
SOURCE = Path(__file__).resolve().parents[1] / "runs/vendor" / f"stylegan2-ada-pytorch-{REVISION}"


def reference_latents(count, width, seed, device):
    shared = normal((count, 64), seed, device)
    if width == 64:
        return shared
    extra = normal((count, width - 64), seed + 14000, device)
    return torch.cat((shared, extra), dim=1)


def reference_models(device, *, ffhq_prefix=False):
    if not (SOURCE / "training/networks.py").is_file():
        raise FileNotFoundError(f"Install the pinned NVIDIA source in {SOURCE}. See docs/64px-training-study.md.")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from training.networks import Discriminator, Generator

    widths = dict(channel_base=8192, channel_max=256, num_fp16_res=0)
    image = dict(c_dim=0, img_resolution=64, img_channels=3)
    if ffhq_prefix:
        generator = Generator(**image, z_dim=512, w_dim=512, mapping_kwargs={"num_layers": 8},
                              synthesis_kwargs=dict(channel_base=16384, channel_max=512, conv_clamp=256))
    else:
        generator = Generator(**image, z_dim=64, w_dim=128, mapping_kwargs={"num_layers": 4},
                              synthesis_kwargs=widths)
    discriminator = Discriminator(**image, **widths)
    return generator.to(device), discriminator.to(device)


class ReferenceJudge(torch.nn.Module):
    """Expose the same batch-scoring interface as the compact discriminator."""
    score_balanced = CompactDiscriminator.score_balanced

    def __init__(self, network):
        super().__init__()
        self.network = network
        self.features = torch.nn.Identity()

    def score_features(self, batch):
        return self.network(batch.contiguous(), None).flatten()

    def forward(self, batch):
        return self.score_features(batch)
