"""Small residual DCGAN for native RGB anime face crops."""

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F


LATENT = 128
DISPLAY_SEEDS = tuple(range(26121000, 26121032))
BLIND_SEEDS = tuple(range(26122000, 26122160))
METRIC_SEEDS = tuple(range(26123000, 26125048))
CONFIRM_BLIND_SEEDS = tuple(range(26131000, 26131160))
CONFIRM_METRIC_SEEDS = tuple(range(26133000, 26135048))
EVALUATION_SEED_BANKS = {
    "primary": (BLIND_SEEDS, METRIC_SEEDS),
    "confirmation": (CONFIRM_BLIND_SEEDS, CONFIRM_METRIC_SEEDS),
    "collision-audit": (tuple(range(26141000, 26141160)), tuple(range(26143000, 26145048))),
}


class UpsampleBlock(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.project = nn.Conv2d(source, target, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(target)
        self.refine = nn.Conv2d(target, target, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(target)

    def forward(self, image):
        low = F.leaky_relu(self.norm(self.project(image)), .2)
        up = F.interpolate(low, scale_factor=2, mode="nearest")
        return F.leaky_relu((up + self.refine_norm(self.refine(up))) * .707107, .2)


class CleanGenerator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.channels = 8 * width
        self.project = nn.Linear(LATENT, self.channels * 16)
        self.normalization = nn.BatchNorm2d(self.channels)
        self.synthesis = nn.Sequential(
            UpsampleBlock(8*width, 6*width), UpsampleBlock(6*width, 4*width),
            UpsampleBlock(4*width, 2*width), UpsampleBlock(2*width, width),
            nn.Conv2d(width, 3, 3, padding=1), nn.Tanh(),
        )

    def forward(self, latent):
        stem = self.project(latent).reshape(len(latent), self.channels, 4, 4)
        return self.synthesis(F.leaky_relu(self.normalization(stem), .2))


def sn_conv(source, target, kernel, stride=1, padding=0):
    return nn.utils.spectral_norm(nn.Conv2d(source, target, kernel, stride, padding))


class CleanDiscriminator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.backbone = nn.Sequential(
            sn_conv(3, width, 4, 2, 1), nn.LeakyReLU(.2),
            sn_conv(width, 2*width, 4, 2, 1), nn.LeakyReLU(.2),
            sn_conv(2*width, 4*width, 4, 2, 1), nn.LeakyReLU(.2),
            sn_conv(4*width, 4*width, 3, 1, 1), nn.LeakyReLU(.2),
            sn_conv(4*width, 6*width, 4, 2, 1), nn.LeakyReLU(.2),
        )
        self.tail = nn.Sequential(
            sn_conv(6*width+1, 6*width, 3, 1, 1), nn.LeakyReLU(.2),
            sn_conv(6*width, 1, 4), nn.Flatten(start_dim=0),
        )

    def forward(self, images):
        features = self.backbone(images)
        spread = ((features - features.mean(0)).square().mean(0) + 1e-8).sqrt().mean()
        return self.tail(torch.cat((features, spread.expand(len(images), 1, 4, 4)), 1))


def augment(images, rng, probability):
    """Apply mild differentiable color, integer translation, flip and cutout."""
    # With p at zero, return the original batch without drawing random values.
    if probability == 0:
        return images
    n, _, h, w = images.shape
    # Draw the gate and transform settings independently for every portrait.
    choices = torch.rand((n, 8), generator=rng)
    # The first draw decides whether to augment each image.
    if not (choices[:, 0] < probability).any():
        return images
    # Here p holds the random draws. probability is the ADA setting.
    p = choices.to(images.device)
    # An image is active when its first draw falls below the ADA probability.
    active = p[:, 0] < probability
    # Stretch or shrink pixel values to change contrast on active images.
    view = images * (1 + active*(p[:, 1]-.5)*.24)[:, None, None, None]
    # Add a small shared offset to change brightness.
    view = view + (active*(p[:, 2]-.5)*.20)[:, None, None, None]
    # Choose independent horizontal and vertical shifts of up to four pixels.
    dx = ((p[:, 3]*9).long() - 4) * active
    dy = ((p[:, 4]*9).long() - 4) * active
    # Flip about half of the active portraits horizontally.
    flip = active & (p[:, 5] < .5)
    # Build the regular pixel coordinates for each image axis.
    x = torch.arange(w, device=images.device)[None, :]
    y = torch.arange(h, device=images.device)[None, :]
    # Offset into the padded image and reverse column order for a flip.
    cols = torch.where(flip[:, None], w-1-x, x) + (4+dx[:, None])
    rows = y + (4+dy[:, None])
    # Reflect the borders so translations do not add black edges.
    padded = F.pad(view, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    # Gather a translated crop for each portrait, then put channels first again.
    view = padded[torch.arange(n, device=images.device)[:, None, None],
                  rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()
    # Mark rows and columns around a random cutout center.
    cover_x = (x - (p[:, 6]*w).long()[:, None]).abs() < 7
    cover_y = (y - (p[:, 7]*h).long()[:, None]).abs() < 7
    # Mask a small patch in a subset of the augmented images.
    cut = (p[:, 0] < probability*.42)[:, None, None] & cover_y[:, :, None] & cover_x[:, None, :]
    # Fill the cutout with zero in the normalized pixel range.
    return view.masked_fill(cut[:, None], 0.)


@torch.inference_mode()
def draw(model, seeds, device, batch=32):
    # Read the expected latent size from the loaded generator.
    width = getattr(model, "latent", LATENT)
    # Draw each latent independently so its seed works in any batch position.
    latents = torch.stack([torch.randn(width, generator=torch.Generator().manual_seed(seed)) for seed in seeds])
    # Run inference in chunks and join RGB byte arrays in the given seed order.
    return np.concatenate([
        ((model(x.to(device)).permute(0, 2, 3, 1) + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
        for x in latents.split(batch)
    ])


def seed_grid(images, seeds, caption, tile=104, columns=8):
    # Leave room for one seed label per tile and a caption over the grid.
    width, height = columns*tile, ((len(seeds)+columns-1)//columns)*(tile+19)
    grid = Image.new("RGB", (width, height+25), "#f2efe9")
    labels = ImageDraw.Draw(grid)
    labels.text((7, 6), caption, fill="#13151a")
    for pos, (image, seed) in enumerate(zip(images, seeds, strict=True)):
        # Convert the sample index to a row and column location.
        x, y = pos%columns*tile, 25+pos//columns*(tile+19)
        # Keep the native pixel edges visible when enlarging the portrait.
        grid.paste(Image.fromarray(image).resize((tile, tile), Image.Resampling.NEAREST), (x, y))
        labels.text((x+4, y+tile+2), str(seed), fill="#13151a")
    return grid
