"""Image augmentation for the plain DCGAN comparison."""

import torch
from torch.nn import functional as F


def mild_augmentation(images, rng, probability=.25, *, legacy_layout=False):
    """Flip and translate a subset of images with reflected borders."""
    n, _, height, width = images.shape
    choices = torch.rand((n, 4), generator=rng).to(images.device)
    enabled = choices[:, 0] < probability
    flip = enabled & (choices[:, 1] < .5)
    shifts = ((choices[:, 2:] * 5).long() - 2) * enabled[:, None]
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    rows = torch.arange(height, device=images.device)[None, :] + 2 + shifts[:, :1]
    cols = torch.arange(width, device=images.device)[None, :]
    cols = torch.where(flip[:, None], width - 1 - cols, cols) + 2 + shifts[:, 1:]
    batch = torch.arange(n, device=images.device)[:, None, None]
    view = padded[batch, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    return view if legacy_layout else view.contiguous()  # preserve the reference gradient on mps
