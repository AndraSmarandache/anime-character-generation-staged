"""Restore a narrow, explicitly marked strip of a portrait."""
import torch
from torch import nn


def vertical_fill(image, mask):
    """Interpolate between the nearest known pixels above and below a mark."""
    rows = torch.arange(image.shape[-2], device=image.device).view(1, 1, -1, 1)
    top = torch.where(mask, -1, rows).cummax(-2).values.clamp_min(0)
    bottom = torch.where(mask, image.shape[-2], rows).flip(-2).cummin(-2).values.flip(-2)
    bottom = bottom.clamp_max(image.shape[-2] - 1)
    weight = (rows - top) / (bottom - top).clamp_min(1)
    fill = image.gather(-2, top.expand_as(image)).lerp(image.gather(-2, bottom.expand_as(image)), weight)
    return torch.where(mask, fill, image)


class LineRepair(nn.Module):
    """Correct the interpolation with local context while retaining known pixels."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 3, 3, padding=1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, prior, mask):
        correction = .25 * self.layers(torch.cat((prior, mask.to(prior.dtype)), dim=1)).tanh()
        return torch.where(mask, (prior + correction).clamp(-1, 1), prior)
