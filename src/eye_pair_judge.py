"""Compare two roll-aligned eye crops at the same scale."""
import torch
from torch import nn
from torch.nn import functional as F

from src.face_balance import face_balance
from src.unet_heatmaps import REGIONS, eye_aperture

EYE_REGIONS = (REGIONS["left_eye"], REGIONS["right_eye"])


def open_frontal(points, confidence=None):
    yaw, _, plausible = face_balance(points)
    visible = plausible & (yaw.abs() <= .2)
    for indices in EYE_REGIONS:
        visible &= eye_aperture(points, indices) >= .15
        if confidence is not None:
            visible &= confidence[:, indices].mean(1) >= .5
    return visible


def crop_eyes(images, points, size=24):
    centres = torch.stack(tuple(points[:, indices].mean(1) for indices in EYE_REGIONS), dim=1)
    axis = centres[:, 1] - centres[:, 0]
    vertical = torch.stack((-axis[:, 1], axis[:, 0]), dim=-1)
    coords = (torch.arange(size, device=images.device, dtype=images.dtype) + .5) * (2 / size) - 1
    xx, yy = torch.meshgrid(coords, coords, indexing="xy")
    horizontal = axis[:, None, None] * xx[None, :, :, None] * .45
    across = torch.stack((horizontal, -horizontal), dim=1)
    down = vertical[:, None, None, None] * yy[None, None, :, :, None] * .35
    grid = centres[:, :, None, None] + across + down
    channels = images.repeat_interleave(2, dim=0)
    crops = F.grid_sample(channels, grid.flatten(0, 1), padding_mode="border", align_corners=False)
    return crops.reshape(len(images), 2, 3, size, size)


def lid_warp(crops, strength):
    """Resample each crop vertically near its centre with an unaltered boundary."""
    size = crops.shape[-1]
    coords = (torch.arange(size, device=crops.device, dtype=crops.dtype) + .5) * (2 / size) - 1
    xx, yy = torch.meshgrid(coords, coords, indexing="xy")
    influence = ((1 - xx.square()) * (1 - yy.square())).square()
    scaled_y = yy * (1 + influence * ((-strength).exp()[:, None, None] - 1))
    grid = torch.stack((xx.expand_as(scaled_y), scaled_y), dim=-1).repeat_interleave(2, dim=0)
    adjusted = F.grid_sample(crops.flatten(0, 1), grid, padding_mode="border", align_corners=False)
    return adjusted.reshape_as(crops)


class EyeJudge(nn.Module):
    def __init__(self, *, joint):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.local = nn.Sequential(nn.Linear(216, 48), nn.SiLU(), nn.Linear(48, 1))
        self.pair = nn.Sequential(nn.Linear(216, 48), nn.SiLU(), nn.Linear(48, 1)) if joint else None

    def encode(self, crops):
        return self.encoder(crops.flatten(0, 1)).reshape(len(crops), 2, -1)

    def judge(self, features):
        score = self.local(features).mean(1).squeeze(-1)
        if self.pair is not None:
            score = score + self.pair((features[:, 0] - features[:, 1]).abs()).squeeze(-1)
        return score

    def forward(self, crops):
        return self.judge(self.encode(crops))

    def balanced_comparisons(self, taller, narrower):
        a, b = self.encode(taller), self.encode(narrower)
        pairs = torch.cat((a, b, torch.stack((a[:, 0], b[:, 1]), dim=1),
                           torch.stack((b[:, 0], a[:, 1]), dim=1)))
        return self.judge(pairs).reshape(4, len(taller))
