"""Compare two roll-aligned eye crops at the same scale."""
import torch
from torch import nn
from torch.nn import functional as F

from anime_faces.structure.balance import face_balance
from anime_faces.structure.eye_regions import REGIONS, eye_aperture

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
    # Average the landmarks for each eye to find a crop center.
    centres = torch.stack(tuple(points[:, indices].mean(1) for indices in EYE_REGIONS), dim=1)
    return crop_eye_centres(images, centres, size)


def crop_eye_centres(images, centres, size=24, *, vertical=None):
    """Use eye centres in normalized grid coordinates to align both sides."""
    # The vector between the eyes gives the crop's horizontal direction and scale.
    axis = centres[:, 1] - centres[:, 0]
    if vertical is None:
        # Rotate the horizontal vector by 90 degrees to define the vertical axis.
        vertical = torch.stack((-axis[:, 1], axis[:, 0]), dim=-1)
    # Place crop pixel centers in normalized coordinates from -1 to 1.
    coords = (torch.arange(size, device=images.device, dtype=images.dtype) + .5) * (2 / size) - 1
    xx, yy = torch.meshgrid(coords, coords, indexing="xy")
    # Sweep along each face's eye axis to set the crop width.
    horizontal = axis[:, None, None] * xx[None, :, :, None] * .45
    # Mirror one eye so both crops have the same orientation.
    across = torch.stack((horizontal, -horizontal), dim=1)
    # Add vertical offsets and translate the grid to each eye center.
    down = vertical[:, None, None, None] * yy[None, None, :, :, None] * .35
    grid = centres[:, :, None, None] + across + down
    # Grid sampling needs one copy of the input image per eye.
    channels = images.repeat_interleave(2, dim=0)
    # Resample both aligned crops with border padding at the image edge.
    crops = F.grid_sample(channels, grid.flatten(0, 1), padding_mode="border", align_corners=False)
    # Recover the two-eye dimension after sampling.
    return crops.reshape(len(images), 2, images.shape[1], size, size)


def lid_warp(crops, strength):
    """Resample each crop vertically near its centre with an unaltered boundary."""
    # Build normalized coordinates on the existing eye crop.
    size = crops.shape[-1]
    coords = (torch.arange(size, device=crops.device, dtype=crops.dtype) + .5) * (2 / size) - 1
    xx, yy = torch.meshgrid(coords, coords, indexing="xy")
    # Concentrate the vertical warp near the eye center.
    influence = ((1 - xx.square()) * (1 - yy.square())).square()
    # Move the source y coordinates while keeping the horizontal positions fixed.
    scaled_y = yy * (1 + influence * ((-strength).exp()[:, None, None] - 1))
    # Use the same warp settings for both eye crops of a portrait.
    grid = torch.stack((xx.expand_as(scaled_y), scaled_y), dim=-1).repeat_interleave(2, dim=0)
    # Interpolate source pixels at the warped coordinates.
    adjusted = F.grid_sample(crops.flatten(0, 1), grid, padding_mode="border", align_corners=False)
    return adjusted.reshape_as(crops)


def standardize_crops(crops):
    """Use relative intensities so a positive affine contrast change cancels."""
    # Remove each channel's average brightness from the crop.
    centered = crops - crops.mean((-2, -1), keepdim=True)
    # Measure the typical strength of the remaining pixel variation.
    rms = centered.square().mean((-2, -1), keepdim=True).sqrt()
    # Equalize contrast and guard against dividing by zero on flat crops.
    return .4 * centered / torch.where(rms > 0, rms, torch.ones_like(rms))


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
        # Apply the same encoder to both eyes, then group them by portrait.
        return self.encoder(crops.flatten(0, 1)).reshape(len(crops), 2, -1)

    def judge(self, features):
        # Average the scores from the two individual crops.
        score = self.local(features).mean(1).squeeze(-1)
        if self.pair is not None:
            # The joint branch also sees how different the two crops are.
            score = score + self.pair((features[:, 0] - features[:, 1]).abs()).squeeze(-1)
        return score

    def forward(self, crops):
        return self.judge(self.encode(crops))

    def balanced_comparisons(self, taller, narrower):
        # Encode each eye once before forming the four combinations.
        a, b = self.encode(taller), self.encode(narrower)
        # Reuse the same eye crops in the matched and mixed pairs.
        pairs = torch.cat((a, b, torch.stack((a[:, 0], b[:, 1]), dim=1),
                           torch.stack((b[:, 0], a[:, 1]), dim=1)))
        # Return one row of portrait scores per eye pairing.
        return self.judge(pairs).reshape(4, len(taller))
