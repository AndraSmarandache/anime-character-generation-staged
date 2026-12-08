"""A small U-Net that fills masked portrait regions from landmark heatmaps."""
import numpy as np
import torch
from torch import nn

from src.stylegan import landmark_heatmaps

REGIONS = {
    "left_eye": list(range(11, 17)),
    "right_eye": list(range(17, 23)),
    "both_eyes": list(range(11, 23)),
    "mouth": list(range(24, 28)),
    "nose_mouth": list(range(23, 28)),
    # cheeks, chin, eyes, nose and mouth: most of the face below the brows
    "inner_face": [1, 2, 3] + list(range(11, 28)),
}


def blob_mask(points, rng, count=3, size=64):
    """Free-form masks: a few discs near random landmarks, for blotches anywhere on the face."""
    n = len(points)
    anchor = torch.randint(0, points.shape[1], (n, count), generator=rng)
    centre = (points[torch.arange(n)[:, None], anchor] + 1) * size / 2
    centre = centre + (torch.rand(n, count, 2, generator=rng) - .5) * 10
    radius = 3 + 5 * torch.rand(n, count, generator=rng)
    axis = torch.arange(size, dtype=points.dtype) + .5
    dx = axis[None, None, None, :] - centre[..., 0, None, None]
    dy = axis[None, None, :, None] - centre[..., 1, None, None]
    inside = (dx.square() + dy.square()) <= radius[..., None, None].square()
    return inside.any(1, keepdim=True).to(points.dtype)


def block(inp, out):
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, padding=1), nn.GroupNorm(8, out), nn.SiLU(),
        nn.Conv2d(out, out, 3, padding=1), nn.GroupNorm(8, out), nn.SiLU(),
    )


class HeatmapUNet(nn.Module):
    """Input: masked RGB, the mask and 28 heatmap channels (zeros in the control arm).

    With `mirror=True` the network also sees the masked image and mask flipped left to
    right, so the visible eye lands where the hidden one was and can lend its colours.
    """

    def __init__(self, widths=(32, 64, 128, 192), *, mirror=False):
        super().__init__()
        self.mirror = mirror
        self.down = nn.ModuleList()
        inp = 3 + 1 + 28 + (4 if mirror else 0)
        for width in widths:
            self.down.append(block(inp, width))
            inp = width
        self.pool = nn.AvgPool2d(2)
        self.up = nn.ModuleList()
        for skip, width in zip(reversed(widths[:-1]), (128, 64, 32)):
            self.up.append(block(inp + skip, width))
            inp = width
        self.out = nn.Conv2d(inp, 3, 1)

    def forward(self, image, mask, heatmaps):
        visible = image * (1 - mask)
        parts = [visible, mask, heatmaps]
        if self.mirror:
            parts += [visible.flip(-1), mask.flip(-1)]
        x = torch.cat(parts, dim=1)
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = self.pool(x)
        for layer in self.up:
            x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
            x = layer(torch.cat((x, skips.pop()), dim=1))
        return torch.tanh(self.out(x))


_RGB_TO_XYZ = torch.tensor([[.4124564, .3575761, .1804375],
                            [.2126729, .7151522, .0721750],
                            [.0193339, .1191920, .9503041]])
_WHITE = torch.tensor([.95047, 1., 1.08883])
_DELTA = 6 / 29


def rgb_to_lab(rgb):
    """sRGB in [0, 1], shape (N, 3, H, W), to CIE Lab under D65."""
    linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))
    xyz = torch.einsum("ij,njhw->nihw", _RGB_TO_XYZ, linear) / _WHITE[None, :, None, None]
    f = torch.where(xyz > _DELTA ** 3, xyz.clamp_min(1.e-8).pow(1 / 3), xyz / (3 * _DELTA ** 2) + 4 / 29)
    return torch.stack((116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])), dim=1)


def lab_to_rgb(lab):
    fy = (lab[:, 0] + 16) / 116
    f = torch.stack((fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200), dim=1)
    xyz = torch.where(f > _DELTA, f.pow(3), 3 * _DELTA ** 2 * (f - 4 / 29)) * _WHITE[None, :, None, None]
    linear = torch.einsum("ij,njhw->nihw", torch.linalg.inv(_RGB_TO_XYZ), xyz).clamp(0, 1)
    return torch.where(linear <= .0031308, 12.92 * linear, 1.055 * linear.pow(1 / 2.4) - .055).clamp(0, 1)


def match_colour(images, mask, reference):
    """Reinhard colour transfer of the a, b channels inside `mask` towards the `reference` region.

    images: uint8 (N, H, W, 3); mask and reference: (N, 1, H, W). Lightness, and so the
    linework, stays as drawn; only the chroma statistics move to those of the reference.
    """
    rgb = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    lab = rgb_to_lab(rgb)

    def stats(region):
        weight = region.sum((2, 3)).clamp_min(1)
        mean = (lab[:, 1:] * region).sum((2, 3)) / weight
        var = ((lab[:, 1:] - mean[..., None, None]).square() * region).sum((2, 3)) / weight
        return mean[..., None, None], var.sqrt().clamp_min(1.)[..., None, None]

    source_mean, source_std = stats(mask)
    reference_mean, reference_std = stats(reference)
    ratio = (reference_std / source_std).clamp(.5, 2.)
    moved = (lab[:, 1:] - source_mean) * ratio + reference_mean
    lab[:, 1:] = torch.where(mask.bool(), moved, lab[:, 1:])
    out = lab_to_rgb(lab).mul(255).round().byte().permute(0, 2, 3, 1).numpy()
    return out


def eye_colour_difference(images, points):
    """Distance in the Lab a, b plane between 5 x 5 windows at the two iris centres."""
    lab = rgb_to_lab(torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255)
    batch = torch.arange(len(images))[:, None, None]
    offsets = torch.arange(-2, 3)

    def window(indices):
        centre = ((points[:, indices[1]] + points[:, indices[4]]) / 2 + 1) * 32
        col = centre[:, 0].round().long().clamp(2, 61)
        row = centre[:, 1].round().long().clamp(2, 61)
        rows = (row[:, None] + offsets)[:, :, None].expand(-1, 5, 5)
        cols = (col[:, None] + offsets)[:, None, :].expand(-1, 5, 5)
        return lab[:, 1:].permute(0, 2, 3, 1)[batch, rows, cols].mean((1, 2))
    return (window(REGIONS["left_eye"]) - window(REGIONS["right_eye"])).norm(dim=1)


def harmonise_eyes(images, points, scores, pad=0., min_confidence=.5, min_gap=12.):
    """Give the less open eye the iris chroma (Lab a, b) of the more open one.

    A tight box around each eye's six landmarks is the region; lightness, and so the
    linework, the pupil and the highlights, stays as drawn. Only portraits where the
    detector is confident about both eyes and the two irises differ by more than
    `min_gap` (Lab a, b distance, see eye_colour_difference) are edited.
    Returns the images and a boolean array of the edited portraits.
    """
    left_eye, right_eye = REGIONS["left_eye"], REGIONS["right_eye"]
    edit = ((scores[:, left_eye].mean(1) >= min_confidence) & (scores[:, right_eye].mean(1) >= min_confidence)
            & (eye_colour_difference(images, points) > min_gap))
    left, right = box_mask(points[:, left_eye], pad), box_mask(points[:, right_eye], pad)
    left_open = (eye_aperture(points, left_eye) >= eye_aperture(points, right_eye))[:, None, None, None]
    matched = match_colour(images, torch.where(left_open, right, left), torch.where(left_open, left, right))
    edit = edit.numpy()
    return np.where(edit[:, None, None, None], matched, images), edit


def load_unet(path, device="cpu"):
    """Load saved weights, inferring the mirror input from the first layer's width."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = HeatmapUNet(mirror=state["down.0.0.weight"].shape[1] == 36).to(device).eval()
    model.load_state_dict(state)
    return model


def iris_colour_error(result, real, points, indices):
    """Mean absolute RGB difference in a 3 x 3 window at the iris centre (lid midpoints)."""
    centre = ((points[:, indices[1]] + points[:, indices[4]]) / 2 + 1) * 32
    column = centre[:, 0].round().long().clamp(1, 62)
    row = centre[:, 1].round().long().clamp(1, 62)
    offsets = torch.arange(-1, 2)
    rows = (row[:, None] + offsets)[:, :, None].expand(-1, 3, 3)
    cols = (column[:, None] + offsets)[:, None, :].expand(-1, 3, 3)
    batch = torch.arange(len(result))[:, None, None]

    def window(images):
        return images.permute(0, 2, 3, 1)[batch, rows, cols].mean((1, 2))
    return (window(result) - window(real)).abs().mean(1)


class PatchCritic(nn.Module):
    """A 16 x 16 PatchGAN critic that sees the portrait and the mask."""

    def __init__(self):
        super().__init__()
        sn = nn.utils.spectral_norm  # the parametrised version needs aten::vdot, missing on MPS
        self.layers = nn.Sequential(
            sn(nn.Conv2d(4, 64, 4, 2, 1)), nn.LeakyReLU(.2),
            sn(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(.2),
            sn(nn.Conv2d(128, 256, 3, 1, 1)), nn.LeakyReLU(.2),
            sn(nn.Conv2d(256, 1, 3, 1, 1)),
        )

    def forward(self, image, mask):
        return self.layers(torch.cat((image, mask), dim=1))


def gradient_energy(images, mask):
    """Mean luminance gradient magnitude inside the mask, per portrait."""
    luma = images.new_tensor([.299, .587, .114])[None, :, None, None]
    gray = (images * luma).sum(1, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs()[..., 1:, :]
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs()[..., :, 1:]
    m = mask[..., 1:, 1:]
    return ((dx + dy) * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp_min(1)


def box_mask(points, pad, size=64):
    """Rectangle around each set of normalised points, padded by `pad` pixels per side.

    `pad` is a float or an (n, 1) tensor for per-sample padding.
    """
    pixels = (points + 1) * size / 2
    low = pixels.amin(1) - pad
    high = pixels.amax(1) + pad
    axis = torch.arange(size, device=points.device, dtype=points.dtype) + .5
    inside_x = (axis[None] >= low[:, :1]) & (axis[None] <= high[:, :1])
    inside_y = (axis[None] >= low[:, 1:]) & (axis[None] <= high[:, 1:])
    return (inside_y[:, :, None] & inside_x[:, None, :]).to(points.dtype)[:, None]


def heatmaps(points):
    return landmark_heatmaps(points, 64)


def close_eye(points, indices, factor=.15):
    """Flatten one eye towards its own mean line, keeping the corner axis (a wink target)."""
    out = points.clone()
    eye = points[:, indices]
    axis = eye[:, 2] - eye[:, 0]
    axis = axis / torch.linalg.vector_norm(axis, dim=1, keepdim=True).clamp_min(1.e-4)
    normal = torch.stack((-axis[:, 1], axis[:, 0]), dim=1)
    offset = (eye * normal[:, None]).sum(2)
    shift = (factor - 1) * (offset - offset.mean(1, keepdim=True))
    out[:, indices] = eye + shift[:, :, None] * normal[:, None]
    return out


def eye_aperture(points, indices):
    """Upper-to-lower lid distance (points 2 and 5 of the six) over corner width."""
    eye = points[..., indices, :]
    width = (eye[..., 2, :] - eye[..., 0, :]).norm(dim=-1).clamp_min(1.e-4)
    return (eye[..., 4, :] - eye[..., 1, :]).norm(dim=-1) / width
