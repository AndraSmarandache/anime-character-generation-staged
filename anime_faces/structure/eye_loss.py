"""Contrast-normalized bilateral eye structure, with pose and aperture gating."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from anime_faces.paths import digest
from anime_faces.structure.geometry import measure_geometry
from anime_faces.evaluation.eye_judge import EyeJudge, crop_eyes

from anime_faces.structure.provenance import source_digest


def eye_patches(images, points):
    luma = (images * images.new_tensor((.299, .587, .114))[None, :, None, None]).sum(1, keepdim=True)
    # Metal's grid-sample backend lacks border mode. A differentiable copy preserves the input gradient.
    device = "cpu" if luma.device.type == "mps" else luma.device
    windows = crop_eyes(luma.to(device), points.detach().to(device)).to(luma.device)
    return windows.expand(-1, -1, 3, -1, -1)


def standardized(patches):
    centered = patches-patches.mean((-2,-1), keepdim=True)
    deviation = centered.square().mean((-2,-1), keepdim=True).clamp_min(.015**2).sqrt()
    return .4*centered/deviation


class EyeStructure(nn.Module):
    def __init__(self, anatomy, judge, threshold):
        super().__init__()
        self.anatomy = anatomy
        self.judge = judge.eval().requires_grad_(False)
        self.register_buffer("threshold", torch.as_tensor(threshold, dtype=torch.float32))

    def forward(self, portraits):
        with torch.no_grad():
            points = self.anatomy.coordinates(portraits)
            yaw, _, _, valid, opened = measure_geometry(points)
            eligible = (valid & opened) * (1-(yaw.abs()/.24).square()).clamp_min(0)
        patches = standardized(eye_patches(portraits, points))
        scores = self.judge(patches)
        local = (eligible*(self.threshold-scores).relu()).mean()
        return local + .20*self.anatomy(portraits)


def with_eye_judge(anatomy, version, path, device):
    record = torch.load(path, map_location="cpu", weights_only=True)
    judge = EyeJudge(joint=True)
    judge.load_state_dict(record["state"])
    fingerprint = sha256(f"{version}:{digest(path)}:{source_digest(Path(__file__))}".encode()).hexdigest()
    return EyeStructure(anatomy, judge, record["threshold"]).to(device), fingerprint
