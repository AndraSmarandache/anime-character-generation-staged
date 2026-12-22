"""Bilateral contour supervision with a localized penalty for dHash collisions."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from anime_faces.structure.contours import ContourStructure

from anime_faces.structure.provenance import source_digest


def lanczos_weights(width):
    """Build the separable 64px Pillow Lanczos resampling matrix."""
    basis = np.eye(64, dtype=np.float32)
    sampled = Image.fromarray(basis).resize((width, 64), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(sampled).T.copy())


class DiverseContours(ContourStructure):
    def __init__(self, anatomy):
        super().__init__(anatomy)
        self.register_buffer("rows", lanczos_weights(8), persistent=False)
        self.register_buffer("columns", lanczos_weights(9), persistent=False)

    def collision_loss(self, portraits):
        luma = (portraits*portraits.new_tensor((.299, .587, .114))[None, :, None, None]).sum(1)
        small = self.rows @ luma @ self.columns.T
        differences = small[..., 1:] - small[..., :-1]
        contrast = luma.flatten(1).std(dim=1, unbiased=False).clamp_min(.04)
        values = differences.flatten(1)/contrast[:, None]
        left, right = torch.triu_indices(len(values), len(values), 1, device=values.device)
        a, b = values[left], values[right]
        disagreements = ((a.detach() > 0) != (b.detach() > 0)).sum(dim=1)
        nearby = disagreements <= 5
        if not nearby.any():
            return values.sum()*0
        # A forward hard count selects true collisions. A smooth backward
        # count supplies the gradient at decisions near the dHash boundary.
        signs = 2*torch.sigmoid(values/.09)-1
        soft_count = (.5-.5*signs[left[nearby]]*signs[right[nearby]]).sum(dim=1)
        hard_count = disagreements[nearby].to(soft_count)
        count = hard_count + soft_count - soft_count.detach()
        return (6-count).square().mean()/36

    def forward(self, portraits, reference_portraits):
        return super().forward(portraits, reference_portraits) + .05*self.collision_loss(portraits)


def with_diverse_contours(anatomy, version):
    paths = (Path(__file__), Path(__file__).with_name("contours.py"),
             Path(__file__).with_name("projected.py"))
    checksum = sha256(f"{version}:{':'.join(map(source_digest,paths))}".encode()).hexdigest()
    return DiverseContours(anatomy), checksum
