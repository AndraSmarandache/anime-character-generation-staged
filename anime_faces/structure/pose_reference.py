"""Protect variation in head pose while correcting contrast-normalized anatomy."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from anime_faces.structure.geometry import excess, measure_geometry
from anime_faces.structure.balance import eye_aligned

from anime_faces.structure.provenance import source_digest


class PoseReferencedStructure(nn.Module):
    def __init__(self, anatomy):
        super().__init__()
        self.anatomy = anatomy

    def forward(self, portraits, reference_portraits):
        points = self.anatomy.coordinates(portraits)
        yaw, face, eye, _, opened = measure_geometry(points)
        _, (_, _, direction, _) = eye_aligned(points)
        with torch.no_grad():
            reference = self.anatomy.coordinates(reference_portraits)
            pose, _, _, valid, reference_opened = measure_geometry(reference)
            _, (_, _, reference_direction, _) = eye_aligned(reference)
            region = torch.bucketize(pose.contiguous(), self.anatomy.edges)
            visible = valid * (1-(pose.abs()/.34).square()).clamp_min(0)
            eye_visible = visible * reference_opened * opened.detach()
        shape = excess(face, self.anatomy.face_bounds[region]).clamp_max(.35)
        eyes = excess(eye, self.anatomy.eye_bounds[region]).clamp_max(.35)
        yaw_shift = ((yaw-pose).abs()-.065).relu().clamp_max(.5)
        roll_shift = ((direction[:, 1]-reference_direction[:, 1]).abs()-.075).relu().clamp_max(.5)
        preservation = valid * (yaw_shift + .5*roll_shift)
        return (visible*shape + .45*eye_visible*eyes + .16*preservation).mean()


def with_pose_reference(anatomy, version):
    checksum = sha256(f"{version}:{source_digest(Path(__file__))}".encode()).hexdigest()
    return PoseReferencedStructure(anatomy), checksum
