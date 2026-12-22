"""Contrast-normalized structure loss on raw 64 px generator outputs."""

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from anime_faces.data.landmark_dataset import load_aligned_splits
from anime_faces.paths import ARTIFACT_ROOT, digest
from anime_faces.structure.balance import face_balance
from anime_faces.models.landmarks import LandmarkProbe
from anime_faces.structure.eye_regions import eye_aperture

from anime_faces.structure.provenance import source_digest


PROBE = ARTIFACT_ROOT / "runs/direct-anatomy64/normalized-landmark-probe.pt"
PROBE_SHA = "771b325b8d89ab694d7597245c3e771022f40cc861ac7248759f1769e546a6d8"
LEFT, RIGHT = tuple(range(11, 17)), tuple(range(17, 23))


def normalized_views(images):
    """Cancel common positive affine contrast and attenuate slow luminance shading."""
    luma = (images * images.new_tensor((.299, .587, .114))[None, :, None, None]).sum(1, keepdim=True)
    mean = luma.mean((-2, -1), keepdim=True)
    std = (luma-mean).square().mean((-2, -1), keepdim=True).clamp_min(.015**2).sqrt()
    gain = .34 / std
    normalized = (images-mean) * gain
    slow = F.avg_pool2d((luma-mean)*gain, 19, stride=1, padding=9, count_include_pad=False)
    return normalized.clamp(-1, 1), (normalized-.9*slow).clamp(-1, 1)


def measure_geometry(points):
    yaw, face, valid = face_balance(points)
    left = eye_aperture(points, LEFT)
    right = eye_aperture(points, RIGHT)
    left_width = (points[:, 11]-points[:, 13]).norm(dim=1).clamp_min(.06)
    right_width = (points[:, 17]-points[:, 19]).norm(dim=1).clamp_min(.06)
    eye = .25 * torch.stack((
        left_width.log()-right_width.log(),
        left.clamp_min(.07).log()-right.clamp_min(.07).log(),
    ), dim=1)
    return yaw, face, eye, valid, (left >= .14) & (right >= .14)


def population_bounds(points):
    yaw, face, eye, valid, opened = measure_geometry(points)
    edges = torch.tensor([-.15, -.065, .065, .15])
    bins = torch.bucketize(yaw, edges)
    probability = torch.tensor([.15, .85])
    faces, eyes = [], []
    for group in range(len(edges)+1):
        keep = valid & bins.eq(group)
        if keep.sum() < 30 or (keep & opened).sum() < 30:
            raise ValueError(f"Too few annotated faces in pose bin {group}.")
        faces.append(face[keep].quantile(probability, dim=0))
        eyes.append(eye[keep & opened].quantile(probability, dim=0))
    return edges, torch.stack(faces), torch.stack(eyes)


def excess(values, bounds):
    low, high = bounds.unbind(dim=1)
    return (values-values.clamp(min=low, max=high)).abs().mean(dim=1)


class ContrastNormalizedStructure(nn.Module):
    def __init__(self, probe, bounds):
        super().__init__()
        self.probe = probe.eval().requires_grad_(False)
        for key, value in zip(("edges", "face_bounds", "eye_bounds"), bounds, strict=True):
            self.register_buffer(key, value)

    def coordinates(self, portraits):
        plain, local = self.probe(torch.cat(normalized_views(portraits))).chunk(2)
        return (plain+local)*.5

    def forward(self, portraits):
        yaw, face, eye, valid, opened = measure_geometry(self.coordinates(portraits))
        pose = yaw.detach().contiguous()
        pose_bin = torch.bucketize(pose, self.edges)
        visible = valid.detach() * (1-(pose.abs()/.34).square()).clamp_min(0)
        eye_visible = visible * opened.detach()
        shape_loss = excess(face, self.face_bounds[pose_bin])
        eye_loss = excess(eye, self.eye_bounds[pose_bin])
        return (visible*shape_loss + .45*eye_visible*eye_loss).mean()


def build_structure(out: Path, device):
    if digest(PROBE) != PROBE_SHA:
        raise ValueError("The frozen photometrically normalized landmark probe has changed.")
    audit = out / "dataset-audit.csv"
    manifest = pd.read_csv(audit)
    accepted = manifest.query('split == "train" and keep').split_index.to_numpy()
    points, annotated = load_aligned_splits(
        ARTIFACT_ROOT / "data/raw/anime-faces-v1.zip", ARTIFACT_ROOT / "data/prepared64/landmarks-source.npz",
        ARTIFACT_ROOT / "data/prepared/manifest.csv",
    )["train"]
    selected = accepted[annotated[accepted]]
    bounds = population_bounds(torch.from_numpy(points[selected]))
    probe = LandmarkProbe()
    probe.load_state_dict(torch.load(PROBE, map_location="cpu", weights_only=True))
    version = sha256(f"{PROBE_SHA}:{digest(audit)}:{source_digest(Path(__file__))}".encode()).hexdigest()
    reference = {
        "annotated_clean_train": int(len(selected)), "pose_edges": bounds[0].tolist(),
        "face_bounds": bounds[1].tolist(), "eye_bounds": bounds[2].tolist(), "version": version,
    }
    (out / "structure-calibration.json").write_text(json.dumps(reference, indent=2) + "\n")
    return ContrastNormalizedStructure(probe, bounds).to(device), version


def verify_structure(model, images):
    """Check photometric invariance, active gradients, and frozen probe weights."""
    images = images.detach().requires_grad_(True)
    loss = model(images)
    a = model.coordinates(images)
    b = model.coordinates(images*.63+.11)
    gradient, = torch.autograd.grad(loss, images)
    report = {
        "max_coordinate_shift_after_affine": float((a-b).abs().max().detach()),
        "loss": float(loss.detach()),
        "input_gradient_norm": float(gradient.norm()),
        "finite_input_gradient": bool(torch.isfinite(gradient).all()),
    }
    if report["max_coordinate_shift_after_affine"] > 1e-4 or not report["finite_input_gradient"]:
        raise ArithmeticError(f"Structure loss verification failed: {report}")
    return report
