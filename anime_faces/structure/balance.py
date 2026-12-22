"""Pose-conditioned whole-face residuals on annotated anime landmarks."""
import torch
from torch import nn


def eye_aligned(points):
    """Return eye-aligned coordinates and their inverse similarity transform."""
    left = points[:, [11, 13]].mean(1)
    right = points[:, [17, 19]].mean(1)
    axis = right - left
    scale = torch.linalg.vector_norm(axis, dim=1).clamp_min(1.e-4)
    direction = axis / scale[:, None]
    vertical = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
    midpoint = (left + right) / 2
    centred = (points - midpoint[:, None]) / scale[:, None, None]
    q = torch.stack(((centred * direction[:, None]).sum(2), (centred * vertical[:, None]).sum(2)), dim=2)
    return q, (midpoint, scale, direction, vertical)


def face_balance(points):
    """Measure mirrored landmark residuals after removing roll and scale."""
    q, (_, scale, _, _) = eye_aligned(points)
    cheek_mid = (q[:, 0, 0] + q[:, 4, 0]) / 2
    cheek_width = (q[:, 4, 0] - q[:, 0, 0]).clamp_min(.25)
    yaw = (q[:, 23, 0] - cheek_mid) / cheek_width
    # exclude apertures and iris features from the symmetry loss
    lhs = q[:, [0, 1, 5, 6, 7, 11, 13, 24]]
    rhs = q[:, [4, 3, 10, 9, 8, 19, 17, 26]]
    mirrored = torch.stack((lhs[:, :, 0] + rhs[:, :, 0], lhs[:, :, 1] - rhs[:, :, 1]), dim=2)
    residuals = torch.cat((mirrored.flatten(1), q[:, [2, 23, 25, 27], 0]), dim=1)
    valid = (scale >= .22) & (scale <= 1.1) & (q[:, 2, 1] > q[:, 23, 1]) & (q[:, 23, 1] > -.25)
    return yaw, residuals, valid


def fit_balance(points):
    """Fit the expected mirror residuals and their spread on training annotations."""
    yaw, residuals, valid = face_balance(points)
    yaw, residuals = yaw[valid], residuals[valid]
    signed = yaw.quantile(torch.tensor([.2, .4, .6, .8]))
    bins = torch.bucketize(yaw, signed).clamp(0, 4)
    baseline = torch.stack([residuals[bins == i].median(0).values for i in range(5)])
    distances = (residuals - baseline[bins]).abs().mean(1)
    tolerance = torch.stack([distances[bins == i].quantile(.75) for i in range(5)])
    return {"edges": signed, "baseline": baseline, "tolerance": tolerance, "profile": yaw.abs().quantile(.90)}


class PoseBalanceLoss(nn.Module):
    def __init__(self, probe, calibration):
        super().__init__()
        self.probe = probe.eval().requires_grad_(False)
        for key, value in calibration.items():
            self.register_buffer(key, value)

    def measure(self, images):
        yaw, residuals, valid = face_balance(self.probe(images))
        # freeze the pose target and eligibility for this update
        pose = yaw.detach()
        index = (pose[:, None] >= self.edges).sum(1)
        distance = (residuals - self.baseline[index]).abs().mean(1)
        weight = (1 - (pose.abs() / self.profile.clamp_min(.02)).square()).clamp_min(0) * valid
        return distance, self.tolerance[index], weight, pose, valid

    def forward(self, images):
        distance, tolerance, weight, _, _ = self.measure(images)
        return ((distance - tolerance).relu() * weight).mean()
