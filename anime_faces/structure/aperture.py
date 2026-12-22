"""Refine the bilateral aperture target for open eyes at comparable poses."""

from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from anime_faces.structure.contours import ContourStructure, local_normalized_luminance
from anime_faces.structure.geometry import LEFT, RIGHT, measure_geometry
from anime_faces.structure.balance import eye_aligned

from anime_faces.structure.provenance import source_digest


class ApertureStructure(ContourStructure):
    @torch.no_grad()
    def aperture_target(self, reference_points, target_points):
        yaw, _, eye, valid, opened = measure_geometry(reference_points)
        _, (_,scale,_,vertical) = eye_aligned(reference_points)
        gate = (valid & opened) * (1-(yaw.abs()/.23).square()).clamp_min(0)
        index = torch.bucketize(yaw.contiguous(),self.projection.anatomy.edges)
        limits = self.projection.anatomy.eye_bounds[index,:,1]
        median = limits.mean(1)
        radius = .22*(limits[:,1]-limits[:,0])
        aperture = eye[:,1]
        change = (aperture-aperture.clamp(min=median-radius,max=median+radius))*gate
        adjustment = (2.5*change).clamp(-.32,.32)
        corrected = target_points.clone()
        centers = []
        for indices,sign in ((LEFT,-1),(RIGHT,1)):
            landmarks = corrected[:,indices]
            center = landmarks.mean(1,keepdim=True)
            displacement = ((landmarks-center)*vertical[:,None]).sum(-1,keepdim=True)
            corrected[:,indices] += displacement*vertical[:,None]*((sign*adjustment).exp()-1)[:,None,None]
            centers.append(center)
        centers = torch.cat(centers,dim=1)
        distance = (self.grid[:,None]-centers[:,:,None,None]).square().sum(-1)
        radius_squared = (scale*.27).clamp_min(.10).square()[:,None,None,None]
        eye_mask = (torch.exp(-.5*distance/radius_squared).amax(1)*gate[:,None,None])[:,None]
        return corrected,eye_mask,gate

    def forward(self, portraits, reference_portraits):
        estimator = self.projection.anatomy
        points = estimator.coordinates(portraits)
        with torch.no_grad():
            reference = estimator.coordinates(reference_portraits)
            desired, valid = self.projection.target(reference)
            desired, eye_mask, gate = self.aperture_target(reference, desired)
            target, mask = self.contour_target(reference_portraits, reference, desired, valid)
            desired_eye = measure_geometry(desired)[2][:,1]
        local = local_normalized_luminance(portraits)
        weight = mask+1.6*eye_mask
        contour = (F.smooth_l1_loss(local,target,reduction="none",beta=.20)*weight).sum()/weight.sum().clamp_min(1.)
        eye = measure_geometry(points)[2][:,1]
        aperture = (F.smooth_l1_loss(eye,desired_eye,beta=.045,reduction="none")*gate).mean()
        return contour + .8*aperture


def with_aperture_structure(anatomy, version):
    source = Path(__file__).parent
    dependencies = (source/"projected.py",source/"contours.py",Path(__file__))
    checksum = sha256(f"{version}:{':'.join(map(source_digest,dependencies))}".encode()).hexdigest()
    return ApertureStructure(anatomy),checksum
