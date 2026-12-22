"""Project bilateral landmark outliers into real pose-conditioned ranges."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from anime_faces.structure.geometry import LEFT, RIGHT, measure_geometry
from anime_faces.structure.balance import eye_aligned

from anime_faces.structure.provenance import source_digest


PAIR_LEFT = (0, 1, 5, 6, 7, 11, 13, 24)
PAIR_RIGHT = (4, 3, 10, 9, 8, 19, 17, 26)
MIDLINE = (2, 23, 25, 27)


def outside(value, bounds):
    low,high = bounds.unbind(dim=1)
    return value-value.clamp(min=low,max=high)


class ProjectedStructure(nn.Module):
    def __init__(self, anatomy):
        super().__init__()
        self.anatomy = anatomy

    @torch.no_grad()
    def target(self, points):
        yaw, face, eyes, valid, open_eyes = measure_geometry(points)
        b = torch.bucketize(yaw.contiguous(),self.anatomy.edges)
        visible = valid * (1-(yaw.abs()/.34).square()).clamp_min(0)
        q,(midpoint,scale,direction,vertical) = eye_aligned(points)
        corrected = q.clone()
        difference = outside(face,self.anatomy.face_bounds[b])*visible[:,None]*.8
        delta = difference[:,:16].reshape(-1,8,2).clamp(-.3,.3)*.5
        corrected[:,PAIR_LEFT,:] -= delta
        corrected[:,PAIR_RIGHT,:] -= delta*delta.new_tensor((1.,-1.))
        corrected[:,MIDLINE,0] -= difference[:,16:].clamp(-.25,.25)
        # Relative width and aperture change in opposite directions, preserving their mean scale.
        gap = outside(eyes,self.anatomy.eye_bounds[b])*visible[:,None]*open_eyes[:,None]
        axis = (gap*1.6).clamp(-.28,.28)
        for indices,sign in ((LEFT,-1),(RIGHT,1)):
            corners = corrected[:,indices]
            center = corners.mean(1,keepdim=True)
            corrected[:,indices] = center+(corners-center)*(axis*sign).exp()[:,None]
        original_basis = (corrected[...,0,None]*direction[:,None]+corrected[...,1,None]*vertical[:,None])
        projected = midpoint[:,None]+original_basis*scale[:,None,None]
        return projected,valid

    def forward(self, portraits, reference_portraits):
        points = self.anatomy.coordinates(portraits)
        with torch.no_grad():
            reference = self.anatomy.coordinates(reference_portraits)
            desired, valid = self.target(reference)
        error = F.smooth_l1_loss(points,desired,beta=.022,reduction="none").mean(-1)
        # Keep the contour and mouth aligned while placing extra weight on bilateral eye geometry.
        weights = torch.ones_like(error)
        weights[:,11:23] *= 1.65
        return (error*weights*valid[:,None]).mean()


def with_projection(anatomy, version):
    checksum = sha256(f"{version}:{source_digest(Path(__file__))}".encode()).hexdigest()
    return ProjectedStructure(anatomy), checksum
