"""Train local face contours against a pose-preserving bilateral target."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from anime_faces.structure.projected import ProjectedStructure

from anime_faces.structure.provenance import source_digest


def local_normalized_luminance(images):
    luma = (images*images.new_tensor((.299,.587,.114))[None,:,None,None]).sum(1,keepdim=True)
    centered = luma-luma.mean((-2,-1),keepdim=True)
    global_scale = centered.square().mean((-2,-1),keepdim=True).clamp_min(.015**2).sqrt()
    luma = .34*centered/global_scale
    smoothed = F.avg_pool2d(luma,9,stride=1,padding=4,count_include_pad=False)
    mean_square = F.avg_pool2d(luma.square(),9,stride=1,padding=4,count_include_pad=False)
    contrast = (mean_square-smoothed.square()).clamp_min(.025**2).sqrt()
    return ((luma-smoothed)/contrast).clamp(-3.,3.)


class ContourStructure(nn.Module):
    def __init__(self, anatomy):
        super().__init__()
        self.projection = ProjectedStructure(anatomy)
        coordinates = (torch.arange(64,dtype=torch.float32)+.5)/32-1
        x,y = torch.meshgrid(coordinates,coordinates,indexing="xy")
        self.register_buffer("grid",torch.stack((x,y),dim=-1)[None],persistent=False)

    @torch.no_grad()
    def contour_target(self, reference_portraits, reference_points, target_points, valid):
        offset = ((target_points-reference_points)*1.7).clamp(-.04,.04)
        points = reference_points+offset
        radius_squared = (self.grid[:,None]-points[:,:,None,None]).square().sum(-1)
        support = torch.exp(-radius_squared/(2*.115**2))
        influence = support.sum(1)
        displaced = (support[...,None]*offset[:,:,None,None]).sum(1)/(influence[...,None]+.15)
        source = (self.grid-displaced).clamp(-63/64,63/64)
        warped = F.grid_sample(reference_portraits,source,padding_mode="zeros",align_corners=False)
        mask = (influence/(.7+influence))[:,None]*valid[:,None,None,None]
        return local_normalized_luminance(warped), mask

    def forward(self, portraits, reference_portraits):
        with torch.no_grad():
            reference = self.projection.anatomy.coordinates(reference_portraits)
            desired, valid = self.projection.target(reference)
            target, mask = self.contour_target(reference_portraits,reference,desired,valid)
        local = local_normalized_luminance(portraits)
        contour = (F.smooth_l1_loss(local,target,reduction="none",beta=.20)*mask).sum()/mask.sum().clamp_min(1.)
        return contour + .5*self.projection(portraits,reference_portraits)


def with_contour_projection(anatomy, version):
    projection_source = Path(__file__).with_name("projected.py")
    checksum = sha256(f"{version}:{source_digest(projection_source)}:{source_digest(Path(__file__))}".encode()).hexdigest()
    return ContourStructure(anatomy),checksum
