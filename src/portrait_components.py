"""Small residual refiner with support limited to detected facial components."""
import torch
from torch import nn
from torch.nn import functional as F

from .face_balance import face_balance
from .unet_heatmaps import REGIONS, block, box_mask


COMPONENTS = ("left_eye", "right_eye", "mouth")


def component_maps(points, scores=None):
    """Soft eye and mouth boxes, with zero support for unreliable components."""
    _, _, valid = face_balance(points)
    boxes = []
    for component in COMPONENTS:
        indices = REGIONS[component]
        keep = valid if scores is None else valid & (scores[:, indices].mean(1) >= .5)
        hard = box_mask(points[:, indices], 4)
        smooth = F.avg_pool2d(hard, 5, stride=1, padding=2, count_include_pad=False)
        boxes.append(hard * smooth * keep[:, None, None, None])
    return torch.cat(boxes, dim=1)


class ComponentRefiner(nn.Module):
    """Read linework at 64 px and its surrounding context at 16 px."""

    def __init__(self):
        super().__init__()
        self.local = block(6, 16)
        self.context = nn.Sequential(block(16, 24), block(24, 24))
        self.detail = block(40, 16)
        self.rgb = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.rgb.weight)
        nn.init.zeros_(self.rgb.bias)

    def forward(self, images, maps):
        local = self.local(torch.cat((images, maps), dim=1))
        context = self.context(F.avg_pool2d(local, 4))
        context = F.interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False)
        update = .35 * self.rgb(self.detail(torch.cat((local, context), dim=1))).tanh()
        return (images + maps.amax(1, keepdim=True) * update).clamp(-1, 1)
