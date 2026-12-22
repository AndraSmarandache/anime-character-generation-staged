"""Build sampling guides for the compact denoiser."""
from copy import deepcopy
import math

from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import gaussian_blur

from anime_faces.models.edm import Attention


def flip_averaged_prediction(model, x, sigma):
    """Average two predictions in the input image's original orientation."""
    original = model(x, sigma)
    reflected = model(x.flip(-1), sigma).flip(-1)
    return (original + reflected) * .5


def lowpass_residual_prediction(model, conditioned, factor, x, sigma):
    """Add a smoothed condition-dependent change to the full base prediction."""
    base = model(x, sigma)
    residual = conditioned(x, sigma) - base
    pooled = F.avg_pool2d(residual, factor)
    return base + F.interpolate(pooled, size=base.shape[-2:], mode="bilinear", align_corners=False)


class IdentityAttention(nn.Module):
    """Keep the value and residual paths while replacing attention with I × V."""

    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, x):
        block = self.attention
        value = block.qkv(block.norm(x)).chunk(3, dim=1)[2]
        return (x + block.proj(value)) / block.residual_scale


class SmoothedQueryAttention(nn.Module):
    """Blur spatial queries before attention, leaving keys and values intact."""

    def __init__(self, attention, blur):
        super().__init__()
        if not blur > 0:
            raise ValueError("query blur must be positive")
        self.attention = attention
        self.blur = blur

    def smooth(self, queries, height, width):
        if math.isinf(self.blur):
            return queries.mean(dim=-2, keepdim=True).expand_as(queries).contiguous()
        n, heads, _, channels = queries.shape
        spatial = queries.transpose(-1, -2).reshape(n, heads * channels, height, width)
        radius = math.ceil(min(self.blur * 3, height - 1, width - 1))
        blurred = gaussian_blur(spatial, [2 * radius + 1] * 2, [max(self.blur, .01)] * 2)
        return blurred.reshape(n, heads, channels, height * width).transpose(-1, -2)

    def forward(self, x):
        return self.attention(x, query_transform=self.smooth)


def perturbed_attention_guide(model, site, *, query_blur=None):
    """Copy the denoiser and replace one attention block on the guided path."""
    guide = deepcopy(model)
    if site == "bottleneck":
        layers, index = guide.net.middle, 1
    elif site == "decoder":
        layers = next(layers for layers in reversed(guide.net.up) if isinstance(layers[-1], Attention))
        index = -1
    else:
        raise ValueError(f"unknown attention site: {site}")
    block = layers[index]
    layers[index] = IdentityAttention(block) if query_blur is None else SmoothedQueryAttention(block, query_blur)
    return guide.eval()
