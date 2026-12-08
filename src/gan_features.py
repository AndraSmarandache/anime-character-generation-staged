"""Frozen feature representations and auxiliary losses for portrait GANs."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights


def feature_net(device, *, start=0, stop=5, pretrained=True):
    weights = SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None
    model = squeezenet1_1(weights=weights).features[start:stop]
    return model.to(device).eval().requires_grad_(False)


def features(model, x):
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return model(((x + 1) / 2 - mean) / std)


def layout_projection(device, mode, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 53000)
        return feature_net(device, start=5, stop=8, pretrained=mode == "pretrained")


def projected_classifier(device, pack_size=1, spatial=False, channels=128):
    layers = [nn.Conv2d(channels * pack_size, 32, 3, stride=2, padding=1), nn.LeakyReLU(.2)]
    if spatial:
        layers.append(nn.Conv2d(32, 1, 1))
    else:
        layers.extend((nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(32 * 4 * 4, 1)))
    return nn.Sequential(*layers).to(device)


def pack_features(maps, pack_size):
    _, channels, height, width = maps.shape
    return maps.reshape(-1, channels * pack_size, height, width)


def portrait_vectors(maps):
    height, width = maps.shape[-2:]
    padding = (0, -width % 4, 0, -height % 4)
    padded = F.pad(maps, padding, mode="replicate")  # make the four bins even on mps
    return F.normalize(F.adaptive_avg_pool2d(padded, (4, 4)).flatten(1), dim=1)


def pair_distances(vectors, pairs):
    similarity = vectors @ vectors.T
    return (1 - similarity[pairs[0], pairs[1]]).clamp_min(0)


def transport_energy(real, fake):
    """Match equal halves in a frozen feature space, with a within-source correction."""
    if real.shape != fake.shape or real.ndim != 2 or len(real) < 2 or len(real) % 2:
        raise ValueError("Supply equally sized, even batches of unit feature vectors.")
    r1, r2 = real.chunk(2)
    f1, f2 = fake.chunk(2)
    left = torch.stack((r1, r2, r1, f1))
    right = torch.stack((f1, f2, r2, f2))
    costs = 1 - left @ right.transpose(1, 2)
    columns = np.stack([linear_sum_assignment(c)[1] for c in costs.detach().cpu().numpy()])
    chosen = torch.as_tensor(columns, device=costs.device).unsqueeze(-1)
    cross1, cross2, within_real, within_fake = costs.gather(2, chosen).mean(dim=(1, 2)).unbind()
    return cross1 + cross2 - within_real - within_fake


def transport_features(shallow, deep):
    return torch.cat((portrait_vectors(shallow), portrait_vectors(deep)), dim=1) * (2 ** -.5)


class PortraitPosterior(nn.Module):
    """Predict a diagonal Gaussian latent code from fixed portrait features."""
    def __init__(self, latent=64):
        super().__init__()
        self.hidden = nn.Linear((128 + 256) * 16, 128)
        self.parameters_out = nn.Linear(128, 2 * latent)
        nn.init.zeros_(self.parameters_out.weight)
        nn.init.zeros_(self.parameters_out.bias)

    def forward(self, vectors):
        hidden = F.silu(self.hidden(vectors * vectors.shape[1] ** .5))
        mean, log_variance = self.parameters_out(hidden).chunk(2, dim=1)
        return mean, log_variance.clamp(-8, 4)


def portrait_reconstruction(real, reconstruction, target_features, reconstructed_features):
    coarse_error = F.l1_loss(F.avg_pool2d(real, 4), F.avg_pool2d(reconstruction, 4))
    feature_error = (1 - (target_features * reconstructed_features).sum(1)).mean()
    return coarse_error + feature_error


@torch.no_grad()
def calibrate_close_pairs(encoder, data):
    rng = torch.Generator().manual_seed(5083)  # keep calibration separate from training draws
    indices = torch.randperm(len(data), generator=rng)[:512].to(data.device)
    vectors = []
    for batch_indices in indices.split(32):
        images = data[batch_indices].float().div_(127.5).sub_(1.)
        vectors.append(portrait_vectors(features(encoder, images)).cpu())
    vectors = torch.cat(vectors)
    pairs = torch.triu_indices(len(vectors), len(vectors), offset=1)
    distances = pair_distances(vectors, pairs)
    margin = distances.quantile(.05)
    deficit = (margin - distances).relu().mean()
    if not torch.isfinite(margin) or not 0 < margin:
        raise ValueError("The calibration portraits need a positive, finite distance cutoff.")
    return float(margin), float(deficit)


def portrait_decoder():
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(64, 32, 3, padding=1), nn.LeakyReLU(.2),
        nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(32, 16, 3, padding=1), nn.LeakyReLU(.2),
        nn.Conv2d(16, 3, 1), nn.Tanh(),
    )
