"""Small style-based GAN models for 32 or 64 px images."""
import torch
from torch import nn
from torch.nn import functional as F


class StyledLayer(nn.Module):
    def __init__(self, inp, out, latent, up=False):
        super().__init__()
        self.up = up
        self.conv = nn.Conv2d(inp, out, 3, padding=1)
        self.affine = nn.Linear(latent, 2 * out)
        nn.init.normal_(self.affine.weight, std=.12)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x, w):
        if self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.instance_norm(self.conv(x))
        scale, shift = self.affine(w)[:, :, None, None].chunk(2, dim=1)
        return F.leaky_relu(x * (1 + scale) + shift, .2)


class DemodulatedLayer(nn.Module):
    def __init__(self, inp, out, latent, up=False):
        super().__init__()
        self.up = up
        self.conv = nn.Conv2d(inp, out, 3, padding=1)
        self.affine = nn.Linear(latent, inp)
        nn.init.normal_(self.affine.weight, std=.1)
        nn.init.ones_(self.affine.bias)

    def forward(self, x, w):
        if self.up:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        style = self.affine(w)
        weight = self.conv.weight
        energy = F.linear(style.square(), weight.square().sum(dim=(2, 3)))
        demod = (energy + 1e-8).rsqrt()
        # scale the input channels before convolution to avoid per-sample grouped convolutions
        value = F.conv2d(x * style[:, :, None, None], weight, padding=1)
        value = value * demod[:, :, None, None] + self.conv.bias[None, :, None, None]
        return F.leaky_relu(value, .2)


class EarlyRefinement(nn.Module):
    def __init__(self, channels, latent):
        super().__init__()
        self.layer = DemodulatedLayer(channels, channels, latent)
        self.projection = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, x, style):
        return x + self.projection(self.layer(x, style))


def landmark_heatmaps(landmarks, size):
    """Draw one Gaussian channel per landmark on a coarse spatial grid."""
    axis = (torch.arange(size, device=landmarks.device, dtype=landmarks.dtype) + .5) * (2 / size) - 1
    x = axis[None, None, None, :] - landmarks[:, :, 0, None, None]
    y = axis[None, None, :, None] - landmarks[:, :, 1, None, None]
    return torch.exp(-(x.square() + y.square()) / (2 * .0625 ** 2))


class Generator(nn.Module):
    def __init__(self, latent=64, *, resolution=32, kind="compact"):
        super().__init__()
        if resolution not in (32, 64):
            raise ValueError("Use a resolution of 32 or 64 pixels.")
        filtered_kinds = (
            "filtered-demod", "filtered-rgb-skip", "filtered-early-residual", "filtered-geometry", "filtered-spatial",
        )
        if kind != "compact" and (kind not in filtered_kinds or resolution != 64):
            raise ValueError("Use the compact model or a 64 px filtered generator.")
        self.latent = latent
        self.mapping = nn.Sequential(nn.Linear(latent, latent), nn.LeakyReLU(.2),
                                     nn.Linear(latent, latent), nn.LeakyReLU(.2))
        self.rgb_skips = None
        self.early_refinements = None
        self.geometry_encoder = None
        self.spatial_geometry = kind == "filtered-spatial"
        if kind in filtered_kinds:
            self.constant = nn.Parameter(torch.randn(1, 96, 4, 4))
            layers = [DemodulatedLayer(96, 96, latent), DemodulatedLayer(96, 96, latent)]
            for inp, out in ((96, 96), (96, 64), (64, 48), (48, 32)):
                layers.extend((DemodulatedLayer(inp, out, latent, True), DemodulatedLayer(out, out, latent)))
            self.layers = nn.ModuleList(layers)
            self.to_rgb = nn.Conv2d(32, 3, 1)
            if kind == "filtered-rgb-skip":
                self.rgb_skips = nn.ModuleList(nn.Conv2d(channels, 3, 1, bias=False)
                                               for channels in (96, 96, 64, 48))
                for projection in self.rgb_skips:
                    nn.init.zeros_(projection.weight)
            if kind == "filtered-early-residual":
                self.early_refinements = nn.ModuleList(
                    EarlyRefinement(channels, latent) for channels in (96, 96, 64)
                )
            if kind == "filtered-geometry":
                self.geometry_encoder = nn.Sequential(
                    nn.Linear(56, latent), nn.SiLU(), nn.Linear(latent, latent, bias=False),
                )
                nn.init.zeros_(self.geometry_encoder[-1].weight)
            if self.spatial_geometry:
                self.geometry_encoder = nn.Conv2d(28, 64, 1, bias=False)
                nn.init.zeros_(self.geometry_encoder.weight)
            return
        self.constant = nn.Parameter(torch.randn(1, 80, 4, 4))
        self.layers = nn.ModuleList([StyledLayer(80, 80, latent), StyledLayer(80, 64, latent, True),
                                     StyledLayer(64, 64, latent), StyledLayer(64, 48, latent, True),
                                     StyledLayer(48, 32, latent, True), StyledLayer(32, 32, latent)])
        self.to_rgb = nn.Conv2d(32, 3, 1)
        if resolution == 64:
            # preserve the shared discriminator's initialization with the same seed
            with torch.random.fork_rng(devices=[]):
                self.layers.append(StyledLayer(32, 32, latent, True))

    def synthesize(self, w, alternate=None, cutoff=0, *, geometry=None):
        shape_offset = None
        if self.geometry_encoder is not None:
            if geometry is None or geometry.shape != (len(w), 28, 2):
                raise ValueError("Supply 28 two-dimensional landmarks for each style.")
            if not self.spatial_geometry:
                shape_offset = self.geometry_encoder(geometry.flatten(1))
        x = self.constant.expand(w.shape[0], -1, -1, -1)
        rgb = None
        for i, layer in enumerate(self.layers):
            style = alternate if alternate is not None and i >= cutoff else w
            if shape_offset is not None and i < 6:
                style = style + shape_offset
            x = layer(x, style)
            if self.spatial_geometry and i == 5:
                x = x + self.geometry_encoder(landmark_heatmaps(geometry, x.shape[-1]))
            if self.early_refinements is not None and i in (1, 3, 5):
                x = self.early_refinements[i // 2](x, style)
            if self.rgb_skips is not None and i in (1, 3, 5, 7):
                contribution = self.rgb_skips[i // 2](x)
                rgb = contribution if rgb is None else contribution + F.interpolate(
                    rgb, scale_factor=2, mode="bilinear", align_corners=False
                )
        pixels = self.to_rgb(x)
        if rgb is not None:
            pixels = pixels + F.interpolate(rgb, scale_factor=2, mode="bilinear", align_corners=False)
        return pixels.tanh()

    def forward(self, z, alternate=None, cutoff=0, *, geometry=None):
        secondary = self.mapping(alternate) if alternate is not None else None
        return self.synthesize(self.mapping(z), secondary, cutoff, geometry=geometry)


class Discriminator(nn.Module):
    def __init__(self, *, resolution=32, fixed_spread=None):
        super().__init__()
        self.fixed_spread = fixed_spread
        if resolution not in (32, 64):
            raise ValueError("Use a resolution of 32 or 64 pixels.")
        blocks = []
        for inp, out in ((3, 32), (32, 48), (48, 64)):
            blocks.extend([nn.Conv2d(inp, out, 4, stride=2, padding=1), nn.LeakyReLU(.2)])
        self.features = nn.Sequential(*blocks)
        self.final = nn.Sequential(nn.Conv2d(65, 64, 3, padding=1), nn.LeakyReLU(.2))
        self.score = nn.Linear(64 * 4 * 4, 1)
        if resolution == 64:
            self.features.insert(2, nn.Conv2d(32, 32, 4, stride=2, padding=1))
            self.features.insert(3, nn.LeakyReLU(.2))

    def forward(self, x):
        return self.score_features(self.features(x))

    @staticmethod
    def batch_spread(x):
        return (x.var(dim=0, unbiased=False) + 1e-8).sqrt().mean()

    def score_features(self, x):
        spread = self.batch_spread(x) if self.fixed_spread is None else x.new_tensor(self.fixed_spread)
        channel = spread.expand(x.shape[0], 1, x.shape[2], x.shape[3])
        x = self.final(torch.cat((x, channel), dim=1))
        return self.score(x.flatten(1)).flatten()

    def score_balanced(self, real, fake):
        """Score two equal, even feature batches in two shared contexts."""
        half = len(real) // 2
        contexts = zip(real.split(half), fake.split(half))
        logits = [self.score_features(torch.cat((r, f))).reshape(2, half) for r, f in contexts]
        return torch.cat(logits, dim=1).unbind(0)


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def normal(shape, seed, device):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device)


@torch.no_grad()
def generate(model, z, psi=1., centre=None, *, geometry=None):
    w = model.mapping(z)
    if centre is not None:
        w = centre + psi * (w - centre)
    return model.synthesize(w, geometry=geometry)


def uint8_images(batch):
    return ((batch.detach().cpu().permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
