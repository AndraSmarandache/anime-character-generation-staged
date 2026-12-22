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
        # At a new resolution, double the height and width first.
        if self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        # Normalize each feature map before applying the style scale and shift.
        x = F.instance_norm(self.conv(x))
        # Split the projected style into a scale and a shift per output channel.
        scale, shift = self.affine(w)[:, :, None, None].chunk(2, dim=1)
        # Add one to the scale so zero style scale leaves the gain at one.
        return F.leaky_relu(x * (1 + scale) + shift, .2)


class DemodulatedLayer(nn.Module):
    def __init__(self, inp, out, latent, up=False):
        super().__init__()
        self.up = up
        # A padded 3 x 3 filter preserves the current spatial resolution.
        self.conv = nn.Conv2d(inp, out, 3, padding=1)
        # Each style vector gets one modulation factor per input channel.
        self.affine = nn.Linear(latent, inp)
        # Small weights and unit bias start the modulation near one.
        nn.init.normal_(self.affine.weight, std=.1)
        nn.init.ones_(self.affine.bias)

    def forward(self, x, w):
        if self.up:
            # Interpolate to the next resolution before filtering.
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        # Map w to one scale per input channel.
        style = self.affine(w)
        # All portraits share this bank of base convolution filters.
        weight = self.conv.weight
        # Sum squared weights over the two kernel axes, then over input channels.
        # Multiplying by squared styles gives one energy per portrait and filter.
        energy = F.linear(style.square(), weight.square().sum(dim=(2, 3)))
        # rsqrt gives 1 / sqrt(energy). The epsilon protects against division by zero.
        demod = (energy + 1e-8).rsqrt()
        # Scale the inputs to avoid building separate filters for each portrait.
        value = F.conv2d(x * style[:, :, None, None], weight, padding=1)
        # Multiply each output map by its own demod factor, then add its bias.
        value = value * demod[:, :, None, None] + self.conv.bias[None, :, None, None]
        # Keep a small slope for negative features so they can carry gradients.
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
        # Keep the z dimension for the training loop and the inference helpers.
        self.latent = latent
        # Map z to w with two learned linear layers and nonlinear activations.
        self.mapping = nn.Sequential(nn.Linear(latent, latent), nn.LeakyReLU(.2),
                                     nn.Linear(latent, latent), nn.LeakyReLU(.2))
        # Extra paths are enabled only by their corresponding model variant.
        self.rgb_skips = None
        self.early_refinements = None
        self.geometry_encoder = None
        self.spatial_geometry = kind == "filtered-spatial"
        if kind in filtered_kinds:
            # Start the 64 px model at a learned grid with 96 channels and size 4 x 4.
            self.constant = nn.Parameter(torch.randn(1, 96, 4, 4))
            # Apply two layers at 4 px before increasing the resolution.
            layers = [DemodulatedLayer(96, 96, latent), DemodulatedLayer(96, 96, latent)]
            for inp, out in ((96, 96), (96, 64), (64, 48), (48, 32)):
                # Double the size in the first layer and refine at the new size in the second.
                layers.extend((DemodulatedLayer(inp, out, latent, True), DemodulatedLayer(out, out, latent)))
            # Register the layers and project the final 32 feature channels to RGB.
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
        # The compact course model starts with 80 feature channels at 4 px.
        self.constant = nn.Parameter(torch.randn(1, 80, 4, 4))
        # The three upsampling layers take the grid through 8, 16, and 32 px.
        self.layers = nn.ModuleList([StyledLayer(80, 80, latent), StyledLayer(80, 64, latent, True),
                                     StyledLayer(64, 64, latent), StyledLayer(64, 48, latent, True),
                                     StyledLayer(48, 32, latent, True), StyledLayer(32, 32, latent)])
        # A 1 x 1 convolution converts features to RGB at each location.
        self.to_rgb = nn.Conv2d(32, 3, 1)
        if resolution == 64:
            # preserve the shared discriminator's initialization with the same seed
            with torch.random.fork_rng(devices=[]):
                self.layers.append(StyledLayer(32, 32, latent, True))

    def synthesize(self, w, alternate=None, cutoff=0, *, geometry=None):
        # Most model variants use style vectors without a geometry offset.
        shape_offset = None
        if self.geometry_encoder is not None:
            # A geometry-aware model expects x and y for 28 points per portrait.
            if geometry is None or geometry.shape != (len(w), 28, 2):
                raise ValueError("Supply 28 two-dimensional landmarks for each style.")
            if not self.spatial_geometry:
                # Flatten xy pairs when the encoder produces a global style offset.
                shape_offset = self.geometry_encoder(geometry.flatten(1))
        # Each portrait starts from the same learned grid.
        x = self.constant.expand(w.shape[0], -1, -1, -1)
        # Some variants accumulate RGB predictions across resolutions.
        rgb = None
        for i, layer in enumerate(self.layers):
            # Style mixing uses a second latent code from the cutoff layer onward.
            style = alternate if alternate is not None and i >= cutoff else w
            if shape_offset is not None and i < 6:
                # Inject the global geometry into the early synthesis layers.
                style = style + shape_offset
            # Apply this layer with the style chosen for each portrait.
            x = layer(x, style)
            if self.spatial_geometry and i == 5:
                # The spatial variant injects a heatmap at a fixed layer.
                x = x + self.geometry_encoder(landmark_heatmaps(geometry, x.shape[-1]))
            if self.early_refinements is not None and i in (1, 3, 5):
                # Refine selected feature maps with a style-conditioned residual.
                x = self.early_refinements[i // 2](x, style)
            if self.rgb_skips is not None and i in (1, 3, 5, 7):
                # Project the current features to three RGB channels.
                contribution = self.rgb_skips[i // 2](x)
                # Upsample the previous RGB result before adding it here.
                rgb = contribution if rgb is None else contribution + F.interpolate(
                    rgb, scale_factor=2, mode="bilinear", align_corners=False
                )
        # The final projection produces RGB at the target resolution.
        pixels = self.to_rgb(x)
        if rgb is not None:
            # Carry the accumulated lower-resolution RGB into the final image.
            pixels = pixels + F.interpolate(rgb, scale_factor=2, mode="bilinear", align_corners=False)
        # Use the same pixel range as the normalized training images.
        return pixels.tanh()

    def forward(self, z, alternate=None, cutoff=0, *, geometry=None):
        # Map the optional alternate latent using the same network as z.
        secondary = self.mapping(alternate) if alternate is not None else None
        # Synthesis takes mapped styles and returns image tensors.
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
        # Measure variation across portraits to help D detect repetitive batches.
        return (x.var(dim=0, unbiased=False) + 1e-8).sqrt().mean()

    def score_features(self, x):
        # A diagnostic run can pin the spread to a constant.
        spread = self.batch_spread(x) if self.fixed_spread is None else x.new_tensor(self.fixed_spread)
        # Broadcast the scalar as one extra channel at every image location.
        channel = spread.expand(x.shape[0], 1, x.shape[2], x.shape[3])
        # The final convolution sees both image features and batch variation.
        x = self.final(torch.cat((x, channel), dim=1))
        # Flatten the feature grid and return one real-or-fake logit per image.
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
    # Draw on CPU with a private RNG, then move the latents to the chosen device.
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device)


@torch.no_grad()
def generate(model, z, psi=1., centre=None, *, geometry=None):
    # Convert the input noise z into the mapped style w.
    w = model.mapping(z)
    # Truncation needs a mean style estimated for this model.
    if centre is not None:
        # At psi zero use the mean style. At psi one keep the original style.
        w = centre + psi * (w - centre)
    # Pass the resulting style through the generator to render the pixels.
    return model.synthesize(w, geometry=geometry)


def uint8_images(batch):
    # Move channels last and convert the model range to byte RGB for display.
    return ((batch.detach().cpu().permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
