"""A compact EDM-style diffusion model for 64 px portraits.

Preconditioning, noise distribution, loss weight and the Heun sampler follow
Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models"
(NeurIPS 2022), Table 1 and Algorithm 1. The denoiser is a small DDPM++-like U-Net
with adaptive group normalisation and self-attention at 16 and 8 px.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from anime_faces.structure.edges import face_structure_error, signed_contour_loss
from anime_faces.structure.wavelets import detail_energy

SIGMA_DATA = .5


class NoiseEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("freqs", torch.exp(-math.log(10_000) * torch.arange(dim // 2) / (dim // 2)))
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, 4 * dim))

    def forward(self, c_noise):
        # Encode noise at several frequencies so blocks can adapt to its level.
        angles = 1_000 * c_noise[:, None] * self.freqs[None]
        # Concatenate sine and cosine features and map them to the shared embedding.
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=1))


def zero(module):
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


class ResBlock(nn.Module):
    def __init__(self, inp, out, emb, dropout, *, residual_scale=math.sqrt(2)):
        super().__init__()
        self.residual_scale = residual_scale
        self.norm1 = nn.GroupNorm(32, inp)
        self.conv1 = nn.Conv2d(inp, out, 3, padding=1)
        self.affine = nn.Linear(emb, 2 * out)
        self.norm2 = nn.GroupNorm(32, out)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero(nn.Conv2d(out, out, 3, padding=1))
        self.skip = nn.Conv2d(inp, out, 1) if inp != out else nn.Identity()

    def forward(self, x, emb):
        # Normalize the input features before the first spatial convolution.
        h = self.conv1(F.silu(self.norm1(x)))
        # Let the noise embedding adjust each channel of the residual path.
        scale, shift = self.affine(emb)[:, :, None, None].chunk(2, dim=1)
        # Apply the learned scale and shift to normalized features.
        h = F.silu(self.norm2(h) * (1 + scale) + shift)
        # Drop out features during training and finish the residual branch.
        h = self.conv2(self.dropout(h))
        # Add the skip and control the scale of the summed features.
        return (h + self.skip(x)) / self.residual_scale


class Attention(nn.Module):
    def __init__(self, channels, head_dim=64, residual_scale=math.sqrt(2)):
        super().__init__()
        self.heads = max(1, channels // head_dim)
        self.residual_scale = residual_scale
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = zero(nn.Conv2d(channels, channels, 1))

    def forward(self, x, *, query_transform=None):
        # Read batch, channel, and spatial axes before flattening the grid.
        n, c, h, w = x.shape
        # Split the projected tensor into queries, keys, and values per head.
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        if query_transform is not None:
            q = query_transform(q, h, w)
        # Mix features across spatial locations and reshape back to the image grid.
        out = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(n, c, h, w)
        # Project the attention result and add it to the input features.
        return (x + self.proj(out)) / self.residual_scale


class UNet(nn.Module):
    """Levels at 64, 32, 16 and 8 px; attention where the resolution is in `attention`."""

    def __init__(self, base=96, mults=(1, 2, 2, 2), blocks=2, attention=(16, 8), dropout=.1,
                 layout_channels=0, multiscale_layout=False, attention32=False, bottleneck_blocks=0):
        super().__init__()
        emb = 4 * base
        self.embed = NoiseEmbedding(base)
        self.stem = nn.Conv2d(3, base, 3, padding=1)
        self.layout = zero(nn.Conv2d(layout_channels, base, 3, padding=1, bias=False)) if layout_channels else None
        self.layout_pyramid = nn.ModuleDict()
        self.down, skips, ch, res = nn.ModuleList(), [base], base, 64
        for level, mult in enumerate(mults):
            for _ in range(blocks):
                layers = nn.ModuleList([ResBlock(ch, base * mult, emb, dropout)])
                ch = base * mult
                if res in attention:
                    layers.append(Attention(ch))
                self.down.append(layers)
                skips.append(ch)
            if level < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                skips.append(ch)
                res //= 2
                if multiscale_layout:
                    self.layout_pyramid[str(len(self.down) - 1)] = nn.Sequential(
                        nn.Conv2d(layout_channels, ch, 3, padding=1, bias=False),
                        nn.SiLU(), zero(nn.Conv2d(ch, ch, 1, bias=False)))
        self.middle = nn.ModuleList([ResBlock(ch, ch, emb, dropout), Attention(ch), ResBlock(ch, ch, emb, dropout)])
        with torch.random.fork_rng(devices=[]):
            self.extra_middle = nn.ModuleList(
                ResBlock(ch, ch, emb, 0., residual_scale=1.) for _ in range(bottleneck_blocks)
            )
        self.up = nn.ModuleList()
        self.fine_attention, self.fine_stage = None, -1
        for level, mult in reversed(list(enumerate(mults))):
            if attention32 and res == 32:
                with torch.random.fork_rng(devices=[]):
                    self.fine_attention = Attention(base * mult, residual_scale=1.)
                self.fine_stage = len(self.up)
            for _ in range(blocks + 1):
                layers = nn.ModuleList([ResBlock(ch + skips.pop(), base * mult, emb, dropout)])
                ch = base * mult
                if res in attention:
                    layers.append(Attention(ch))
                self.up.append(layers)
            if level > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(ch, ch, 3, padding=1)]))
                res *= 2
        self.head = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), zero(nn.Conv2d(ch, 3, 3, padding=1)))

    @staticmethod
    def _run(layers, x, emb):
        for layer in layers:
            x = layer(x, emb) if isinstance(layer, ResBlock) else layer(x)
        return x

    def _encode(self, x, c_noise, layout, layout_strength):
        # Build one noise embedding per image for all residual blocks.
        emb = self.embed(c_noise)
        # Convert the noised RGB canvas into feature channels.
        x = self.stem(x)
        if layout_strength == 0.:
            layout = None
        if layout is not None:
            # Add the optional layout guide to the first feature map.
            x = x + layout_strength * self.layout(layout)
        # Save the first map for the matching high-resolution decoder block.
        skips = [x]
        for index, layers in enumerate(self.down):
            # Apply the next encoder stage and lower the resolution when configured.
            x = self._run(layers, x, emb)
            if layout is not None and (stage := str(index)) in self.layout_pyramid:
                # Resize the layout to the stage's feature grid before adding it.
                guide = F.adaptive_avg_pool2d(layout, x.shape[-2:])
                x = x + layout_strength * self.layout_pyramid[stage](guide)
            # Keep each stage result for a skip connection on the way back up.
            skips.append(x)
        # Process the coarsest grid before returning to higher resolutions.
        x = self._run(self.middle, x, emb)
        return self._run(self.extra_middle, x, emb), emb, skips

    def forward(self, x, c_noise, layout=None, *, layout_strength=1.):
        # Encode once and keep the saved feature maps and the noise embedding.
        x, emb, skips = self._encode(x, c_noise, layout, layout_strength)
        for index, layers in enumerate(self.up):
            if isinstance(layers[0], ResBlock):
                # Reuse encoder features at the matching resolution.
                x = torch.cat((x, skips.pop()), dim=1)
            # Process the combined features or upsample to the next grid.
            x = self._run(layers, x, emb)
            if index == self.fine_stage:
                x = self.fine_attention(x)
        # Convert the final features to the network's three-channel prediction.
        return self.head(x)


class Denoiser(nn.Module):
    """D(x; σ) = c_skip x + c_out F(c_in x; c_noise), EDM Table 1."""

    def __init__(self, **unet):
        super().__init__()
        self.net = UNet(**unet)

    def forward(self, x, sigma, layout=None, *, layout_strength=1.):
        # Broadcast one sigma per image across its channels and pixels.
        sigma = sigma.reshape(-1, 1, 1, 1)
        # At low noise the skip path keeps most of the input.
        c_skip = SIGMA_DATA ** 2 / (sigma ** 2 + SIGMA_DATA ** 2)
        # c_out sets how much the raw network can change the clean estimate.
        c_out = sigma * SIGMA_DATA / (sigma ** 2 + SIGMA_DATA ** 2).sqrt()
        # c_in divides by the expected standard deviation of the noisy input.
        c_in = 1 / (sigma ** 2 + SIGMA_DATA ** 2).sqrt()
        # Pass one log-noise value per image to the noise embedding.
        c_noise = sigma.flatten().log() / 4
        # Blend the noisy input with the scaled network prediction.
        return c_skip * x + c_out * self.net(c_in * x, c_noise, layout, layout_strength=layout_strength)

    def mid_features(self, x, sigma):
        sigma = sigma.reshape(-1, 1, 1, 1)
        scale = 1 / (sigma ** 2 + SIGMA_DATA ** 2).sqrt()
        middle, _, _ = self.net._encode(scale * x, sigma.flatten().log() / 4, None, 1.)
        return middle


def trajectory_feature_error(teacher, noisy, clean, predicted, sigma):
    """Match frozen midblock features halfway from noisy to clean."""
    with torch.no_grad():
        reference = teacher.mid_features((noisy + clean) * .5, sigma * .5)
    features = teacher.mid_features((noisy + predicted) * .5, sigma * .5)
    return (features.float() - reference.float()).square().mean((1, 2, 3))


def luminance_edges(images):
    coefficients = images.new_tensor((.299, .587, .114))[None, :, None, None]
    intensity = (images * coefficients).sum(dim=1)
    return intensity.diff(dim=-1).abs(), intensity.diff(dim=-2).abs()


def luminance_edge_error(predicted, target):
    """Measure differences in horizontal and vertical luminance edge magnitudes."""
    differences = [(output - reference).abs().mean((1, 2))
                   for output, reference in zip(luminance_edges(predicted), luminance_edges(target))]
    return (differences[0] + differences[1]) / 2


def masked_context(images, editable):
    """Expose known RGB pixels and a channel that identifies the missing region."""
    return torch.cat((images.masked_fill(editable, 0), editable.to(images.dtype)), dim=1)


def edm_noise_levels(count, generator=None, p_mean=-1.2, p_std=1.2):
    # Draw log sigma from a normal distribution and exponentiate to keep sigma positive.
    return (torch.randn(count, generator=generator, device="cpu") * p_std + p_mean).exp()


def edm_loss(model, images, generator=None, p_mean=-1.2, p_std=1.2, *, noise_levels=None, spatial_weight=None,
             weight_interval=(0., math.inf), contour_weight=0., contour_interval=(.06, .5),
             geometry_probe=None, geometry_weight=0., geometry_valid=None,
             perceptual_teacher=None, perceptual_weight=0., wavelet_weight=0., signed_edge_weight=0.,
             structure_map=None, structure_weight=0., structure_standardized=False,
             p2_gamma=0., return_prediction=False):
    """Denoising loss with log-normal σ and weight λ(σ) = (σ² + σ_d²) / (σ σ_d)².

    The optional prediction and noise level let auxiliary losses reuse the same pass.
    """
    # Give each image its own noise level and use the clean image as its target.
    sigma = edm_noise_levels(len(images), generator, p_mean, p_std) if noise_levels is None else noise_levels
    # Move the sampled noise levels to the device holding the batch.
    sigma = sigma.to(images.device)
    # Draw independent standard Gaussian noise for each channel and pixel.
    noise = torch.randn(images.shape, generator=generator, device="cpu").to(images.device)
    # Scale the noise by each image's sigma before adding it.
    noisy = images + sigma[:, None, None, None] * noise
    # Predict the clean RGB images from the noisy inputs and their levels.
    denoised = model(noisy, sigma)
    # EDM weights the squared error by the inverse squared output scale.
    weight = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
    # The original clean image supplies the target for each pixel.
    residual = denoised - images
    # Broadcast the per-image weight over the squared pixel errors.
    error = weight[:, None, None, None] * residual.square()
    if p2_gamma:
        # keep mean multiplier fixed so the ablation changes relative noise priority
        priority = (1 + (SIGMA_DATA / sigma).square()).pow(-p2_gamma)
        error = error * (priority / priority.mean())[:, None, None, None]
    if spatial_weight is not None:
        # Apply the region weights only inside the designated noise interval.
        selected = (sigma >= weight_interval[0]) & (sigma <= weight_interval[1])
        error = error * torch.where(selected[:, None, None, None], spatial_weight, 1.)
    # Average the weighted error over the whole batch and all pixel values.
    loss = error.mean()
    if contour_weight or signed_edge_weight:
        active = (sigma >= contour_interval[0]) & (sigma <= contour_interval[1])
    if contour_weight:
        loss = loss + contour_weight * (active * luminance_edge_error(denoised, images)).mean()
    if signed_edge_weight:
        edges = signed_contour_loss(denoised.float(), images.float(), per_image=True)
        loss = loss + signed_edge_weight * (active * edges).mean()
    if wavelet_weight:
        detail_active = (sigma >= .06) & (sigma <= .5)
        loss = loss + wavelet_weight * (detail_active * weight * detail_energy(residual.float())).mean()
    if geometry_weight:
        active = (sigma >= .25) & (sigma <= 1.) & geometry_valid
        with torch.no_grad():
            target = geometry_probe(images)
        predicted = geometry_probe(denoised.clamp(-1, 1).to(images.dtype))
        shape_error = F.smooth_l1_loss(predicted, target, beta=.1, reduction="none").mean((1, 2))
        loss = loss + geometry_weight * (active * shape_error).mean()
    if structure_weight:
        active = (sigma >= .25) & (sigma <= 1.) & geometry_valid
        structure = face_structure_error(denoised.float(), images.float(), structure_map.float(),
                                         standardize=structure_standardized)
        loss = loss + structure_weight * (active * structure).mean()
    if perceptual_weight:
        loss = loss + perceptual_weight * trajectory_feature_error(perceptual_teacher, noisy, images, denoised, sigma).mean()
    return (loss, denoised, sigma) if return_prediction else loss


@torch.no_grad()
def sample(model, latents, steps=32, sigma_min=.002, sigma_max=80., rho=7., s_churn=0., s_noise=1.,
           guide=None, guidance=1., guidance_interval=(0., math.inf), *,
           churn_interval=(0., math.inf), churn_generator=None, conditioned_model=None, condition_min_sigma=0.,
           resample_steps=(), resample_generator=None, guidance_rescale=0.):
    """EDM Algorithm 1 (deterministic Heun) with optional churn from Algorithm 2.

    With `guide`, the denoiser is D_guide + w (D_model - D_guide): autoguidance with a weaker
    version of the same model (Karras et al., "Guiding a Diffusion Model with a Bad Version
    of Itself", NeurIPS 2024). w = 1 recovers the unguided model. The guide is
    evaluated only within the inclusive noise interval.
    Guidance rescaling blends the guided RGB prediction with a copy scaled to the base prediction's spread.
    A conditioned model can take over from the base model above a chosen noise level.
    A resampled step returns to its starting noise level once before repeating the reverse step.
    """
    # Keep the noisy canvas and model inputs on the latent tensor's device.
    device = latents.device
    # Store resampling indices as a set for membership checks inside the loop.
    resample_steps = set(resample_steps)
    # The final step ends at zero and cannot be selected for resampling.
    if resample_steps.difference(range(steps - 1)):
        raise ValueError("resampling requires a step with a positive destination noise level")

    def denoise(x, sigma):
        # Use the guide only when requested and within its configured noise band.
        guided = guide is not None and guidance != 1. and guidance_interval[0] <= sigma <= guidance_interval[1]
        # An optional layout-conditioned model can handle the high-noise part.
        active_model = conditioned_model if conditioned_model is not None and sigma >= condition_min_sigma else model
        # All portraits currently share the same sampling noise level.
        sigma = torch.full((len(x),), sigma, device=device)
        # The matched run uses one unguided prediction per denoiser call.
        if not guided:
            return active_model(x, sigma)
        # Predict the clean image with both the guide and the main model.
        weak = guide(x, sigma)
        base = active_model(x, sigma)
        # Amplify the difference between main and guide predictions.
        prediction = weak + guidance * (base - weak)
        if guidance_rescale:
            # Compare RGB spread over channels and space, separately per image.
            axes = (1, 2, 3)
            base_std = base.float().std(axes, correction=0, keepdim=True)
            prediction_std = prediction.float().std(axes, correction=0, keepdim=True)
            # Compute the scale to match the base model's spread when it is safe.
            scale = torch.where(prediction_std > 0, base_std / prediction_std.clamp_min(1e-12), 1.)
            # Blend the original guided prediction and its rescaled version.
            prediction = prediction * ((1 - guidance_rescale) + guidance_rescale * scale).to(prediction.dtype)
        return prediction

    def noise_like(x, generator):
        # An explicit CPU generator makes optional noise draws reproducible.
        if generator is None:
            return torch.randn_like(x)
        return torch.randn(x.shape, generator=generator, device="cpu", dtype=x.dtype).to(device)

    def heun_step(x, t_cur, t_next):
        # Estimate the slope as the gap from the clean prediction divided by sigma.
        d = (x - denoise(x, t_cur)) / t_cur
        # Euler predicts the first canvas at the next lower noise level.
        x_next = x + (t_next - t_cur) * d
        # Skip the second slope at zero to avoid division by zero.
        if t_next > 0:
            # Estimate the slope again at the predicted canvas and new sigma.
            d2 = (x_next - denoise(x_next, t_next)) / t_next
            # Heun repeats the step from the original canvas using both slopes.
            x_next = x + (t_next - t_cur) * (d + d2) / 2
        # Carry the corrected canvas into the next sampling interval.
        return x_next

    # Use double precision to construct the schedule on CPU.
    i = torch.arange(steps, dtype=torch.float64)
    # Interpolate in the power scale for finer spacing near low noise.
    t = (sigma_max ** (1 / rho) + i / max(steps - 1, 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    # Append zero for the final update to a clean image.
    t = torch.cat((t, torch.zeros(1, dtype=torch.float64)))
    t = t.tolist()  # MPS has no float64, so the schedule stays in Python floats
    # The initial canvas is Gaussian noise scaled to the first sigma.
    x = latents * t[0]
    for k in range(steps):
        # Take adjacent entries as the endpoints of this sampling interval.
        t_cur, t_next = t[k], t[k + 1]
        # Churn can briefly raise sigma. The matched run sets it to zero.
        gamma = min(s_churn / steps, math.sqrt(2) - 1) if churn_interval[0] <= t_cur <= churn_interval[1] else 0.
        # Use the raised level as the starting sigma for this interval.
        t_hat = t_cur * (1 + gamma)
        if gamma:
            # Add independent noise with the variance needed to reach t_hat.
            x = x + math.sqrt(t_hat ** 2 - t_cur ** 2) * s_noise * noise_like(x, churn_generator)
        # Move the canvas toward the clean prediction at the next sigma.
        x = heun_step(x, t_hat, t_next)
        if k in resample_steps:
            # Temporarily restore the starting variance and repeat denoising.
            increment = math.sqrt(t_cur ** 2 - t_next ** 2) * noise_like(x, resample_generator)
            x = heun_step(x + increment, t_cur, t_next)
    # Keep the final normalized RGB values inside the model's pixel range.
    return x.clamp(-1, 1)
