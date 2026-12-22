"""The matched 32 × 32 adversarial and perceptual course experiment."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from anime_faces.inference.gan_checkpoints import safe_save
from anime_faces.models.stylegan import Discriminator, Generator, normal, uint8_images
from anime_faces.paths import available_device
from anime_faces.training.features import feature_net, features
from anime_faces.visuals.grids import sheet


_LOSS_COLUMNS = ["phase", "step", "D", "G_adversarial", "feature_l1", "G_total", "seconds"]


def _feature_loss(encoder, real, fake):
    # The baseline has no feature extractor and adds no perceptual penalty.
    if encoder is None:
        return fake.new_zeros(())
    # Build a constant target from real images with no gradient tracking.
    with torch.no_grad():
        # Keep one mean per feature channel by reducing batch, height, and width.
        target = features(encoder, real).mean(dim=(0, 2, 3))
    # Match the generated channel means to the real means using mean absolute error.
    return F.l1_loss(features(encoder, fake).mean(dim=(0, 2, 3)), target)


class _CourseRun:
    """Shared 32 px models, optimizers, and monitoring state."""

    def __init__(self, data, out, batch, seed, weight, device):
        self.data = data
        self.out = out
        self.batch = batch
        self.weight = weight
        self.device = device
        self.generator = Generator().to(device)
        self.discriminator = Discriminator().to(device)
        self.ema = deepcopy(self.generator).eval().requires_grad_(False)
        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=.0003, betas=(0., .99))
        self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=.00025, betas=(0., .99))
        self.fixed = normal((32, self.generator.latent), seed + 1000, device)
        self.rows = []
        self.started = monotonic()

    def stateful_objects(self):
        return self.generator, self.discriminator, self.ema, self.opt_g, self.opt_d

    def update(self, rng, encoder):
        # Draw a batch of training indices with replacement.
        indices = torch.randint(len(self.data), (self.batch,), generator=rng).to(self.device)
        # Scale the real RGB bytes to match the generator output range.
        real = self.data[indices].float().div_(127.5).sub_(1)
        # Draw one input latent per real image in the batch.
        z = torch.randn(len(indices), self.generator.latent, generator=rng).to(self.device)
        # Generate the fake batch once for use in both optimizer steps.
        fake = self.generator(z)

        # Train the discriminator first.
        self.discriminator.requires_grad_(True)
        # Score the real batch using D's current weights.
        real_score = self.discriminator(real)
        # Detach fake portraits so this backward pass only updates D.
        fake_score = self.discriminator(fake.detach())
        # Push real scores up and generated scores down.
        loss_d = F.softplus(-real_score).mean() + F.softplus(fake_score).mean()
        # Clear old D gradients, compute new gradients, and apply the update.
        self.opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        self.opt_d.step()

        # Freeze D during G's update but keep its gradient to the fake pixels.
        self.discriminator.requires_grad_(False)
        # Reward fake portraits that D now scores as real.
        adversarial = F.softplus(-self.discriminator(fake)).mean()
        # Gradients through the frozen encoder still reach the fake portraits.
        perceptual = _feature_loss(encoder, real, fake)
        # Add the scaled feature-matching term to G's usual objective.
        loss_g = adversarial + self.weight * perceptual
        # Clear old G gradients, compute this update, and apply it.
        self.opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        self.opt_g.step()

        with torch.no_grad():
            for average, live in zip(self.ema.parameters(), self.generator.parameters(), strict=True):
                # Move the sampled generator one percent toward the live weights.
                average.lerp_(live, .01)
        # Return the separate terms so the report can distinguish them.
        return loss_d, adversarial, perceptual, loss_g

    def phase(self, name, steps, offset, rng_seed, encoder=None):
        rng = torch.Generator().manual_seed(rng_seed)
        for step in range(1, steps + 1):
            update = offset + step
            losses = self.update(rng, encoder)
            show_grid = step in (1, steps) or step % 1000 == 0
            if show_grid or step % 50 == 0:
                stats = [float(loss.detach().cpu()) for loss in losses]
                elapsed = round(monotonic() - self.started, 2)
                if not np.isfinite([*stats, elapsed]).all():
                    raise ArithmeticError(f"Non-finite training statistic in {name} at {update}.")
                self.rows.append([name, update, *stats, elapsed])
            if show_grid:
                with torch.no_grad():
                    sheet(uint8_images(self.ema(self.fixed))).save(self.out / f"{name}-{update:04}.png")
                print(f"{name} {update:5} | D {stats[0]:.3f} | G {stats[1]:.3f}", flush=True)
        safe_save(self.out / f"{name}.pt", self.ema.state_dict())


def run_experiment(train_path, out, warmup=8000, extension=2000, batch=32, seed=28, weight=.1,
                   *, device=None):
    """Run the shared warmup and the two continuations from identical state."""
    # Load the fixed training array and check its shape and dtype.
    pixels = np.load(train_path, allow_pickle=False)
    if pixels.ndim != 4 or pixels.shape[1:] != (32, 32, 3) or pixels.dtype != np.uint8 or not len(pixels):
        raise ValueError("The course experiment requires nonempty 32 × 32 RGB uint8 data.")
    if min(warmup, extension, batch) < 1:
        raise ValueError("Training durations and batch size must be positive.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = device or available_device()
    # Seed weight initialization before creating the shared course models.
    torch.manual_seed(seed)
    # Reorder HWC byte images to the CHW layout used by convolution.
    data = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous().to(device)
    run = _CourseRun(data, out, batch, seed, weight, device)
    # Train the common adversarial warmup before starting either extension.
    run.phase("warmup", warmup, 0, seed)
    # Save the models and optimizer state at the common starting point.
    fork = [deepcopy(obj.state_dict()) for obj in run.stateful_objects()]
    # Continue with the adversarial objective alone for the baseline arm.
    run.phase("baseline", extension, warmup, seed + 1)
    # Undo the baseline updates before running the perceptual continuation.
    for obj, state in zip(run.stateful_objects(), fork, strict=True):
        obj.load_state_dict(state)
    # Reuse the continuation seed to compare the effect of feature matching.
    run.phase("perceptual", extension, warmup, seed + 1, feature_net(device))
    # Combine the logged warmup and continuation values into one table.
    log = pd.DataFrame(run.rows, columns=_LOSS_COLUMNS)
    log.to_csv(out / "losses.csv", index=False)
    return log
