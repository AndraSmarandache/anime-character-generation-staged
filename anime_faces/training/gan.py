"""Train or branch the native clean anime GAN with reproducible epoch order."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from anime_faces.data.audit import OUT
from anime_faces.paths import available_device, digest
from anime_faces.inference.gan_checkpoints import make_generator, safe_save
from anime_faces.models.native_gan import (
    DISPLAY_SEEDS, LATENT, CleanDiscriminator, augment, draw, seed_grid,
)
from anime_faces.training.batches import EpochBatches, ReplacementBatches
from anime_faces.training.structure_objective import prepare_structure
from anime_faces.models.stylegan import Discriminator as StyleDiscriminator


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--arm", choices=("baseline", "control", "anatomy"), default="baseline")
    duration = cli.add_mutually_exclusive_group(required=True)
    duration.add_argument("--epochs", type=int, help="Complete epochs within this stage.")
    duration.add_argument("--steps", type=int, help="Total updates within this stage.")
    cli.add_argument("--sample-with-replacement", action="store_true", help="Draw full independent batches instead of shuffled epochs.")
    cli.add_argument("--from-baseline", type=Path, help="Immutable complete checkpoint for either continuation.")
    cli.add_argument("--architecture", choices=("dcgan", "style-ada"), default="dcgan")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--width", type=int, default=24)
    cli.add_argument("--seed", type=int, default=261216)
    cli.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    cli.add_argument("--lr-g", type=float, default=.0002)
    cli.add_argument("--lr-d", type=float, default=.00025)
    cli.add_argument("--beta1", type=float, default=0.)
    cli.add_argument("--r1", type=float, default=1.)
    cli.add_argument("--r1-interval", type=int, default=16)
    cli.add_argument("--augment", type=float, default=.65)
    cli.add_argument("--ema-kimg", type=float, default=10.)
    cli.add_argument("--snapshot", type=int, default=1000)
    cli.add_argument("--branch-lr-scale", type=float, default=.7)
    cli.add_argument("--anatomy-weight", type=float, default=1.)
    cli.add_argument("--anatomy-ramp", type=int, default=1000)
    cli.add_argument("--anatomy-interval", type=int, default=2)
    structure_kind = cli.add_mutually_exclusive_group()
    structure_kind.add_argument("--structure-pose-reference", action="store_true")
    structure_kind.add_argument("--structure-project-targets", action="store_true")
    structure_kind.add_argument("--structure-contours", action="store_true")
    structure_kind.add_argument("--structure-aperture", action="store_true")
    structure_kind.add_argument("--structure-diverse-contours", action="store_true")
    structure_kind.add_argument("--structure-eye-judge", type=Path)
    structure_kind.add_argument("--structure-face-judge", type=Path)
    cli.add_argument("--contour-range-fraction", type=float, default=1.)
    return cli


def train(args):
    if args.sample_with_replacement and args.epochs is not None:
        raise ValueError("Sampling with replacement requires an update count (--steps).")
    if (args.arm == "baseline") != (args.from_baseline is None):
        raise ValueError("Both continuations need the same pinned baseline checkpoint.")
    duration = args.epochs if args.epochs is not None else args.steps
    if min(duration, args.batch, args.width, args.r1_interval, args.ema_kimg,
           args.snapshot, args.anatomy_ramp, args.anatomy_interval) <= 0:
        raise ValueError("Training dimensions, duration, and intervals must be positive.")
    if (args.structure_pose_reference or args.structure_project_targets or args.structure_contours
        or args.structure_aperture or args.structure_diverse_contours or args.structure_eye_judge or args.structure_face_judge) and args.arm != "anatomy":
        raise ValueError("A structural loss variant belongs to the anatomy arm.")
    if not 0 < args.contour_range_fraction <= 1 or (args.contour_range_fraction < 1 and not args.structure_contours):
        raise ValueError("An adjusted contour target needs a range fraction in (0, 1].")
    if not 0 <= args.augment <= 1 or args.r1 < 0 or args.anatomy_weight < 0:
        raise ValueError("Invalid augmentation probability or regularization coefficient.")
    if min(args.lr_g, args.lr_d, args.branch_lr_scale) <= 0 or not 0 <= args.beta1 < 1:
        raise ValueError("Invalid Adam learning rate or beta.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = args.device if args.device != "auto" else available_device()
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / args.arm
    folder.mkdir(exist_ok=True)
    latest = folder / "latest.pt"
    data_path = args.out / "train.npy"
    config = {name: getattr(args, name) for name in (
        "batch", "width", "seed", "lr_g", "lr_d", "beta1", "r1", "r1_interval", "augment", "ema_kimg",
    )}
    use_style = args.architecture == "style-ada"
    if use_style:
        config["architecture"] = args.architecture
    if args.sample_with_replacement:
        config["sample_with_replacement"] = True
    # Pin the split bytes so a resume uses the same training data.
    config["train_sha256"] = digest(data_path)
    data = np.load(data_path, allow_pickle=False)
    if data.shape[1:] != (64, 64, 3) or data.dtype != np.uint8:
        raise ValueError("GAN input must be native 64 × 64 RGB uint8.")
    config["n"] = len(data)
    run = dict(arm=args.arm, device=device, source=digest(args.from_baseline) if args.from_baseline else None)
    if args.from_baseline:
        run["lr_scale"] = args.branch_lr_scale
        if use_style:
            run["ada_controller"] = "fixed-at-fork"
    anatomy, reference, structure_config = prepare_structure(args, device)
    run.update(structure_config)
    data = torch.from_numpy(data).to(device)
    batch_order = ReplacementBatches if args.sample_with_replacement else EpochBatches
    batches = batch_order(len(data), args.batch, args.seed + 20_000)
    generator = make_generator(config).to(device)
    discriminator = (StyleDiscriminator(resolution=64) if use_style else CleanDiscriminator(args.width)).to(device)
    ema = deepcopy(generator).eval().requires_grad_(False)
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr_g, betas=(args.beta1,.99), foreach=False)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr_d, betas=(args.beta1,.99), foreach=False)
    # Keep latent, augmentation, and style mixing draws independent.
    rng = torch.Generator().manual_seed(args.seed)
    aug_rng = torch.Generator().manual_seed(args.seed + 10_000)
    mix_rng = torch.Generator().manual_seed(args.seed + 11_000)
    probability, sign_count = args.augment, 0
    sign_total = torch.zeros((), device=device)
    offset = start = 0
    elapsed = 0.
    history = []
    source = latest if latest.is_file() else args.from_baseline
    if source:
        # Prefer this run's latest state. Otherwise start from the shared baseline.
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state["config"] != config or (source == latest and state["run"] != run):
            raise ValueError(f"Checkpoint settings or data changed: {source}")
        if source != latest and state["run"]["arm"] != "baseline":
            raise ValueError("The continuation start must be an unregularized baseline.")
        for target, key in ((generator, "generator"), (discriminator, "discriminator"), (ema, "ema"),
                            (opt_g, "optimizer_g"), (opt_d, "optimizer_d")):
            target.load_state_dict(state[key])
        rng.set_state(state["rng"])
        aug_rng.set_state(state["aug_rng"])
        if use_style:
            mix_rng.set_state(state["mix_rng"])
            probability, saved_sign_total, sign_count = state["ada"]
            sign_total.fill_(saved_sign_total)
        offset = state["step"]
        if source == latest:
            history, start, elapsed = state["history"], state["start"], state["elapsed"]
        else:
            start = offset
            for opt, rate in ((opt_g, args.lr_g), (opt_d, args.lr_d)):
                opt.param_groups[0]["lr"] = rate * args.branch_lr_scale
    stop = start + (duration if args.epochs is None else duration*batches.steps_per_epoch)
    if stop <= offset:
        print(f"{args.arm} already reached step {offset}; target {stop}", flush=True)
        return
    print(json.dumps({**config, **run, "offset": offset, "stop": stop, "steps_per_epoch": batches.steps_per_epoch}),
          flush=True)
    began = monotonic()
    report = torch.zeros(8, device=device)
    since_report = offset
    log_file = folder / "progress.json"
    fixed = DISPLAY_SEEDS

    # Resume at the next unfinished update and stop at this stage's target.
    for index in range(offset, stop):
        # Use the saved batch schedule to choose the real portraits for this step.
        ids = batches[index]
        # Convert byte RGB to channels-first floats in the range from -1 to 1.
        real = data[ids.to(device)].permute(0, 3, 1, 2).float().div_(127.5).sub_(1).contiguous()
        # The layer stack determines how many latent values each portrait needs.
        latent = getattr(generator, "latent", LATENT)
        # Draw one input noise vector per portrait from the latent RNG.
        noise = torch.randn((len(ids), latent), generator=rng).to(device)
        # With one latent, all synthesis layers use the same mapped style.
        synthesis_inputs = (noise,)
        # Use style mixing on half of the StyleGAN updates in expectation.
        if use_style and torch.rand((), generator=mix_rng).item() < .5:
            # Draw an independent latent for the later synthesis layers.
            alternate = torch.randn((len(ids), latent), generator=mix_rng).to(device)
            # Choose an even layer index to switch at a resolution boundary.
            boundary = 2 * int(torch.randint(1, len(generator.layers)//2, (), generator=mix_rng))
            # Pass both latents and the switch point to the generator.
            synthesis_inputs = (noise, alternate, boundary)
        # Keep the generated batch in memory for both optimizer steps.
        fake = generator(*synthesis_inputs)

        # Enable gradients on D for the real-versus-fake update.
        discriminator.train().requires_grad_(True)
        # Clear gradients left by the previous discriminator update.
        opt_d.zero_grad(set_to_none=True)
        # Run the more expensive R1 calculation only at the configured interval.
        reg_now = args.r1 > 0 and index % args.r1_interval == 0
        # Score augmented real images using the current ADA probability.
        real_logits = discriminator(augment(real, aug_rng, probability))
        # Detach the generated pixels during the discriminator update.
        fake_logits = discriminator(augment(fake.detach(), aug_rng, probability))
        # The signs reward high scores for real images and low scores for fake images.
        loss_d = F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
        # Use zero for logging on updates that skip R1.
        r1 = real.new_zeros(())
        if reg_now:
            # R1 penalizes how sharply D changes with real input pixels.
            real.requires_grad_(True)
            # The R1 gradient is measured on the clean real images.
            clean_score = discriminator(real)
            # Keep the gradient graph so R1 can update D weights.
            slopes, = torch.autograd.grad(clean_score.sum(), real, create_graph=True)
            # Multiply by the interval to preserve the average R1 weight.
            r1 = slopes.flatten(1).square().sum(1).mean() * (.5 * args.r1 * args.r1_interval)
            # Include R1 in D's backward pass.
            loss_d = loss_d + r1
        # Differentiate the combined discriminator loss with respect to D.
        loss_d.backward()
        # Apply the discriminator optimizer update before training G.
        opt_d.step()

        # Freeze D weights while passing gradients through D to the generator.
        discriminator.eval().requires_grad_(False)
        # Clear gradients left by the previous generator update.
        opt_g.zero_grad(set_to_none=True)
        # Reward fake portraits that receive high scores from the updated D.
        adversarial = F.softplus(-discriminator(augment(fake, aug_rng, probability))).mean()
        # The structural penalty and weight are zero on inactive steps.
        structure = adversarial.new_zeros(())
        weight = 0.
        # Count contour intervals from the start of the anatomy continuation.
        if args.arm == "anatomy" and (index-start) % args.anatomy_interval == 0:
            # Ramp in the contour loss and compensate for skipped updates.
            weight = args.anatomy_weight * min(1., (index-start+1)/args.anatomy_ramp) * args.anatomy_interval
            if reference is None:
                # Some anatomy objectives need only the current fake portraits.
                structure = anatomy(fake)
            else:
                with torch.no_grad():
                    # The frozen EMA sees the same latents and style mixing.
                    reference_portraits = reference(*synthesis_inputs)
                # A paired loss compares the output with the original EMA portrait.
                structure = anatomy(fake, reference_portraits)
        # Combine the image realism objective with the scheduled geometry penalty.
        (adversarial + weight*structure).backward()
        # Update live generator weights with Adam.
        opt_g.step()
        with torch.no_grad():
            # Update the EMA on an image-count timescale for later sampling.
            ema_images = min(args.ema_kimg * 1000, max(1, batches.seen(index+1) * .12))
            # One half-life of draws leaves half the earlier EMA contribution.
            ratio = 1 - .5**(len(ids)/ema_images)
            # Move all EMA parameters toward the newly updated live weights.
            torch._foreach_lerp_(tuple(ema.parameters()), tuple(generator.parameters()), ratio)
            for average, live in zip(ema.buffers(), generator.buffers(), strict=True):
                # Average floating-point buffers and copy discrete state directly.
                if average.is_floating_point():
                    average.lerp_(live, ratio)
                else:
                    average.copy_(live)
            # Accumulate batch statistics without retaining a gradient graph.
            report += torch.stack((loss_d, adversarial, r1, structure, weight*structure,
                                   real_logits.mean(), fake_logits.mean(), (real_logits > 0).float().mean())).detach()

        # Report completed updates with one-based numbering.
        step = index + 1
        # The continuation arms keep the probability saved at the fork.
        if use_style and args.arm == "baseline":
            # ADA tracks the fraction of real logits above zero.
            sign_total.add_((real_logits.detach() > 0).sum())
            # Count real examples so the rate is weighted by batch size.
            sign_count += len(ids)
            # Adjust p after every four completed discriminator updates.
            if step % 4 == 0:
                # The sign of rate minus target decides which way to move p.
                adjustment = np.sign(float(sign_total)/sign_count-.8) * sign_count/500_000
                # Cap p at 0.65 to limit the fraction of altered images.
                probability = float(np.clip(probability+adjustment, 0., .65))
                # Clear the count and total before collecting the next window.
                sign_total.zero_()
                sign_count = 0
        # Use the step within this stage for logging and snapshot intervals.
        stage_step = step - start
        # Save at the snapshot interval and also at the exact end of the run.
        snapshot = stage_step % args.snapshot == 0 or step == stop
        if stage_step % 100 == 0 or snapshot:
            # Average the accumulated statistics over updates since the last row.
            values = (report / (step - since_report)).tolist()
            # Stop before recording a bad run state if the values diverge.
            if not np.isfinite(values).all():
                raise ArithmeticError(f"Nonfinite training measurements at step {step}.")
            # Start a new window for the next progress row.
            since_report = step
            report.zero_()
            names = ("D", "G", "r1", "structure", "weighted_structure", "real_logit", "fake_logit", "real_positive")
            # Record both update count and image draws, including repeated draws.
            row = {
                "step": step, "stage_step": stage_step, "epochs": batches.seen(step)/len(data),
                "images_seen": batches.seen(step), "seconds": elapsed+monotonic()-began,
                "augment_probability": probability,
                **dict(zip(names, values, strict=True)),
            }
            # Persist the new row by swapping in a complete JSON file.
            history.append(row)
            progress_pending = log_file.with_suffix(".pending")
            progress_pending.write_text(json.dumps(history, indent=2) + "\n")
            progress_pending.replace(log_file)
            # Print fewer rows than we save so terminal logs stay readable.
            if stage_step % 500 == 0 or snapshot:
                print(json.dumps(row), flush=True)
        if snapshot:
            # Save the weights, optimizers, and RNG state needed for exact resume.
            state = {
                "config": config, "run": run, "step": step, "start": start, "elapsed": row["seconds"],
                "history": history, "rng": rng.get_state(), "aug_rng": aug_rng.get_state(),
                "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                "ema": ema.state_dict(), "optimizer_g": opt_g.state_dict(), "optimizer_d": opt_d.state_dict(),
            }
            if use_style:
                # Preserve the partially filled ADA window and the mixing RNG.
                state.update(mix_rng=mix_rng.get_state(), ada=(probability, float(sign_total), sign_count))
            safe_save(latest, state)
            label = f"{args.arm} · {_format_number(step)} actualizări"
            # Compare progress with fixed latents sampled from the EMA generator.
            seed_grid(draw(ema, fixed, device), fixed, label).save(folder / f"step-{step:06}.png")
            snapshot_path = folder / f"checkpoint-{step:06}.pt"
            if not snapshot_path.exists():
                # Keep a versioned link to the current snapshot before latest moves.
                snapshot_path.hardlink_to(latest)


def _format_number(value):
    return format(value, ",").replace(",", " ")


def main():
    train(parser().parse_args())


if __name__ == "__main__":
    main()
