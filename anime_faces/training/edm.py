"""Train the compact EDM diffusion model on the screened 64 px train split.

Resumable: the full state (live and EMA weights, optimiser, step and random streams)
is saved with every checkpoint, and `--resume` continues from the latest one. Each
checkpoint also writes a grid of samples from fixed noise.
"""
import argparse
from hashlib import file_digest, sha256
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anime_faces.data.landmark_dataset import load, reviewed_exclusions
from anime_faces.models.edm import Denoiser, edm_loss, edm_noise_levels, sample
from anime_faces.models.edm_critic import DenoisingAdversary
from anime_faces.inference.edm_checkpoints import load_ema, unconditional_options
from anime_faces.training.batches import EpochBatches
from anime_faces.structure.balance import face_balance
from anime_faces.structure.edges import face_structure_support
from anime_faces.models.landmarks import LandmarkProbe
from anime_faces.models.stylegan import device_name, landmark_heatmaps

from anime_faces.paths import ARTIFACT_ROOT


FACE_WEIGHT_INTERVAL = (.08, .5)


def face_weights(points, strength):
    heatmap = landmark_heatmaps(points, 64).amax(dim=1, keepdim=True)
    weights = 1 + strength * heatmap
    return weights / weights.mean((-2, -1), keepdim=True)


def grid(images, path, columns=8):
    images = images.add(1).mul(127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    rows = len(images) // columns
    sheet = images[:rows * columns].reshape(rows, columns, 64, 64, 3).transpose(0, 2, 1, 3, 4).reshape(rows * 64, -1, 3)
    Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--epochs", type=int, help="shuffle the full train split once per epoch")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=1_000)
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--ema-halflife-kimg", type=float, default=250.)
    parser.add_argument("--ema-rampup", type=float, default=.05)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--interval", type=int, default=2_500)
    parser.add_argument("--seed", type=int, default=31)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--resume", action="store_true")
    initial.add_argument("--from-ema", type=Path, help="start a new optimisation run from an EMA checkpoint")
    parser.add_argument("--face-weight", type=float, default=0., help="extra training weight near annotated landmarks")
    parser.add_argument("--contour-weight", type=float, default=0., help="add low-noise luminance edge matching")
    parser.add_argument("--signed-edge-weight", type=float, default=0., help="match the direction and position of low-noise edges")
    parser.add_argument("--structure-weight", type=float, default=0., help="match fine and coarse contours around face landmarks")
    parser.add_argument("--structure-standardized", action="store_true", help="match face contours after luminance standardization")
    parser.add_argument("--p2-gamma", type=float, default=0.,
                        help="P2-inspired priority exponent on the RGB reconstruction loss")
    parser.add_argument("--wavelet-weight", type=float, default=0., help="add low-noise Haar detail matching")
    parser.add_argument("--geometry-weight", type=float, default=0., help="match denoised and clean landmark features")
    parser.add_argument("--geometry-probe", type=Path, help="path to a frozen anime landmark probe")
    parser.add_argument("--perceptual-weight", type=float, default=0., help="match features from a frozen denoising EMA")
    parser.add_argument("--perceptual-teacher", type=Path, help="checkpoint for the frozen perceptual denoiser")
    parser.add_argument("--adversarial-weight", type=float, default=0., help="add a critic loss on denoised portraits")
    parser.add_argument("--attention32", action="store_true", help="add one identity-initialised attention block at decoder resolution 32")
    parser.add_argument("--bottleneck-blocks", type=int, default=0,
                        help="add identity-initialised residual blocks at resolution 8")
    parser.add_argument("--reviewed-exclusions", type=Path, help="CSV of reviewed non-face archive paths to exclude")
    parser.add_argument("--synthetic-portraits", type=Path, help="screened 64 px RGB portraits in an NPZ archive")
    parser.add_argument("--synthetic-per-batch", type=int, default=0, help="replace this many real training slots in each batch")
    parser.add_argument("--synthetic-high-noise", action="store_true", help="put synthetic portraits in the noisiest batch slots")
    args = parser.parse_args()
    if args.batch < 1 or args.interval < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("batch size, checkpoint interval and epoch count must be positive")
    if args.epochs is not None and args.synthetic_per_batch:
        parser.error("full epochs require every retained real image to appear once")
    if args.bottleneck_blocks < 0:
        parser.error("--bottleneck-blocks must be non-negative")
    if (not 0 <= args.synthetic_per_batch < args.batch
            or bool(args.synthetic_per_batch) != (args.synthetic_portraits is not None)):
        parser.error("supply a synthetic archive and a positive replacement count below the batch size together")
    if args.synthetic_per_batch and (args.face_weight or args.geometry_weight or args.structure_weight):
        parser.error("synthetic portraits have no corresponding training landmarks")
    if args.synthetic_high_noise and not args.synthetic_per_batch:
        parser.error("--synthetic-high-noise requires a synthetic replacement count")
    if not np.isfinite(args.face_weight) or args.face_weight < 0:
        parser.error("--face-weight must be finite and non-negative")
    if not np.isfinite(args.contour_weight) or args.contour_weight < 0:
        parser.error("--contour-weight must be finite and non-negative")
    if not np.isfinite(args.signed_edge_weight) or args.signed_edge_weight < 0:
        parser.error("--signed-edge-weight must be finite and non-negative")
    if not np.isfinite(args.structure_weight) or args.structure_weight < 0:
        parser.error("--structure-weight must be finite and non-negative")
    if args.structure_standardized and not args.structure_weight:
        parser.error("--structure-standardized requires a positive --structure-weight")
    if not 0 <= args.p2_gamma <= 1:
        parser.error("--p2-gamma must be between 0 and 1")
    if not np.isfinite(args.wavelet_weight) or args.wavelet_weight < 0:
        parser.error("--wavelet-weight must be finite and non-negative")
    if not np.isfinite(args.adversarial_weight) or args.adversarial_weight < 0:
        parser.error("--adversarial-weight must be finite and non-negative")
    if (not np.isfinite(args.geometry_weight) or args.geometry_weight < 0
            or bool(args.geometry_weight) != (args.geometry_probe is not None)):
        parser.error("--geometry-weight must be finite and non-negative, with a probe for positive weights")
    if (not np.isfinite(args.perceptual_weight) or args.perceptual_weight < 0
            or bool(args.perceptual_weight) != (args.perceptual_teacher is not None)):
        parser.error("--perceptual-weight must be finite and non-negative, with an EMA for positive weights")
    device = device_name() if args.device == "auto" else args.device
    precision = args.precision
    if precision == "auto":
        precision = "bf16"
        if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            precision = "fp16"  # use native mixed precision on a T4
    if precision == "fp16" and device != "cuda":
        parser.error("fp16 training requires a CUDA device")
    if precision == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("this GPU has no native bfloat16 support, use --precision fp16 or auto")
    root = ARTIFACT_ROOT
    args.out.mkdir(parents=True, exist_ok=args.resume)

    excluded_paths = reviewed_exclusions(args.reviewed_exclusions)
    images, landmarks = load(root, exclude_paths=excluded_paths, splits=("train",))["train"]
    data = images.to(device).permute(0, 3, 1, 2).contiguous()  # uint8 on the device, 165 MB
    batches = EpochBatches(len(data), args.batch, args.seed + 20_000) if args.epochs is not None else None
    if batches is not None:
        args.steps = args.epochs * batches.steps_per_epoch
    split_hash = None
    if batches is not None:
        split_hash = sha256(images.numpy()).hexdigest()
    synthetic, synthetic_hash = None, None
    synthetic_rng = torch.Generator().manual_seed(args.seed + 2027)
    if args.synthetic_portraits is not None:
        with args.synthetic_portraits.open("rb") as file:
            synthetic_hash = file_digest(file, "sha256").hexdigest()
            file.seek(0)
            with np.load(file, allow_pickle=False) as archive:
                candidates = archive["images"]
        if (candidates.dtype != np.uint8 or candidates.ndim != 4 or candidates.shape[1:] != (64, 64, 3)
                or not len(candidates)):
            parser.error("synthetic portraits must be a nonempty uint8 array of 64 px RGB images")
        synthetic = torch.from_numpy(candidates).permute(0, 3, 1, 2).contiguous().to(device)
    geometry_valid = face_balance(landmarks)[2].to(device) if args.geometry_weight or args.structure_weight else None
    landmarks = landmarks.to(device) if args.face_weight or args.structure_weight else None

    torch.manual_seed(args.seed)
    architecture = unconditional_options(vars(args))
    model = Denoiser(**architecture).to(device)
    ema = Denoiser(**architecture).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    probe, probe_hash = None, None
    if args.geometry_probe is not None:
        with args.geometry_probe.open("rb") as file:
            probe_hash = file_digest(file, "sha256").hexdigest()
            file.seek(0)
            probe_weights = torch.load(file, map_location="cpu", weights_only=True)
        with torch.random.fork_rng(devices=[]):
            probe = LandmarkProbe().to(device).eval().requires_grad_(False)
        probe.load_state_dict(probe_weights)
    teacher, teacher_hash = None, None
    if args.perceptual_teacher is not None:
        with args.perceptual_teacher.open("rb") as file:
            teacher_hash = file_digest(file, "sha256").hexdigest()
            file.seek(0)
            with torch.random.fork_rng(devices=[]):
                teacher, _, teacher_config = load_ema(file, device)
        if teacher_config.get("layout_channels", 0):
            parser.error("use an unconditional EMA as the perceptual teacher")
        teacher.requires_grad_(False)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .999), eps=1e-8)
    adversary = DenoisingAdversary(device, args.seed + 1000) if args.adversarial_weight else None
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    accelerator = {"cuda": torch.cuda, "mps": torch.mps}.get(device)
    rng = torch.Generator().manual_seed(args.seed)
    fixed = torch.randn(64, 3, 64, 64, generator=torch.Generator().manual_seed(1234)).to(device)
    step = 0
    parent_step = None
    latest = args.out / "latest.pt"
    if args.from_ema:
        state = torch.load(args.from_ema, map_location="cpu", weights_only=False)
        for name in ("base", "dropout"):
            if state["config"][name] != getattr(args, name):
                parser.error(f"--{name} differs from the starting EMA configuration")
        add_attention = args.attention32 and not state["config"].get("attention32", False)
        old_blocks = state["config"].get("bottleneck_blocks", 0)
        new_prefixes = tuple(f"net.extra_middle.{index}." for index in range(old_blocks, args.bottleneck_blocks))
        if add_attention:
            new_prefixes += ("net.fine_attention.",)
        expected = {name for name in model.state_dict() if name.startswith(new_prefixes)}
        missing, unexpected = model.load_state_dict(state["ema"], strict=False)
        if unexpected or set(missing) != expected:
            parser.error("only newly added attention or bottleneck weights may be absent in the parent")
        ema.load_state_dict(model.state_dict())
        parent_step = state["step"]
        del state
    if args.resume:
        if not latest.is_file():
            parser.error(f"resume checkpoint missing: {latest}")
        state = torch.load(latest, map_location="cpu", weights_only=False)
        for name in ("batch", "base", "dropout", "lr", "warmup", "ema_halflife_kimg", "ema_rampup", "seed"):
            if state["config"][name] != getattr(args, name):
                parser.error(f"--{name.replace('_', '-')} differs from the saved training configuration")
        if state["config"].get("face_weight", 0.) != args.face_weight:
            parser.error("--face-weight differs from the saved training configuration")
        if state["config"].get("contour_weight", 0.) != args.contour_weight:
            parser.error("--contour-weight differs from the saved training configuration")
        if state["config"].get("signed_edge_weight", 0.) != args.signed_edge_weight:
            parser.error("--signed-edge-weight differs from the saved training configuration")
        if (state["config"].get("structure_weight", 0.) != args.structure_weight
                or state["config"].get("structure_standardized", False) != args.structure_standardized):
            parser.error("structure loss settings differ from the saved training configuration")
        if state["config"].get("p2_gamma", 0.) != args.p2_gamma:
            parser.error("--p2-gamma differs from the saved training configuration")
        if state["config"].get("wavelet_weight", 0.) != args.wavelet_weight:
            parser.error("--wavelet-weight differs from the saved training configuration")
        if (state["config"].get("geometry_weight", 0.) != args.geometry_weight
                or state["config"].get("geometry_probe_hash") != probe_hash):
            parser.error("geometry weight or probe differs from the saved training configuration")
        if (state["config"].get("perceptual_weight", 0.) != args.perceptual_weight
                or state["config"].get("perceptual_teacher_hash") != teacher_hash):
            parser.error("perceptual weight or teacher differs from the saved training configuration")
        if state["config"].get("attention32", False) != args.attention32:
            parser.error("--attention32 differs from the saved training configuration")
        if state["config"].get("bottleneck_blocks", 0) != args.bottleneck_blocks:
            parser.error("--bottleneck-blocks differs from the saved training configuration")
        if state["config"].get("adversarial_weight", 0.) != args.adversarial_weight:
            parser.error("--adversarial-weight differs from the saved training configuration")
        if state["config"].get("excluded_paths", []) != excluded_paths:
            parser.error("reviewed exclusions differ from the saved training configuration")
        if (bool(state["config"].get("epochs")) != bool(batches)
                or batches is not None and state["config"].get("split_hash") != split_hash):
            parser.error("sampling schedule or training split differs from the saved run")
        if (state["config"].get("synthetic_per_batch", 0) != args.synthetic_per_batch
                or state["config"].get("synthetic_hash") != synthetic_hash
                or state["config"].get("synthetic_high_noise", False) != args.synthetic_high_noise):
            parser.error("synthetic replacement settings differ from the saved training configuration")
        if synthetic is not None:
            synthetic_rng.set_state(state["synthetic_rng"])
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimiser.load_state_dict(state["optimiser"])
        if adversary is not None:
            adversary.load_state_dict(state["adversary"])
        rng.set_state(state["rng"])
        if state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if accelerator is not None and state["config"]["device"] == device and state.get("accelerator_rng") is not None:
            accelerator.set_rng_state(state["accelerator_rng"])
        step = state["step"]
        if batches is not None and step > args.steps:
            parser.error("the saved checkpoint is past the requested epoch count")
        parent_step = state["config"].get("parent_step")
        del state  # release the host copy of the checkpoint
    config = {**vars(args), "device": device, "precision": precision, "train_images": len(data),
              "parameters": sum(p.numel() for p in model.parameters()), "parent_step": parent_step,
              "excluded_paths": excluded_paths, "geometry_probe_hash": probe_hash,
              "perceptual_teacher_hash": teacher_hash, "synthetic_hash": synthetic_hash,
              "synthetic_images": len(synthetic) if synthetic is not None else 0}
    if batches is not None:
        config.update(steps_per_epoch=batches.steps_per_epoch, batch_order_seed=batches.seed,
                      split_hash=split_hash)
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(json.dumps(config, default=str), flush=True)

    log_path = args.out / "log.csv"
    elapsed_before_resume = 0.
    if batches is not None and args.resume and log_path.exists() and log_path.stat().st_size:
        lines = log_path.read_text().splitlines()
        retained = [row for row in lines[1:] if int(row.split(",", 1)[0]) <= step]
        elapsed_before_resume = float(retained[-1].rsplit(",", 1)[1]) if retained else 0.
        log_path.write_text("\n".join([lines[0], *retained]) + "\n")
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    log = log_path.open("a")
    if write_header:
        log.write("step,images,loss,lr,seconds\n")
        log.flush()
    if adversary is not None:
        critic_path = args.out / "adversary.csv"
        if not critic_path.exists():
            critic_path.write_text("step,edm_loss,generator_loss,critic_loss\n")
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    running, critic_losses, start = [], [], time.time()

    def export_ema(step):
        # Save EMA weights for inference and use fixed noise for progress grids.
        weights_path = args.out / f"ema-{step:06d}.pt"
        weights_temp = weights_path.with_suffix(".tmp")
        torch.save({"ema": ema.state_dict(), "config": config, "step": step}, weights_temp)
        weights_temp.replace(weights_path)
        sample_path = args.out / f"samples-{step:06d}.png"
        sample_temp = sample_path.with_suffix(".tmp.png")
        grid(sample(ema, fixed, steps=18), sample_temp)
        sample_temp.replace(sample_path)

    if args.resume and (step == args.steps or step % args.interval == 0):
        export_files = (f"ema-{step:06d}.pt", f"samples-{step:06d}.png")
        if not all((args.out / filename).is_file() for filename in export_files):
            export_ema(step)

    while step < args.steps:
        # Turn on training behavior such as residual-block dropout.
        model.train()
        # Use the epoch order when requested. Otherwise sample with replacement.
        indices = batches[step] if batches is not None else torch.randint(0, len(data), (args.batch,), generator=rng)
        # Move the sampled indices to the same device as the data.
        index = indices.to(device)
        # Draw one left-right flip flag per image and broadcast over its pixels.
        flip = (torch.rand(len(indices), generator=rng) < .5).to(device)[:, None, None, None]
        batch = data[index]
        # By default the loss draws its own noise levels for this batch.
        noise_levels = None
        if synthetic is not None:
            # The optional ablation replaces selected real images with synthetic ones.
            replacements = torch.randint(len(synthetic), (args.synthetic_per_batch,), generator=synthetic_rng).to(device)
            slots = slice(-args.synthetic_per_batch, None)
            if args.synthetic_high_noise:
                # Put synthetic examples only in the slots with the highest sigmas.
                noise_levels = edm_noise_levels(args.batch, rng)
                slots = noise_levels.topk(args.synthetic_per_batch).indices.to(device)
            batch[slots] = synthetic[replacements]
        # Normalize RGB bytes to [-1, 1] before using the flip flags.
        batch = batch.float().div(127.5).sub(1)
        batch = torch.where(flip, batch.flip(-1), batch)
        # Flip any spatial supervision together with the corresponding image.
        spatial_weight, structure_map = None, None
        if args.face_weight:
            # Convert the landmarks to weights that emphasize face regions.
            spatial_weight = face_weights(landmarks[index], args.face_weight)
            spatial_weight = torch.where(flip, spatial_weight.flip(-1), spatial_weight)
        if args.structure_weight:
            # Build the spatial support for the optional structure loss.
            support = face_structure_support(landmarks[index])
            structure_map = torch.where(flip, support.flip(-1), support)
        # Ramp the learning rate to its configured value.
        lr = args.lr * min(1., (step + 1) / args.warmup)
        # Apply the scheduled rate before this optimizer step.
        for group in optimiser.param_groups:
            group["lr"] = lr
        # Use mixed precision here when supported by the selected run.
        with torch.autocast(device, dtype=amp, enabled=amp is not None):
            # Predict clean images and measure the sigma-weighted denoising error.
            loss = edm_loss(model, batch, generator=rng, noise_levels=noise_levels, spatial_weight=spatial_weight,
                            weight_interval=FACE_WEIGHT_INTERVAL, contour_weight=args.contour_weight,
                            wavelet_weight=args.wavelet_weight, signed_edge_weight=args.signed_edge_weight,
                            geometry_probe=probe, geometry_weight=args.geometry_weight,
                            geometry_valid=geometry_valid[index] if geometry_valid is not None else None,
                            structure_map=structure_map, structure_weight=args.structure_weight,
                            structure_standardized=args.structure_standardized,
                            perceptual_teacher=teacher, perceptual_weight=args.perceptual_weight,
                            p2_gamma=args.p2_gamma,
                            return_prediction=adversary is not None)
        if adversary is not None:
            # This optional branch scores the same denoised batch with a critic.
            reconstruction, denoised, sigma = loss
            loss_g, loss_d = adversary.step(batch, denoised, sigma)
            critic_losses.append((reconstruction.detach().item(), loss_g.detach().item(), loss_d.item()))
            # Add the generator's critic term to the denoising objective.
            loss = reconstruction + args.adversarial_weight * loss_g
        # Clear the last update's gradients before differentiating this loss.
        optimiser.zero_grad(set_to_none=True)
        # Scale the loss for mixed precision when a scaler is active.
        scaler.scale(loss).backward()
        # Restore the actual gradient magnitudes before clipping them.
        scaler.unscale_(optimiser)
        # Limit the total gradient norm before updating the network.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        # Advance the optimizer and let the scaler adjust its next scale.
        scaler.step(optimiser)
        scaler.update()
        # Count this completed training update.
        step += 1

        # Compute EMA age in image draws, including repeated draws.
        seen = batches.seen(step) if batches is not None else step * args.batch
        # Use a shorter half-life at the start and cap it at the configured value.
        halflife = min(args.ema_halflife_kimg * 1_000, seen * args.ema_rampup)
        # Beta is the share of the old EMA that survives the current batch.
        beta = .5 ** (len(indices) / max(halflife, 1e-8))
        with torch.no_grad():
            for e, p in zip(ema.parameters(), model.parameters()):
                # Blend in the newly trained weights without tracking gradients.
                e.lerp_(p, 1 - beta)
        # Collect scalar losses until the next report interval.
        running.append(loss.item())
        epoch_end = batches is not None and step % batches.steps_per_epoch == 0
        if step % 100 == 0 or step == args.steps or epoch_end:
            # Stop if training has produced non-finite numbers.
            if not np.isfinite(running).all():
                raise ArithmeticError(f"Non-finite training loss at update {step}.")
            # Carry the previous session time into the current progress record.
            elapsed = elapsed_before_resume + time.time() - start
            log.write(f"{step},{seen},{np.mean(running):.5f},{lr:.6g},{elapsed:.1f}\n")
            log.flush()
            print(f"step {step} loss {np.mean(running):.4f} {time.time() - start:.0f}s", flush=True)
            # Reset the reporting window after writing its mean loss.
            running = []
            if adversary is not None:
                averages = ','.join(f'{value:.6f}' for value in np.mean(critic_losses, axis=0))
                with critic_path.open("a") as critic_log:
                    critic_log.write(f"{step},{averages}\n")
                critic_losses = []
        if step % args.interval == 0 or step == args.steps or epoch_end:
            # Preserve live weights, EMA, optimizer, RNG, and scaler state for resume.
            state = {"model": model.state_dict(), "ema": ema.state_dict(), "optimiser": optimiser.state_dict(),
                     "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                     "accelerator_rng": accelerator.get_rng_state() if accelerator is not None else None,
                     "scaler": scaler.state_dict(), "step": step, "config": config}
            if adversary is not None:
                state["adversary"] = adversary.state_dict()
            if synthetic is not None:
                state["synthetic_rng"] = synthetic_rng.get_state()
            # Swap in the new checkpoint after its full write completes.
            torch.save(state, args.out / "latest.tmp")
            (args.out / "latest.tmp").replace(latest)
            if batches is None or step == args.steps or step % args.interval == 0:
                # Publish inference weights and a fixed-noise sample grid.
                export_ema(step)
    log.close()


if __name__ == "__main__":
    main()
