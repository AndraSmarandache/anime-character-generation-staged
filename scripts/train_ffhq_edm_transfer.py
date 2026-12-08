"""Fine-tune the intact NVIDIA FFHQ 64 px denoiser on the anime training split."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import torch

from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.portrait_grid import labelled_rows, to_uint8
from src.diffusion import edm_loss, sample
from src.stylegan import device_name


FFHQ_SHA256 = "f6f8f24a2b46ae79807b0f919e2550c6ed37cc3f8b7a2100629092cad9b5d2f5"
EDM_REVISION = "008a4e5316c8e3bfe61a62f874bddba254295afb"


def source_model(checkpoint, vendor):
    revision = subprocess.check_output(
        ["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != EDM_REVISION:
        raise ValueError(f"Expected NVIDIA EDM revision {EDM_REVISION}.")
    sys.path.insert(0, str(vendor.resolve()))
    with checkpoint.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != FFHQ_SHA256:
            raise ValueError("Expected the NVIDIA EDM FFHQ-64 unconditional VP checkpoint.")
        file.seek(0)
        model = pickle.load(file)["ema"]
    if (model.img_resolution, model.img_channels, model.label_dim, model.sigma_data) != (64, 3, 0, .5):
        raise ValueError("The source must be an unconditional 64 px EDM with sigma_data=0.5.")
    return model


def trainable_parameters(model, arm):
    if arm == "full":
        return dict(model.named_parameters())
    if arm == "attention":
        return {name: value for name, value in model.named_parameters()
                if ".qkv." in name or ".proj." in name}
    return {name: value for name, value in model.named_parameters()
            if name.startswith(("model.dec.32x32_", "model.dec.64x64_"))}


@torch.inference_mode()
def draw(model, noise, steps):
    model.eval()
    return np.concatenate([to_uint8(sample(model, batch, steps=steps).cpu()) for batch in noise.split(4)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--vendor", type=Path, required=True, help=f"local NVlabs/edm checkout at {EDM_REVISION}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--from-adapted", type=Path, help="start a new optimiser from a saved EMA parameter file")
    parser.add_argument("--arm", choices=("decoder", "attention", "full"), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=226501)
    parser.add_argument("--sample-seed", type=int, default=226502)
    parser.add_argument("--sample-count", type=int, default=16)
    parser.add_argument("--solver-steps", type=int, default=40)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.sample_count) < 1 or args.solver_steps < 2:
        parser.error("use positive counts and at least two solver steps")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")

    torch.set_num_threads(3)
    device = device_name() if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    model = source_model(args.checkpoint, args.vendor)
    if args.from_adapted is not None:
        adapted = torch.load(args.from_adapted, map_location="cpu", weights_only=True)
        if not adapted or not adapted.keys() <= dict(model.named_parameters()).keys():
            parser.error("--from-adapted must contain compatible EMA parameters from a transfer run")
        model.load_state_dict(adapted, strict=False)
    model.to(device)
    model.requires_grad_(False)
    params = trainable_parameters(model, args.arm)
    if not params:
        raise ValueError("No trainable parameters were found in the source model.")
    for value in params.values():
        value.requires_grad_(True)
    average = {name: value.detach().clone() for name, value in params.items()}
    optimiser = torch.optim.Adam(params.values(), lr=args.lr)
    root = Path(__file__).resolve().parents[1]
    excluded = reviewed_exclusions(args.reviewed_exclusions)
    images, _ = load(root, exclude_paths=excluded)["train"]
    images = images.to(device).permute(0, 3, 1, 2).contiguous()
    noise = torch.randn(args.sample_count, 3, 64, 64, generator=torch.Generator().manual_seed(args.sample_seed)).to(device)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "device": device, "images": len(images), "excluded_paths": sorted(excluded),
              "trainable_params": sum(value.numel() for value in params.values()),
              "total_params": sum(p.numel() for p in model.parameters()), "source_sha256": FFHQ_SHA256,
              "vendor_revision": EDM_REVISION}
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    source = draw(model, noise, args.solver_steps)
    initial_name = "ffhq-source" if args.from_adapted is None else "initial-portraits"
    initial_label = "FFHQ source" if args.from_adapted is None else "Initial anime EMA"
    np.savez_compressed(args.out / f"{initial_name}.npz", images=source)

    model.train()
    with (args.out / "losses.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(("step", "loss", "gradient_norm"))
        for step in range(1, args.steps + 1):
            index = torch.randint(len(images), (args.batch,), generator=rng).to(device)
            flip = (torch.rand(args.batch, generator=rng) < .5).to(device)[:, None, None, None]
            batch = images[index].float().div(127.5).sub(1)
            batch = torch.where(flip, batch.flip(-1), batch)
            optimiser.zero_grad(set_to_none=True)
            loss = edm_loss(model, batch, generator=rng)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            optimiser.step()
            with torch.no_grad():
                beta = .5 ** (args.batch / min(160., step * args.batch * .1))
                for name, value in params.items():
                    average[name].lerp_(value, 1 - beta)
            log.writerow((step, float(loss.detach()), float(norm)))
            if step % 20 == 0 or step == args.steps:
                file.flush()
                print(f"{args.arm} step {step}/{args.steps}, loss {loss.item():.4f}", flush=True)

    with torch.no_grad():
        for name, value in params.items():
            value.copy_(average[name])
    torch.save({name: value.cpu() for name, value in average.items()}, args.out / "ema-parameters.pt")
    portraits = draw(model, noise, args.solver_steps)
    np.savez_compressed(args.out / "portraits.npz", images=portraits)
    labelled_rows([(initial_label, source[:8]), (f"Anime {args.arm}", portraits[:8])], args.out / "comparison.png")


if __name__ == "__main__":
    main()
