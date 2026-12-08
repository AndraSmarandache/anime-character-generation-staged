"""Train multiscale visible-pixel projections on a frozen anime denoiser."""
import argparse
from functools import partial
from pathlib import Path

import torch

from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.diffusion import Denoiser, edm_loss, masked_context
from src.diffusion_checkpoints import unconditional_options
from src.unet_heatmaps import REGIONS, box_mask


def training_mask(points, generator):
    region = torch.randint(3, (len(points),), generator=generator).to(points.device)
    padding = torch.randint(2, 6, (len(points), 1), generator=generator).to(points.device)
    masks = torch.stack([box_mask(points[:, REGIONS[name]], padding).bool()
                         for name in ("left_eye", "right_eye", "both_eyes")], dim=1)
    return masks[torch.arange(len(points), device=points.device), region]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--interval", type=int, default=400)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.batch) < 1:
        parser.error("steps, interval and batch must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    generator = torch.Generator().manual_seed(args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = unconditional_options(state["config"])
    model = Denoiser(**config, layout_channels=4, multiscale_layout=True).to(args.device).eval()
    missing, unexpected = model.load_state_dict(state["ema"], strict=False)
    if not missing or unexpected or any(not name.startswith(("net.layout.", "net.layout_pyramid.")) for name in missing):
        parser.error("start from a matching unconditional EMA")
    parameters = []
    for name, value in model.named_parameters():
        value.requires_grad_(name in missing)
        if value.requires_grad:
            parameters.append(value)
    print(f"Training {sum(p.numel() for p in parameters):,} projection parameters", flush=True)
    data, landmarks = load(Path(__file__).resolve().parents[1],
                           exclude_paths=reviewed_exclusions(args.reviewed_exclusions))["train"]
    optimiser = torch.optim.AdamW(parameters, lr=3.e-4)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "training.csv").open("w") as log:
        log.write("step,edm_loss\n")
        for step in range(1, args.steps + 1):
            ids = torch.randint(len(data), (args.batch,), generator=generator)
            clean = pixels(data[ids], args.device)
            support = training_mask(landmarks[ids].to(args.device), generator)
            flip = (torch.rand(len(ids), generator=generator) < .5).to(args.device)[:, None, None, None]
            clean = torch.where(flip, clean.flip(-1), clean)
            support = torch.where(flip, support.flip(-1), support)
            area = support.float().mean((1, 2, 3), keepdim=True)
            weight = support / area.clamp_min(1 / (64 * 64))
            conditioned = partial(model, layout=masked_context(clean, support))
            loss = edm_loss(conditioned, clean, generator=generator, spatial_weight=weight)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimiser.step()
            if step == 1 or step % 50 == 0 or step == args.steps:
                log.write(f"{step},{loss.item():.6f}\n")
                log.flush()
                print(f"step {step} masked loss {loss.item():.4f}", flush=True)
            if step % args.interval == 0 or step == args.steps:
                path = args.out / f"adapter-{step:06d}.pt"
                temporary = path.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "config": config, "parent_step": state["step"],
                            "steps": step, "seed": args.seed}, temporary)
                temporary.replace(path)


if __name__ == "__main__":
    main()
