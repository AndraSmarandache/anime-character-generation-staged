"""Continue a denoiser with an optional low-resolution generated layout."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.portrait_review import blind_pairs
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.portrait_grid import labelled_rows, to_uint8
from src.diffusion import Denoiser, edm_loss, sample
from src.diffusion_checkpoints import unconditional_options


def coarse_pixels(images, channels):
    if channels == 1:
        rgb = images.new_tensor((.299, .587, .114))[None, :, None, None]
        images = (images * rgb).sum(1, keepdim=True)
    return F.avg_pool2d(images, 4)


def coarse(images, rng=None, *, channels=3):
    pooled = coarse_pixels(images, channels)
    if rng is not None:
        strength = .20 * torch.rand(len(images), 1, 1, 1, generator=rng).to(images.device)
        noise = torch.randn(pooled.shape, generator=rng).to(images.device)
        present = (torch.rand(len(images), 1, 1, 1, generator=rng) >= .25).to(images.device)
        pooled = present * (pooled + strength * noise).clamp(-1, 1)
    return F.interpolate(pooled, size=(64, 64), mode="bilinear", align_corners=False)


def layout_error(result, guide):
    return (coarse_pixels(result, guide.shape[1]) - F.avg_pool2d(guide, 4)).abs().mean((1, 2, 3)) * 127.5


@torch.inference_mode()
def evaluate(model, parent, data, args, rng):
    model.eval()
    channels = model.net.layout.in_channels
    images = data["val"][0]
    rows = torch.randperm(len(images), generator=rng)[:128]
    checks = []
    for sigma in (.5, 1., 3.):
        for batch in pixels(images[rows], args.device).split(16):
            noise = torch.randn(batch.shape, generator=rng).to(args.device)
            layout = coarse(batch, channels=channels)
            level = torch.full((len(batch),), sigma, device=args.device)
            noisy = batch + sigma * noise
            for arm, condition in (("Withheld layout", None), ("Matching layout", layout),
                                   ("Swapped layout", layout.roll(1, dims=0))):
                output = model(noisy, level, layout=condition)
                checks.append({"sigma": sigma, "arm": arm,
                               "rgb_mae": float((output - batch).abs().mean() * 127.5),
                               "layout_mae": float(layout_error(output, layout).mean())})
    table = pd.DataFrame(checks).groupby(["sigma", "arm"], as_index=False).mean()
    table.to_csv(args.out / "validation.csv", index=False)
    print(table.round(3).to_string(index=False), flush=True)

    with np.load(args.scaffolds, allow_pickle=False) as archive:
        images = archive["images"]
    ids = torch.randperm(len(images), generator=rng)[:24].numpy()
    source = pixels(torch.from_numpy(images[ids]), args.device)
    layout = coarse(source, channels=channels)
    noise = torch.randn(source.shape, generator=rng).to(args.device)
    groups = {}
    variants = [("Withheld layout", model, None), ("Generated layout", model, layout)]
    if parent is not None:
        variants.append(("Unconditional parent", parent, None))
    else:
        variants.append(("Mirrored layout", model, layout.flip(-1)))
    for name, denoiser, guides in variants:
        drawn = []
        for i, batch in enumerate(noise.split(8)):
            condition = guides[i * 8:(i + 1) * 8] if guides is not None else None
            drawn.append(sample(partial(denoiser, layout=condition), batch, steps=18).cpu())
        groups[name] = torch.cat(drawn)
        print(f"Generated {len(groups[name])} portraits with {name.lower()}", flush=True)
    measurements = {}
    for name, _, condition in variants:
        reference = layout if condition is None else condition
        measurements[name] = layout_error(groups[name], reference.cpu()).numpy()
    pd.DataFrame({"source_index": ids, **measurements}).to_csv(args.out / "layout-mae.csv", index=False)
    control, guided = (to_uint8(groups[name]) for name in ("Withheld layout", "Generated layout"))
    guide = to_uint8(layout.cpu().expand(-1, 3, -1, -1))
    gallery = [("16 px generated layout", guide[:8]), ("Withheld layout", control[:8]), ("Generated layout", guided[:8])]
    blind_pairs(control, guided, np.random.default_rng(args.seed + 3), args.out, alternative="guided")
    original, alternate = control, {}
    if parent is not None:
        original = to_uint8(groups["Unconditional parent"])
        gallery.insert(1, ("Unconditional parent", original[:8]))
        parent_review = args.out / "parent"
        parent_review.mkdir()
        blind_pairs(original, guided, np.random.default_rng(args.seed + 55), parent_review, alternative="guided")
    else:
        alternate["mirrored"] = to_uint8(groups["Mirrored layout"])
        gallery.append(("Mirrored layout", alternate["mirrored"][:8]))
    labelled_rows(gallery, args.out / "comparison.png", label_width=330)
    np.savez_compressed(args.out / "portraits.npz", control=control, guided=guided, parent=original,
                        noise=noise.cpu().numpy(), guide=guide, source_index=ids, **alternate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scaffolds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=81031)
    parser.add_argument("--frozen-luma", action="store_true", help="fit multiscale grayscale guides with the denoiser frozen")
    parser.add_argument("--reviewed-exclusions", type=Path, help="CSV of reviewed non-face archive paths")
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1:
        parser.error("use a positive number of updates and a positive batch size")
    with np.load(args.scaffolds, allow_pickle=False) as archive:
        inputs = archive["images"]
        if inputs.ndim != 4 or inputs.shape[1:] != (64, 64, 3) or inputs.dtype != np.uint8 or len(inputs) < 24:
            parser.error("supply at least 24 generated 64 px RGB uint8 scaffolds")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = unconditional_options(state["config"])
    channels = 1 if args.frozen_luma else 3
    layout_options = {"layout_channels": channels, "multiscale_layout": args.frozen_luma}
    model = Denoiser(**cfg, **layout_options).to(args.device)
    missing, unexpected = model.load_state_dict(state["ema"], strict=False)
    layout_names = {name for name in model.state_dict() if name.startswith(("net.layout.", "net.layout_pyramid."))}
    if set(missing) != layout_names or unexpected:
        parser.error("start from an unconditional EMA checkpoint")
    excluded = reviewed_exclusions(args.reviewed_exclusions)
    data = load(Path(__file__).resolve().parents[1], exclude_paths=excluded)
    train = data["train"][0]
    if args.frozen_luma:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in layout_names)
        model.eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    noise_options = {"p_mean": .2, "p_std": .9} if args.frozen_luma else {}
    optimiser = torch.optim.AdamW(parameters, lr=3.e-4 if args.frozen_luma else 1.e-4)
    args.out.mkdir(parents=True, exist_ok=False)
    log = []
    for step in range(1, args.steps + 1):
        clean = pixels(train[torch.randint(len(train), (args.batch,), generator=rng)], args.device)
        condition = coarse(clean, rng, channels=channels)
        loss = edm_loss(partial(model, layout=condition), clean, generator=rng, **noise_options)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimiser.step()
        if step == 1 or step % 64 == 0 or step == args.steps:
            entry = {"step": step, "edm_loss": loss.item()}
            print(entry, flush=True)
            log.append(entry)
    pd.DataFrame(log).to_csv(args.out / "training.csv", index=False)
    config = cfg
    if args.frozen_luma:
        config = {**cfg, **layout_options, **noise_options, "excluded_paths": excluded, "seed": args.seed}
    torch.save({"model": model.state_dict(), "config": config, "parent_step": state["step"], "steps": args.steps},
               args.out / "layout-denoiser.pt")
    parent = None
    if not args.frozen_luma:
        parent = Denoiser(**cfg).to(args.device).eval()
        parent.load_state_dict(state["ema"])
    evaluate(model, parent, data, args, torch.Generator().manual_seed(args.seed + 1))


if __name__ == "__main__":
    main()
