"""Compare two ways to redraw an eye strip with the same frozen anime denoiser."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.portrait_grid import labelled_rows, to_uint8
from src.diffusion_checkpoints import load_ema
from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.diffusion import Denoiser, masked_context, sample
from src.unet_heatmaps import REGIONS, box_mask


def redraw(model, source, mask, noise, strength, *, project, discard=False, steps=18, resample_steps=(),
           resample_generator=None):
    """Keep the original RGB values outside the editable mask."""
    def with_context(x, sigma):
        known = source + sigma[:, None, None, None] * noise
        predicted = model(torch.where(mask, x, known), sigma)
        return torch.where(mask, predicted, source)

    scaffold = source.masked_fill(mask, 0) if discard else source
    start = scaffold / strength + noise
    restored = sample(with_context if project else model, start, steps=steps, sigma_max=strength,
                      resample_steps=resample_steps, resample_generator=resample_generator)
    return torch.where(mask, restored, source)


def paired_edits(model, source, mask, seed, strength, adapter=None, *, discard=False):
    noise = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed))
    batches = list(zip(source.split(8), mask.split(8), noise.split(8), strict=True))
    result = {
        name: torch.cat([redraw(model, image, support, eps, strength, project=project, discard=discard)
                         for image, support, eps in batches])
        for name, project in (("Final composite", False), ("Context at each step", True))
    }
    if adapter is not None:
        result["Learned context"] = torch.cat([
            redraw(partial(adapter, layout=masked_context(image, support)), image, support, eps, strength,
                   project=True, discard=discard)
            for image, support, eps in batches])
    return result


def region_mae(result, reference, mask):
    error = (result - reference).abs().mean(1, keepdim=True) * 127.5
    return (error * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--strength", type=float, default=.9)
    parser.add_argument("--discard-editable", action="store_true", help="start the editable pixels from noise alone")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--masked-adapter", type=Path, help="compare a trained visible-context adapter as a third redraw arm")
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    upper = 8. if args.discard_editable else 2.
    if args.count < 8 or args.count % 4 or not .002 < args.strength <= upper:
        parser.error(f"use at least eight portraits divisible by four and a strength in (0.002, {upper:g}]")
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    model, step, _ = load_ema(args.checkpoint)
    adapter = None
    adapter_step = 0
    if args.masked_adapter:
        state = torch.load(args.masked_adapter, map_location="cpu", weights_only=False)
        if (state["parent_step"] != step
                or any(not torch.equal(value, state["model"][name]) for name, value in model.state_dict().items())):
            parser.error("the context adapter must start from the selected EMA")
        adapter = Denoiser(**state["config"], layout_channels=4, multiscale_layout=True).eval()
        adapter.load_state_dict(state["model"])
        adapter_step = state["steps"]
    with np.load(args.portraits, allow_pickle=False) as archive:
        generated = archive["images"]
        if (generated.ndim != 4 or generated.shape[1:] != (64, 64, 3) or generated.dtype != np.uint8
                or int(archive["checkpoint_step"]) != step or "training_guides_seed" in archive):
            parser.error("use native 64 px unconditional samples from this checkpoint")
        proposal_seed = int(archive["seed"])
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    points, scores = estimate(generated)
    masks = box_mask(points[:, REGIONS["both_eyes"]], 5).bool()
    area = masks.float().mean((1, 2, 3))
    eligible = torch.isfinite(points).all((1, 2)) & (area >= .06) & (area <= .35)
    pool = eligible.nonzero().flatten().numpy()
    if len(pool) < args.count:
        parser.error(f"only {len(pool)} generated portraits have a usable eye strip")
    selected = rng.choice(pool, args.count, replace=False)
    source = pixels(torch.from_numpy(generated[selected]), "cpu")
    mask = masks[selected]
    args.out.mkdir(parents=True, exist_ok=False)

    variants = paired_edits(model, source, mask, args.seed + 1, args.strength, adapter, discard=args.discard_editable)
    before = generated[selected]
    images = {name: to_uint8(result) for name, result in variants.items()}
    for result in images.values():
        known = ~mask[:, 0].numpy()
        if not np.array_equal(result[known], before[known]):
            raise RuntimeError("the redraw changed pixels outside the editable strip")
    for name, left in (("original", before), ("final-composite", images["Final composite"])):
        folder = args.out / name
        folder.mkdir()
        blind_pairs(left, images["Context at each step"], rng, folder, alternative="projected")
    if adapter is not None:
        for name, left in (("learned-versus-original", before), ("learned-versus-projected", images["Context at each step"])):
            folder = args.out / name
            folder.mkdir()
            blind_pairs(left, images["Learned context"], np.random.default_rng(args.seed + 3), folder, alternative="learned")
    shaded = to_uint8(torch.where(mask, torch.zeros_like(source), source))
    labelled_rows([("Original", before[:8]), ("Editable strip", shaded[:8]),
                   *((name, result[:8]) for name, result in images.items())], args.out / "comparison.png", scale=2)
    measurements = {name: region_mae(result, source, mask).numpy() for name, result in variants.items()}
    pd.DataFrame({"pair": np.arange(1, args.count + 1), "source_index": selected,
                  "editable_fraction": area[selected].numpy(),
                  "eye_confidence": scores[selected][:, REGIONS["both_eyes"]].mean(1).numpy(),
                  **measurements}).to_csv(args.out / "generated-measurements.csv", index=False)
    learned = {"learned_context": images["Learned context"], "adapter_step": adapter_step} if adapter is not None else {}
    np.savez_compressed(args.out / "portraits.npz", original=before, final_composite=images["Final composite"],
                        projected=images["Context at each step"], editable=mask[:, 0].numpy(),
                        checkpoint_step=step, source_seed=proposal_seed, seed=args.seed, sigma=args.strength,
                        discard_editable=args.discard_editable, **learned)
    print(f"Redrew the eye strip on {args.count} of {len(pool)} eligible generated portraits", flush=True)

    exclusions = reviewed_exclusions(args.reviewed_exclusions)
    validation, landmarks, paths = load(Path(__file__).resolve().parents[1], include_paths=True,
                                       exclude_paths=exclusions)["val"]
    ids = rng.choice(len(validation), args.count, replace=False)
    reference = pixels(validation[ids], "cpu")
    points = landmarks[ids]
    region = box_mask(points[:, REGIONS["both_eyes"]], 5).bool()
    left = box_mask(points[:, REGIONS["left_eye"]], 2).bool()
    right = box_mask(points[:, REGIONS["right_eye"]], 2).bool()
    damage = torch.where(torch.from_numpy(rng.random(len(ids)) < .5)[:, None, None, None], left, right) & region
    smear = F.avg_pool2d(reference, 7, stride=1, padding=3, count_include_pad=False).roll(4, dims=-1)
    corrupt = torch.where(damage, smear, reference)
    reconstructions = {"Damaged input": corrupt, **paired_edits(model, corrupt, region, args.seed + 2, args.strength,
                                                               adapter, discard=args.discard_editable)}
    table = pd.concat([pd.DataFrame({"group": name, "archive_path": paths[ids],
                                    "damaged_eye_mae": region_mae(image, reference, damage).numpy(),
                                    "remaining_strip_mae": region_mae(image, reference, region & ~damage).numpy()})
                       for name, image in reconstructions.items()], ignore_index=True)
    table.to_csv(args.out / "validation-errors.csv", index=False)
    summary = table.groupby("group", as_index=False)[["damaged_eye_mae", "remaining_strip_mae"]].mean()
    summary.to_csv(args.out / "validation-summary.csv", index=False)
    print(summary.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
