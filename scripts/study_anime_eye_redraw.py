"""Compare equal-compute eye redraws with and without forward noise jumps."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.evaluate_anime_masked_edm import redraw, region_mae
from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.diffusion_checkpoints import load_ema
from src.eye_pair_judge import EYE_REGIONS, open_frontal
from src.portrait_grid import labelled_rows, to_uint8
from src.unet_heatmaps import box_mask


SMOOTH = "24-step redraw"
JUMPS = "Redraw with jumps"
JUMP_STEPS = tuple(range(1, 7))


def eye_boxes(points, sides, padding):
    """Place boxes on the requested eye in image-left or image-right coordinates."""
    eyes = torch.stack([points[:, indices] for indices in EYE_REGIONS], dim=1)
    order = eyes[..., 0].mean(-1).argsort(dim=1)
    selection = eyes[torch.arange(len(points)), order[torch.arange(len(points)), sides]]
    return box_mask(selection, padding).bool()


def compare(model, source, mask, strength, seed, device):
    noise = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed))
    jump_rng = torch.Generator().manual_seed(seed + 1)
    results = {SMOOTH: [], JUMPS: []}
    for image, support, eps in zip(source.split(8), mask.split(8), noise.split(8), strict=True):
        image, support, eps = (value.to(device) for value in (image, support, eps))
        results[SMOOTH].append(redraw(model, image, support, eps, strength, project=True, steps=24).cpu())
        results[JUMPS].append(redraw(model, image, support, eps, strength, project=True, steps=18,
                                      resample_steps=JUMP_STEPS, resample_generator=jump_rng).cpu())
    known = (~mask[:, 0]).numpy()
    ordinary = to_uint8(source)
    results = {name: torch.cat(parts) for name, parts in results.items()}
    for result in results.values():
        if not np.array_equal(to_uint8(result)[known], ordinary[known]):
            raise RuntimeError("a redraw changed a pixel outside the eye mask")
    return results


def validation_review(model, args, rng):
    root = Path(__file__).resolve().parents[1]
    images, points, paths = load(root, include_paths=True,
                                 exclude_paths=reviewed_exclusions(args.reviewed_exclusions))["val"]
    candidates = np.flatnonzero(open_frontal(points).numpy())
    if len(candidates) < args.count:
        raise ValueError("the validation split has too few eligible portraits")
    selected = rng.choice(candidates, args.count, replace=False)
    reference, coords = pixels(images[selected], "cpu"), points[selected]
    sides = torch.from_numpy(rng.integers(0, 2, len(selected)))
    damage = eye_boxes(coords, sides, 2)
    editable = eye_boxes(coords, sides, 4)
    blurred = F.avg_pool2d(reference, 7, stride=1, padding=3, count_include_pad=False)
    smear = F.pad(blurred, (4, 0, 0, 0), mode="replicate")[..., :reference.shape[-1]]
    source = torch.where(damage, smear, reference)
    variants = {"Damaged input": source, **compare(model, source, editable, args.strength, args.seed + 1, args.device)}
    table = pd.concat([
        pd.DataFrame({"group": name, "archive_path": paths[selected], "damage_mae": region_mae(value, reference, damage),
                      "border_mae": region_mae(value, reference, editable & ~damage)})
        for name, value in variants.items()
    ], ignore_index=True)
    table.to_csv(args.out / "validation-errors.csv", index=False)
    summary = table.groupby("group", sort=False)[["damage_mae", "border_mae"]].agg(["mean", "median"])
    summary.columns = ["_".join(name) for name in summary.columns]
    summary.to_csv(args.out / "validation-summary.csv")
    delta = region_mae(variants[JUMPS], reference, damage).numpy() - region_mae(variants[SMOOTH], reference, damage).numpy()
    low, high = np.quantile(rng.choice(delta, (10_000, len(delta))).mean(1), (.025, .975))
    pd.DataFrame([{"n": len(delta), "jump_minus_24_step": delta.mean(), "ci_low": low, "ci_high": high,
                   "improved_portraits": int((delta < 0).sum())}]).to_csv(args.out / "validation-paired.csv", index=False)
    labelled_rows([("Clean reference", to_uint8(reference[:8])),
                   *((name, to_uint8(value[:8])) for name, value in variants.items())], args.out / "validation.png")
    print(summary.round(2).to_string(), flush=True)


def generated_review(model, step, args, rng):
    marks = pd.read_csv(args.marks)
    with np.load(args.portraits, allow_pickle=False) as archive:
        images = archive["images"]
        if int(archive["checkpoint_step"]) != step or images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8:
            raise ValueError("supply native RGB portraits drawn from this checkpoint")
    ids = marks["source_index"].to_numpy()
    if (not len(ids) or not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids)
            or np.any((ids < 0) | (ids >= len(images))) or not marks["eye"].isin(("left", "right")).all()):
        raise ValueError("mark one image-left or image-right eye per unique source index")
    before = images[ids]
    detector = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    coordinates, _ = detector(before)
    mask = eye_boxes(coordinates, torch.from_numpy(marks["eye"].eq("right").to_numpy(dtype=np.int64)), 4)
    if not mask.flatten(1).any(1).all():
        raise ValueError("the detector produced an empty eye box for a marked portrait")
    source = pixels(torch.from_numpy(before), "cpu")
    variants = compare(model, source, mask, args.strength, args.seed + 3, args.device)
    ordinary, jumped = (to_uint8(variants[name]) for name in (SMOOTH, JUMPS))
    shaded = to_uint8(source.masked_fill(mask, 0))
    shown = min(len(ids), 8)
    labelled_rows([(name, value[:shown]) for name, value in (
        ("Original", before), ("Editable eye", shaded), (SMOOTH, ordinary), (JUMPS, jumped)
    )], args.out / "generated.png")
    for name, comparator in (("equal-compute", ordinary), ("original", before)):
        folder = args.out / name
        folder.mkdir()
        blind_pairs(comparator, jumped, rng, folder, alternative="jump")
    marks.assign(editable_pixels=mask.sum((1, 2, 3)).numpy(),
                 baseline_edit_mae=region_mae(variants[SMOOTH], source, mask).numpy(),
                 jump_edit_mae=region_mae(variants[JUMPS], source, mask).numpy()).to_csv(
                     args.out / "generated-measurements.csv", index=False)
    print(f"Completed {len(ids)} marked generated portraits with exact surrounding pixels", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--marks", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--strength", type=float, default=1.6)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    if args.count < 8 or not .002 < args.strength <= 8.:
        parser.error("use at least eight validation portraits and strength in (0.002, 8]")
    torch.set_num_threads(3)
    model, step, _ = load_ema(args.checkpoint, args.device)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    generated_review(model, step, args, rng)
    validation_review(model, args, np.random.default_rng(args.seed + 10))


if __name__ == "__main__":
    main()
