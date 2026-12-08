"""Make secondary blind panels with the eye centres at the same scale."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.repair_anime_eyes import detector_with_scores
from src.face_balance import eye_aligned, face_balance
from src.portrait_review import blind_pairs


TARGET_EYE_DISTANCE = 24


def aligned_views(images, points):
    """Render equal-sized crops and return their original pixel support."""
    _, (centre, distance, direction, vertical) = eye_aligned(points)
    yy, xx = torch.meshgrid(torch.arange(64) - 23, torch.arange(64) - 32, indexing="ij")
    offset = xx[None, :, :, None] * direction[:, None, None] + yy[None, :, :, None] * vertical[:, None, None]
    grid = centre[:, None, None] + offset * (distance / TARGET_EYE_DISTANCE)[:, None, None, None]
    # detector coordinates locate pixel indices, while grid_sample uses pixel centres
    grid += 1 / 64
    source = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    values = F.grid_sample(source, grid, align_corners=False).round().byte().permute(0, 2, 3, 1).numpy()
    support = (grid.abs() <= 63 / 64 + 1e-6).all(dim=-1).numpy()
    return values, support


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+", help="control archive followed by one or more matching draws")
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if len(args.archives) < 2:
        parser.error("supply at least two matched draws")
    torch.set_num_threads(3)
    images, seeds = [], []
    for path in args.archives:
        with np.load(path, allow_pickle=False) as data:
            images.append(data["images"])
            seeds.append(int(data["seed"]))
    if len(set(seeds)) != 1 or any(batch.dtype != np.uint8 or batch.shape != images[0].shape
                                  or batch.shape[1:] != (64, 64, 3) or not len(batch) for batch in images):
        parser.error("use matched 64 px uint8 RGB batches with one common sample seed")

    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    points, distances, valid = [], [], []
    for batch in images:
        shape, confidence = estimate(batch)
        yaw, _, layout = face_balance(shape)
        _, (_, distance, _, _) = eye_aligned(shape)
        visible = confidence[:, 11:23].reshape(-1, 2, 6).mean(2).amin(1) >= .5
        points.append(shape)
        distances.append(distance * 32)
        valid.append(layout & visible & (yaw.abs() <= .2))

    scale = torch.stack(distances)
    consistent_scale = scale.max(0).values <= 1.2 * scale.min(0).values
    common = torch.stack(valid).all(0) & consistent_scale
    eligible = np.flatnonzero(common.numpy())
    if not len(eligible):
        parser.error("the matched draw contains no jointly eligible eye pairs")
    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(eligible)[:24]
    args.out.mkdir(parents=True, exist_ok=False)
    table = {"index": np.arange(len(common)), "jointly_eligible": common.numpy(), "in_panel": np.isin(np.arange(len(common)), indices)}
    for k in range(len(images)):
        table[f"draw_{k}_eye_distance_px"] = scale[k].numpy()
        table[f"draw_{k}_frontal_eyes"] = valid[k].numpy()
    pd.DataFrame(table).to_csv(args.out / "eligibility.csv", index=False)

    views = [aligned_views(pixels[indices], shape[indices]) for pixels, shape in zip(images, points, strict=True)]
    shared_support = np.logical_and.reduce([support for _, support in views])[..., None]
    normalized = [np.where(shared_support, crop, np.uint8(220)) for crop, _ in views]
    for k, other in enumerate(normalized[1:], 1):
        folder = args.out / f"control-vs-{k}"
        folder.mkdir()
        blind_pairs(normalized[0], other, rng, folder, alternative="comparison")
        key = pd.read_csv(folder / "blind-key.csv")
        key["sample_index"] = indices
        key.to_csv(folder / "blind-key.csv", index=False)
    print(f"{len(eligible)} of {len(common)} matched indices were eligible. The panel uses {len(indices)}.")


if __name__ == "__main__":
    main()
