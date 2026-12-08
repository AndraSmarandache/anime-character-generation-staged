"""Check whether a reflected grayscale guide changes the generated head turn."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.compare_anime_diffusion_checkpoints import guide_accuracy
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import pixels
from src.face_balance import face_balance
from src.landmarks import LandmarkProbe


def pose_readings(images, estimate):
    points, confidence = estimate(images)
    yaw, _, valid = face_balance(points)
    return points, yaw, valid & (confidence.mean(1) >= .5)


def compare(images, estimate, reader):
    seen = {name: pose_readings(values, estimate) for name, values in images.items()}
    common = torch.stack([row[2] for row in seen.values()]).all(0)
    control, matched, reflected = (seen[name] for name in ("Withheld", "Matching", "Reflected"))
    tables = []
    for label, target, guided in (("Original guide", seen["Source"], matched),
                                  ("Reflected guide", seen["Reflected source"], reflected)):
        estimates = {name: (points, yaw, common) for name, (points, yaw, _) in
                     (("Withheld", control), ("Guided", guided))}
        tables.append(guide_accuracy(target[0], estimates).assign(target=label, reader=reader))

    original_turn, reflected_turn = (seen[name][1] for name in ("Source", "Reflected source"))
    expected = reflected_turn - original_turn
    observed = reflected[1] - matched[1]
    turned = common & (original_turn.abs() >= .2) & (reflected_turn.abs() >= .2) & (original_turn * reflected_turn < 0)
    detail = pd.DataFrame({"input_index": np.arange(len(common)), "usable": common.numpy(),
                           "clear_source_turn": turned.numpy(), "requested_shift": expected.numpy(),
                           "observed_shift": observed.numpy(), "reader": reader})
    return pd.concat(tables, ignore_index=True), detail


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("scaffolds", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    parser.add_argument("--probe", type=Path, help="independently fitted 28-point landmark probe")
    args = parser.parse_args()
    torch.set_num_threads(3)
    with np.load(args.portraits, allow_pickle=False) as samples, np.load(args.scaffolds, allow_pickle=False) as guides:
        indices = samples["source_index"]
        source_images = guides["images"]
        if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
                or indices.min() < 0 or indices.max() >= len(source_images)):
            parser.error("the source indices must refer to images in the original scaffold archive")
        source = source_images[indices]
        images = {"Source": source, "Reflected source": source[:, :, ::-1].copy(),
                  "Withheld": samples["control"], "Matching": samples["guided"], "Reflected": samples["mirrored"]}
    if any(batch.shape != (len(indices), 64, 64, 3) or batch.dtype != np.uint8 for batch in images.values()):
        parser.error("each group must contain corresponding 64 px RGB uint8 portraits")

    readers = {"Anime face detector": detector_with_scores(args.detector/"deps", args.detector/"model.safetensors")}
    if args.probe is not None:
        probe = LandmarkProbe().eval()
        probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))

        def estimate(images):
            points = probe(pixels(torch.from_numpy(images), "cpu"))
            return points, torch.ones_like(points[:, :, 0])

        readers["Independent probe"] = estimate
    args.out.mkdir(parents=True, exist_ok=False)
    tables, readings = zip(*(compare(images, reader, name) for name, reader in readers.items()), strict=True)
    pd.concat(tables).to_csv(args.out/"guide-accuracy.csv", index=False)
    detail = pd.concat(readings)
    detail["source_index"] = indices[detail.input_index]
    detail.to_csv(args.out/"paired-turns.csv", index=False)
    cases = detail.loc[detail.clear_source_turn].assign(correct=lambda d: d.requested_shift * d.observed_shift > 0)
    summary = cases.groupby("reader").agg(n=("correct", "size"), correct_directions=("correct", "sum"),
                                         median_observed_shift=("observed_shift", lambda x: x.abs().median()))
    summary.to_csv(args.out/"turn-summary.csv")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
