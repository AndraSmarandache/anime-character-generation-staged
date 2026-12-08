"""Compare native 64 px GAN outputs on matched latents and validation crops."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.audit_anime_diffusion_eyes import measure
from scripts.compare_anime_diffusion_checkpoints import feature_review, layout_error, pose_summary
from src.portrait_review import blind_pairs, draw_blind_grid
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load
from src.face_balance import fit_balance
from src.portrait_grid import labelled_rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline-run", type=Path, help="compare the final EMAs of the matched initialization trial")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=359044)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    config = json.loads((args.run / "config.json").read_text())
    with np.load(args.run / "portraits.npz", allow_pickle=False) as archive:
        original, adapted = archive["original"], archive["adapted"]
        order, reference_paths = archive["validation_index"], archive["validation_path"]
        if args.baseline_run:
            keys = ("seed", "noise_seed", "validation_index", "validation_path")
            sampling_plan = {key: archive[key] for key in keys}
    labels = ("Published StyleGAN2", "Adapted StyleGAN2")
    if args.baseline_run:
        baseline = json.loads((args.baseline_run / "config.json").read_text())
        starting_modes = (baseline.pop("initialization", None), config.pop("initialization", None))
        if starting_modes != ("random", "published-generator") or baseline != config:
            parser.error("supply the random and published-generator arms with identical settings")
        with np.load(args.baseline_run / "portraits.npz", allow_pickle=False) as archive:
            if any(not np.array_equal(archive[key], value) for key, value in sampling_plan.items()):
                parser.error("the runs must use identical latents, internal noise and validation IDs")
            original = archive["adapted"]
        steps = [pd.read_csv(run / "training.csv").step.iloc[-1] for run in (args.baseline_run, args.run)]
        if steps[0] != steps[1]:
            parser.error("the paired runs must take the same number of updates")
        labels = ("Random initialisation", "Published initialisation")
    if any(batch.shape != (64, 64, 64, 3) or batch.dtype != np.uint8 for batch in (original, adapted)):
        parser.error("supply a transfer run with 64 matched RGB uint8 draws")
    data = load(Path(__file__).resolve().parents[1], include_paths=True, exclude_paths=config["excluded_paths"])
    validation, _, paths = data["val"]
    if (order.shape != (64,) or len(np.unique(order)) != 64 or (order < 0).any() or (order >= len(paths)).any()
            or not np.array_equal(paths[order], reference_paths)):
        parser.error("the reference ledger does not match the screened validation split")
    reference = validation[order].numpy()
    groups = dict(zip(labels, (original, adapted), strict=True))
    args.out.mkdir(parents=True, exist_ok=False)
    labelled_rows([(name, images[:8]) for name, images in {"Real validation": reference, **groups}.items()],
                  args.out / "comparison.png", label_width=280)
    blind_pairs(original[:24], adapted[:24], np.random.default_rng(args.seed), args.out, alternative="adapted")
    source = args.out / "source"
    source.mkdir()
    source_labels = ("random-start", "published-start") if args.baseline_run else ("published", "adapted")
    draw_blind_grid(source, reference[:20], dict(zip(source_labels, (original[24:44], adapted[44:64]), strict=True)),
                    count=20, seed=args.seed + 1)
    pd.DataFrame({"validation_index": order[:20], f"{source_labels[0]}_index": range(24, 44),
                  f"{source_labels[1]}_index": range(44, 64)}).to_csv(source / "indices.csv", index=False)
    difference = (original.astype(np.float32) - adapted).reshape(64, 32, 2, 32, 2, 3)
    full_error = np.abs(difference).mean((1, 2, 3, 4, 5))
    pooled_error = np.abs(difference.mean((2, 4))).mean((1, 2, 3))
    pd.DataFrame({"index": np.arange(64), "rgb_mae": full_error, "pooled_32px_rgb_mae": pooled_error}).to_csv(
        args.out / "paired-rgb.csv", index=False)

    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    calibration = fit_balance(data["train"][1])
    table = []
    for name, images in {"Real validation": reference, **groups}.items():
        points, confidence = estimate(images)
        eyes = measure(images, points, confidence)
        table.append({"group": name, "n": len(images), "open_near_frontal_eyes": int(eyes.eligible.sum()),
                      "iris_gap_over_20": int((eyes.eligible & (eyes.chroma_gap > 20)).sum()),
                      **pose_summary(*layout_error(points, confidence, calibration))})
    pd.DataFrame(table).to_csv(args.out / "anatomy.csv", index=False)
    feature_review(args.out, reference, data["train"][0].numpy(), groups)


if __name__ == "__main__":
    main()
