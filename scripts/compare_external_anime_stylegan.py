"""Compare independent 64 px portraits from compact EDM and public anime GANs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.audit_anime_diffusion_eyes import measure
from scripts.compare_anime_diffusion_checkpoints import feature_review
from src.portrait_review import draw_blind_grid
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load
from src.portrait_grid import labelled_rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edm", type=Path)
    parser.add_argument("stylegan", type=Path)
    parser.add_argument("stylegan2", type=Path)
    parser.add_argument("--twdne3", type=Path, help="TWDNEv3 portraits resized from 512 px to 64 px")
    parser.add_argument("--twdne3-cropped", type=Path, help="the same TWDNEv3 draws with border crops before resizing")
    parser.add_argument("--twdne3-aligned", type=Path, help="the same draws framed using training landmark ranges")
    parser.add_argument("--reference-indices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=254032)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    draws = {"Compact EDM": args.edm, "External StyleGAN": args.stylegan, "External StyleGAN2": args.stylegan2}
    if args.twdne3 is not None:
        draws["TWDNEv3 resized"] = args.twdne3
    if args.twdne3_cropped is not None:
        draws["TWDNEv3 cropped"] = args.twdne3_cropped
    if args.twdne3_aligned is not None:
        draws["TWDNEv3 aligned"] = args.twdne3_aligned
    groups = {}
    for name, path in draws.items():
        with np.load(path, allow_pickle=False) as sample:
            groups[name] = sample["images"]
    if any(images.shape != (64, 64, 64, 3) or images.dtype != np.uint8 for images in groups.values()):
        parser.error("each batch must contain 64 RGB portraits at 64 px as uint8")

    torch.set_num_threads(3)
    data = load(Path(__file__).resolve().parents[1], include_paths=True)
    validation, _, paths = data["val"]
    ledger = pd.read_csv(args.reference_indices)
    order = ledger["validation_index"].to_numpy()
    if len(np.unique(order)) != 64 or len(order) != 64 or (order < 0).any() or (order >= len(paths)).any():
        parser.error("select 64 unique indices in the validation split")
    if not np.array_equal(paths[order], ledger["archive_path"].to_numpy()):
        parser.error("the reference paths differ from the available validation split")
    reference = validation[order].numpy()

    args.out.mkdir(parents=True, exist_ok=False)
    labelled_rows([(label, images[:8]) for label, images in groups.items()], args.out / "comparison.png", scale=2)
    draw_blind_grid(args.out, None, groups, count=min(16, 64 // len(groups)), seed=args.seed, distinct=True)
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    eyes = []
    for label, images in {"Real validation": reference, **groups}.items():
        report = measure(images, *estimate(images))
        eyes.append({"group": label, "eligible": int(report.eligible.sum()),
                     "iris_gap_over_20": int((report.eligible & (report.chroma_gap > 20)).sum())})
    pd.DataFrame(eyes).to_csv(args.out / "eye-summary.csv", index=False)
    feature_review(args.out, reference, data["train"][0].numpy(), groups)


if __name__ == "__main__":
    main()
