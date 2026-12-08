"""Separate palette agreement, local contrast and visual preference in the style trial."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.portrait_review import blind_pairs


def describe(images):
    interior = images[:, 8:-8, 8:-8].astype(np.float32)  # omit the outer eight-pixel margin
    chroma = interior[..., [0, 2]] - interior[..., 1:2]
    pooled_chroma = chroma.reshape(-1, 6, 8, 6, 8, 2).mean((2, 4))
    luma = interior @ np.array([.299, .587, .114], dtype=np.float32)
    edges = np.concatenate([np.diff(luma, axis=axis).reshape(len(luma), -1) for axis in (1, 2)], axis=1)
    return pooled_chroma, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", type=Path, help="validation-portraits.npz from the style trial")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=359067)
    parser.add_argument("--contours", action="store_true", help="compare the two continuations in the contour trial")
    args = parser.parse_args()
    names = ("teacher", "parent", "control", "contours") if args.contours else ("teacher", "spatial", "conditioned", "shifted")
    with np.load(args.portraits, allow_pickle=False) as archive:
        groups = {name: archive[name] for name in names}
    target = groups["teacher"]
    if (target.ndim != 4 or len(target) < 24 or target.shape[1:] != (64, 64, 3)
            or any(images.shape != target.shape or images.dtype != np.uint8 for images in groups.values())):
        parser.error("supply at least 24 matched native RGB portraits per arm")

    reference_chroma, reference_edges = describe(target)
    strong = np.abs(reference_edges) >= 30
    tables = []
    for name, images in groups.items():
        chroma, edges = describe(images)
        measurements = {"group": name, "index": np.arange(len(target)),
                        "pooled_chroma_mae": np.abs(chroma - reference_chroma).mean((1, 2, 3)),
                        "signed_edge_mae": np.abs(edges - reference_edges).mean(1),
                        "edge_strength": np.abs(edges).mean(1)}
        if args.contours:
            aligned = (edges * np.sign(reference_edges) * strong).sum(1)
            measurements["aligned_strong_edges"] = np.divide(aligned, strong.sum(1), out=np.full(len(target), np.nan),
                                                              where=strong.any(1))
        tables.append(pd.DataFrame(measurements))
    records = pd.concat(tables, ignore_index=True)
    summary = records.drop(columns="index").groupby("group", sort=False, as_index=False).median()
    changes = []
    if args.contours:
        comparisons = (("Contour vs RGB control", "contours", "control"), ("RGB control vs initial", "control", "parent"))
    else:
        comparisons = (("Matched style vs spatial", "conditioned", "spatial"),
                       ("Rotated style vs matched style", "shifted", "conditioned"))
    for name, first, second in comparisons:
        difference = np.abs(groups[first].astype(np.float32) - groups[second]).mean((1, 2, 3))
        changes.append({"comparison": name, "paired_rgb_change_median": np.median(difference)})
    args.out.mkdir(parents=True, exist_ok=False)
    records.to_csv(args.out / "portrait-metrics.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(changes).to_csv(args.out / "paired-change.csv", index=False)
    _, alternative, control = comparisons[0]
    blind_pairs(groups[control][:24], groups[alternative][:24], np.random.default_rng(args.seed), args.out,
                alternative=alternative)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
