"""Compare luminance detail for two native 64 px draws and held-out portraits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_anime_research import draw_spectra, power_fractions
from scripts.run_anime_unet_heatmaps import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="Candidate")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.label in ("Real validation", "Uniform EDM"):
        parser.error("use a label distinct from the reference and control groups")
    with np.load(args.control, allow_pickle=False) as a, np.load(args.candidate, allow_pickle=False) as b:
        control, candidate = a["images"], b["images"]
        if any(int(a[key]) != int(b[key]) for key in ("seed", "heun_steps")):
            parser.error("match starting noises and sampling steps across both arms")
    count = len(control)
    if count < 2 or any(images.shape != (count, 64, 64, 3) or images.dtype != np.uint8 for images in (control, candidate)):
        parser.error("provide two equal batches of native 64 px RGB portraits")

    validation, _, paths = load(Path(__file__).resolve().parents[1], include_paths=True)["val"]
    manifest = pd.read_csv(args.references)
    order = manifest["validation_index"].to_numpy()
    if (len(manifest) != count or not np.issubdtype(order.dtype, np.integer) or len(np.unique(order)) != count
            or np.any((order < 0) | (order >= len(paths)))
            or not np.array_equal(paths[order], manifest["archive_path"].to_numpy())):
        parser.error("the reference list must match the screened validation split and batch size")

    groups = {"Real validation": validation[order].numpy(), "Uniform EDM": control, args.label: candidate}
    # retain the radial bins centred on 0.25 through 0.50 cycles per pixel
    detail = {label: power_fractions(batch)[:, 15:].sum(1) * 100 for label, batch in groups.items()}
    table = pd.DataFrame(detail)
    table.index.name = "sample_index"
    delta = detail[args.label] - detail["Uniform EDM"]
    rng = np.random.default_rng(args.seed)
    low, high = np.quantile(rng.choice(delta, (10_000, count)).mean(axis=1), (.025, .975))
    paired = pd.DataFrame([{"n": count, "difference_pp": delta.mean(), "ci_low": low, "ci_high": high}])

    args.out.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.out / "detail-band.csv")
    table.agg(["mean", "median"]).T.rename_axis("group").to_csv(args.out / "detail-band-summary.csv")
    paired.to_csv(args.out / "paired-detail-difference.csv", index=False)
    draw_spectra(args.out, groups)
    print(table.agg(["mean", "median"]).T.round(3).to_string(), flush=True)
    print(paired.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
