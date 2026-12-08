"""Count landmark-based pose and eye-opening groups in the screened anime split."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
import pandas as pd

from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.face_balance import face_balance
from src.unet_heatmaps import REGIONS, eye_aperture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    exclusions = {name for path in args.reviewed_exclusions for name in reviewed_exclusions(path)}
    groups = load(root, exclude_paths=exclusions)
    manifest = pd.read_csv(root / "data/prepared/manifest.csv")
    left, right = REGIONS["left_eye"], REGIONS["right_eye"]
    labels = ("Frontal, both open", "Frontal, lower aperture", "Turned, both open",
              "Turned, lower aperture", "Unreliable geometry")
    rows = []
    for split, (_, points) in groups.items():
        yaw, _, valid = face_balance(points)
        frontal = yaw.abs() <= .2
        both_open = (eye_aperture(points, left) >= .15) & (eye_aperture(points, right) >= .15)
        masks = (valid & frontal & both_open, valid & frontal & ~both_open,
                 valid & ~frontal & both_open, valid & ~frontal & ~both_open, ~valid)
        rows.extend({"split": split, "group": label, "images": int(mask.sum()),
                     "screened": len(points), "manifest": int(manifest.split.eq(split).sum())}
                    for label, mask in zip(labels, masks))
    table = pd.DataFrame(rows)
    table["percent_screened"] = table.images / table.screened * 100
    args.out.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.out / "split-summary.csv", index=False)
    print(table.round(2).to_string(index=False), flush=True)

    values = table.pivot(index="split", columns="group", values="percent_screened")[list(labels)]
    values = values.rename(index={"train": "Training", "val": "Validation"})
    figure, axis = plt.subplots(figsize=(9.8, 3.1), layout="constrained", facecolor="white")
    values.plot.barh(stacked=True, ax=axis, width=.45,
                     color=("#276681", "#72aec3", "#a76730", "#dcae6e", "#9ca1a5"), legend=False)
    axis.set(xlabel="Percent of screened crops", ylabel="", xlim=(0, 100),
             title="Face pose and eye opening in the screened splits")
    axis.invert_yaxis()
    for group in axis.containers:
        axis.bar_label(group, labels=[f"{v:.1f}%" if v >= 10 else "" for v in group.datavalues],
                       label_type="center", color="white", fontsize=9)
    figure.legend(ncols=3, loc="outside lower center", frameon=False, fontsize=8)
    figure.savefig(args.out / "pose-coverage.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
