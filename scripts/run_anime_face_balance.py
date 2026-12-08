"""Run matched pilot continuations with and without a pose-aware geometry loss."""
import argparse
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.fit_anime_landmark_probe import load_aligned_splits
from src.face_balance import PoseBalanceLoss, face_balance, fit_balance
from src.landmarks import LandmarkProbe
from src.training import run_experiment

# confirmed crops without a usable face in the source previews or blinded checks
EXCLUDED = {"data/8216.png", "data/1496.png", "data/11955.png", "data/14256.png",
            "data/17256.png", "data/18861.png", "data/20546.png"}


def prepare(root, out):
    native = root / "data/prepared64"
    manifest_path = root / "data/prepared/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    aligned = load_aligned_splits(root / "data/raw/anime-faces-v1.zip", native / "landmarks-source.npz", manifest_path)
    prepared = out / "screened"
    prepared.mkdir(parents=True, exist_ok=True)
    metadata = []
    for split, (points, keep) in aligned.items():
        excluded = manifest.loc[manifest.split == split, "path"].isin(EXCLUDED).to_numpy()
        eligible = keep & ~excluded
        images = np.load(native / f"{split}.npy", mmap_mode="r")
        np.save(prepared / f"{split}.npy", images[eligible])
        tensor = torch.from_numpy(points[eligible])
        yaw, _, valid = face_balance(tensor)
        left, right = tensor[:, 11:17], tensor[:, 17:23]
        spans = torch.stack([eye.amax(1) - eye.amin(1) for eye in (left, right)], dim=1)
        open_proxy = (spans[:, :, 1] / spans[:, :, 0].clamp_min(.03)).min(1).values >= .22
        metadata.append((split, len(images), int((~keep).sum()), int(excluded.sum()), int(eligible.sum()),
                         int(valid.sum()), int((valid & open_proxy & (yaw.abs() <= .09)).sum())))
        if split == "train":
            calibration = fit_balance(tensor)
    columns = ["split", "original", "detector_unconfirmed", "known_nonface", "screened", "usable_geometry",
               "both_open_near_frontal_proxy"]
    pd.DataFrame(metadata, columns=columns).to_csv(out / "screening.csv", index=False)
    return calibration, prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--weight", type=float, default=4.)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=False)
    calibration, prepared = prepare(root, args.out)
    probe = LandmarkProbe()
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    model = PoseBalanceLoss(probe, calibration)
    torch.save(calibration, args.out / "calibration.pt")
    run = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fingerprints = []
    for path in (args.probe, prepared / "train.npy", args.out / "calibration.pt"):
        with path.open("rb") as stream:
            fingerprints.append(file_digest(stream, "sha256").hexdigest())
    key = sha256("".join(fingerprints).encode()).hexdigest()
    print((args.out / "screening.csv").read_text(), flush=True)
    print("Training pose cutoff", calibration["profile"].item(), "residual thresholds", calibration["tolerance"].tolist(), flush=True)
    for name in ("control", "guided"):
        options = {} if name == "control" else dict(face_balance_loss=model, face_balance_weight=args.weight,
                                                     face_balance_key=key)
        run_experiment(prepared / "train.npy", args.out / name, extension=args.steps, seed=run["seed"],
                       batch=run["batch"], generator_kind=run["generator_kind"], resume_from=args.checkpoint,
                       mix_probability=run["mix_probability"], projected_weight=run["projected_weight"],
                       layout_head="pretrained", include_perceptual=False, **options)


if __name__ == "__main__":
    main()
