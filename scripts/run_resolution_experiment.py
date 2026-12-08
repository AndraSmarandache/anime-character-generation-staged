"""Train and evaluate the native 64 px baseline against the saved 32 px baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.face_data import restore_native_splits
from src.stylegan import device_name
from src.training import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    archive = root / "data/raw/anime-faces-v1.zip"
    prepared = root / "data/prepared"
    native = root / "data/prepared64"
    run = root / "runs/style64"
    output = root / "outputs/resolution64"
    training = {"warmup": 8000, "extension": 2000, "batch": 32, "seed": 28}

    if args.stage in ("all", "train"):
        counts = restore_native_splits(archive, prepared, native)
        print(f"Verified matching split rows: {counts}", flush=True)
        run_experiment(native / "train.npy", run, **training, include_perceptual=False)
        with archive.open("rb") as handle:
            archive_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        metadata = {
            "resolution": 64,
            "split_sizes": counts,
            "manifest_sha256": hashlib.sha256((prepared / "manifest.csv").read_bytes()).hexdigest(),
            "archive_sha256": archive_hash,
            "torch": torch.__version__,
            "device": device_name(),
            **training,
        }
        (run / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if args.stage in ("all", "evaluate"):
        from src.evaluation import compare_resolutions

        checkpoints = {
            "32 px baseline": (32, root / "models/baseline.pt"),
            "32 px perceptual": (32, root / "models/perceptual.pt"),
            "64 px baseline": (64, run / "baseline.pt"),
        }
        metrics = compare_resolutions(native, checkpoints, output)
        print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
