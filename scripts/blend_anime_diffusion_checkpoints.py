"""Create a single denoiser by blending weights from one unconditional run."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch


def read_snapshot(path):
    with path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
        file.seek(0)
        return torch.load(file, map_location="cpu", weights_only=False), digest


def blend_weights(states, coefficients):
    reference = states[-1]
    if any(state.keys() != reference.keys() for state in states):
        raise ValueError("the snapshots must have the same weights and buffers")
    result = {}
    for name, value in reference.items():
        tensors = [state[name] for state in states]
        if any(other.shape != value.shape or other.dtype != value.dtype for other in tensors):
            raise ValueError(f"snapshot tensor mismatch: {name}")
        if all(torch.equal(other, value) for other in tensors):
            result[name] = value
            continue
        if not value.is_floating_point():
            raise ValueError(f"non-floating buffer differs across snapshots: {name}")
        combined = torch.zeros_like(value, dtype=torch.float64)
        for tensor, weight in zip(tensors, coefficients, strict=True):
            combined.add_(tensor.to(torch.float64), alpha=float(weight))
        result[name] = combined.to(value.dtype)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    mixing = parser.add_mutually_exclusive_group(required=True)
    mixing.add_argument("--weights", type=float, nargs="+", help="positive weights for increasing EMA snapshots")
    mixing.add_argument("--live-weight", type=float, help="fraction of the live weights from a full checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(3)
    snapshots, hashes = zip(*(read_snapshot(path) for path in args.checkpoints), strict=True)
    configs = [snapshot["config"] for snapshot in snapshots]
    steps = [snapshot["step"] for snapshot in snapshots]
    fields = ("out", "seed", "base", "dropout", "batch", "train_images", "excluded_paths",
              "ema_halflife_kimg", "ema_rampup", "attention32", "parent_step")
    if (any(config.get("layout_channels", 0) or config.get("parent_step") for config in configs)
            or any(config.get("bottleneck_blocks", 0) != configs[-1].get("bottleneck_blocks", 0) for config in configs)
            or any(config.get(field) != configs[-1].get(field) for config in configs for field in fields)):
        parser.error("use unconditional checkpoints from one training run")

    if args.live_weight is not None:
        if len(snapshots) != 1 or "model" not in snapshots[0] or not 0 < args.live_weight < 1:
            parser.error("use one full checkpoint and a live weight strictly between zero and one")
        states = [snapshots[0]["ema"], snapshots[0]["model"]]
        coefficients = [1 - args.live_weight, args.live_weight]
        steps *= 2
        sources = ["ema", "live"]
        kind = "live"
    else:
        coefficients = np.asarray(args.weights)
        total = sum(coefficients)
        if (len(coefficients) != len(steps) or len(steps) < 2 or steps != sorted(set(steps))
                or not np.isfinite(total) or not (coefficients > 0).all()):
            parser.error("provide a finite positive weight for each of two or more increasing checkpoints")
        coefficients = (coefficients / total).tolist()
        states = [snapshot["ema"] for snapshot in snapshots]
        sources = ["ema"] * len(states)
        kind = "snapshots"
    weights = blend_weights(states, coefficients)
    provenance = {"blend_kind": kind, "blend_steps": steps, "blend_sources": sources,
                  "blend_weights": coefficients, "source_sha256": list(hashes)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        torch.save({"ema": weights, "step": steps[-1], "config": configs[-1], **provenance}, file)
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
