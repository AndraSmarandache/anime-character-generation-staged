"""Record clean RGB estimates on one deterministic native anime EDM trajectory."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.face_balance import face_balance
from src.landmarks import LandmarkProbe
from src.portrait_grid import labelled_rows, to_uint8


def trace(model, latents, steps):
    frames = {}

    def denoise(x, sigma):
        estimate = model(x, sigma)
        frames[float(sigma[0])] = estimate.clamp(-1, 1)
        return estimate

    result = sample(denoise, latents, steps=steps)
    # the last estimate at each level uses the corrected state from the previous step
    return list(frames), torch.stack(list(frames.values())), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ordinary", type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with np.load(args.ordinary, allow_pickle=False) as archive:
        seed, steps, parent = (int(archive[key]) for key in ("seed", "heun_steps", "checkpoint_step"))
        reference = archive["images"]
        if (float(archive["guidance"]) != 1 or bool(archive.get("flip_average", False))
                or float(archive["churn"]) != 0 or "training_guides_seed" in archive):
            parser.error("use an ordinary deterministic draw without guidance")
    if len(reference) < 32:
        parser.error("supply at least 32 ordinary draws")
    model, step, _ = load_ema(args.checkpoint)
    if step != parent:
        parser.error("the checkpoint must match the ordinary draw")
    latents = torch.randn(len(reference), 3, 64, 64, generator=torch.Generator().manual_seed(seed))
    runs = [trace(model, batch, steps) for batch in latents[:32].split(16)]
    schedule, pictures = runs[0][0], torch.cat([run[1] for run in runs], dim=1)
    output = torch.cat([run[2] for run in runs])
    if not np.array_equal(to_uint8(output), reference[:32]):
        parser.error("replayed samples differ from the ordinary draw")

    args.out.mkdir(parents=True, exist_ok=False)
    probe = LandmarkProbe().eval()
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    rows = []
    with torch.inference_mode():
        target = probe(output)
        reference_valid = face_balance(target)[2]
        for sigma, images in zip(schedule, pictures, strict=True):
            predicted = probe(images)
            valid = face_balance(predicted)[2] & reference_valid
            delta = (predicted - target).norm(dim=-1) * 32
            diff = (images - output) * 127.5
            rows.append({"sigma": sigma, "n_valid_in_probe": int(valid.sum()),
                         "median_eye_landmark_delta_px": delta[valid, 11:23].mean(1).quantile(.5).item()
                         if valid.any() else np.nan,
                         "median_face_landmark_delta_px": delta[valid].mean(1).quantile(.5).item()
                         if valid.any() else np.nan,
                         "median_rgb_delta": diff.abs().mean((1, 2, 3)).quantile(.5).item(),
                         "median_pooled_rgb_delta": F.avg_pool2d(diff, 4).abs().mean((1, 2, 3)).quantile(.5).item()})
    pd.DataFrame(rows).to_csv(args.out / "trajectory.csv", index=False, float_format="%.7g")
    levels = np.geomspace(3, .05, 4)
    shown = np.abs(np.log(np.asarray(schedule)[:, None] / levels)).argmin(0)
    ids = [1, 3, 6, 14, 16, 18, 22, 23]
    labelled_rows([(f"Noise σ = {schedule[i]:.2f}", to_uint8(pictures[i, ids])) for i in shown]
                  + [("Final 64 px", reference[ids])], args.out / "trajectory.png")
    np.savez_compressed(args.out / "trajectory.npz", sigma=schedule,
                        images=np.stack([to_uint8(batch) for batch in pictures]), shown=shown, indices=ids)


if __name__ == "__main__":
    main()
