"""Compare the two matched pose-balance pilot checkpoints on held-out inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_anime_research import draw_grids, manifold_metrics, review_repetition
from src.portrait_review import draw_blind_grid
from src.evaluation import embed, inception_encoder, score_embeddings
from src.face_balance import PoseBalanceLoss
from src.landmarks import LandmarkProbe
from src.stylegan import Generator, device_name, normal, uint8_images


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--step", type=int, default=37000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = device_name()
    probe = LandmarkProbe()
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    measure = PoseBalanceLoss(probe, torch.load(args.run / "calibration.pt", weights_only=True)).to(device)
    val = np.load(args.run / "screened" / "val.npy", mmap_mode="r")
    ref = val[np.random.default_rng(88482).choice(len(val), 512, replace=False)]
    latent = normal((512, 64), 88481, device)
    models = {"Control": args.run / "control" / f"layout-pretrained-{args.step:05d}.pt",
              "Pose-guided": args.run / "guided" / f"face-balance-{args.step:05d}.pt"}
    images = {}
    state = {}
    for label, path in models.items():
        state[label] = torch.load(path, map_location="cpu", weights_only=True)
        generator = Generator(resolution=64, kind=state[label]["generator_kind"]).to(device).eval()
        generator.load_state_dict(state[label]["ema"])
        images[label] = np.concatenate([uint8_images(generator(z)) for z in latent.split(32)])
    for key in ("sample_rng", "augment_rng"):
        if not torch.equal(state["Control"][key], state["Pose-guided"][key]):
            raise RuntimeError(f"The two arms ended with different {key} states.")
    args.out.mkdir(parents=True, exist_ok=False)
    draws = {"Real screened validation": ref, **images}
    rows = []
    for name, examples in draws.items():
        values = torch.from_numpy(examples).to(device).permute(0, 3, 1, 2).float().div(127.5).sub(1.)
        fields = zip(*(measure.measure(batch) for batch in values.split(32)))
        error, threshold, weight, yaw, valid = [torch.cat(parts).cpu() for parts in fields]
        rows.append((name, len(error), int(valid.sum()), int((weight > 0).sum()),
                     error[valid].median().item(), (error[valid] - threshold[valid]).clamp_min(0).mean().item(),
                     (weight * (error - threshold).clamp_min(0)).mean().item(), yaw.abs().median().item()))
    shape = pd.DataFrame(rows, columns=["group", "samples", "valid_shape", "receives_weight", "median_shape_residual",
                                          "mean_excess_valid", "weighted_penalty", "median_absolute_pose_proxy"])
    shape.to_csv(args.out / "shape.csv", index=False)
    network = inception_encoder(device)
    representations = {name: embed(network, group, device) for name, group in draws.items()}
    real = representations["Real screened validation"]
    scores, _ = score_embeddings({"test": real, **{k: representations[k] for k in images}})
    scores[["precision", "recall", "density", "coverage"]] = [
        manifold_metrics(real, representations[name]) for name in scores.setting
    ]
    scores.to_csv(args.out / "feature-metrics.csv", index=False)
    review_repetition(args.out, ref, images, {"Real validation": real, **{k: representations[k] for k in images}})
    draw_grids(args.out / "pilot.png", images, {}, title="Face balance at the same random inputs",
               detail="First eight latents · both arms trained on the same screened data")
    draw_blind_grid(args.out, ref, images, count=24, seed=88483, distinct=True)
    print(shape.round(4).to_string(index=False))
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
