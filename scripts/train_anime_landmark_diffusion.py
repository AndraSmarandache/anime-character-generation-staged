"""Continue an EDM checkpoint with 28 facial landmark heatmaps as a spatial guide."""
import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.portrait_grid import labelled_rows, to_uint8
from src.diffusion import Denoiser, edm_loss, sample
from src.diffusion_checkpoints import replace_adapter_base, unconditional_options
from src.face_balance import face_balance
from src.stylegan import landmark_heatmaps


# The anime-face-detector dataset's left-to-right point correspondence.
MIRROR = (4, 3, 2, 1, 0, 10, 9, 8, 7, 6, 5, 19, 18, 17, 22, 21, 20,
          13, 12, 11, 16, 15, 14, 23, 26, 25, 24, 27)


def mirror_points(points):
    return points[..., MIRROR, :] * points.new_tensor((-1., 1.))


def guide_rows(points, rng, allowed=None):
    yaw, _, valid = face_balance(points)
    groups = (yaw <= -.2, yaw.abs() <= .065, yaw >= .2)
    chosen = []
    for mask in groups:
        ids = (valid & mask).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=rng)]
        if allowed is not None:
            ids = ids[allowed[ids]]
        if len(ids) < 8:
            raise ValueError("the validation split needs at least eight guides per pose group")
        chosen.append(ids[:8])
    return torch.cat(chosen)


@torch.inference_mode()
def denoising_review(parent, model, images, points, allowed, *, seed, device):
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(images), generator=rng)
    order = order[allowed[order]][:96]
    rows = []
    for sigma in (.5, 1., 3.):
        for ids in order.split(8):
            clean = pixels(images[ids], device)
            noise = torch.randn(clean.shape, generator=rng).to(device)
            levels = torch.full((len(clean),), sigma, device=device)
            layout = landmark_heatmaps(points[ids].to(device), 64)
            noisy = clean + sigma * noise
            for name, net, condition in (("Original EMA", parent, None), ("Withheld", model, None),
                                         ("Matching", model, layout), ("Swapped", model, layout.roll(1, dims=0))):
                error = (net(noisy, levels, layout=condition) - clean).abs().mean((1, 2, 3)) * 127.5
                rows.extend({"sigma": sigma, "group": name, "rgb_mae": value} for value in error.tolist())
    return pd.DataFrame(rows).groupby(["sigma", "group"], as_index=False).mean()


@torch.inference_mode()
def evaluate(parent, model, validation, args):
    images, points, paths = validation
    allowed = torch.from_numpy(~np.isin(paths, args.exclude_reference))
    errors = denoising_review(parent, model, images, points, allowed, seed=args.seed + 1, device=args.device)
    errors.to_csv(args.out / "denoising.csv", index=False)
    print(errors.round(3).to_string(index=False), flush=True)

    sample_rng = torch.Generator().manual_seed(args.seed + 2)
    ids = guide_rows(points, sample_rng, allowed)
    original = points[ids]
    mirrored = mirror_points(original)
    guides = landmark_heatmaps(original.to(args.device), 64)
    reverse = landmark_heatmaps(mirrored.to(args.device), 64)
    noises = torch.randn(len(ids), 3, 64, 64, generator=sample_rng).to(args.device)
    pictures = {}
    samples = [("Original EMA", parent, None, 1.), ("Withheld", model, None, 1.),
               ("Landmark guide", model, guides, 1.), ("Mirrored guide", model, reverse, 1.)]
    if args.amplify_guides:
        samples.extend((("Landmark guide, w=4", model, guides, 4.),
                        ("Mirrored guide, w=4", model, reverse, 4.)))
    for label, net, condition, weight in samples:
        drawn = []
        for start in range(0, len(noises), 8):
            batch = noises[start:start + 8]
            cue = condition[start:start + 8] if condition is not None else None
            drawn.append(sample(partial(net, layout=cue), batch, steps=18, guide=net if weight > 1 else None,
                                guidance=weight, guidance_interval=args.guidance_interval).cpu())
        pictures[label] = to_uint8(torch.cat(drawn))
        print(f"Sampled {label}", flush=True)
    np.savez_compressed(args.out / "portraits.npz", **pictures, validation_index=ids.numpy(),
                        guide=original.numpy(), mirrored_guide=mirrored.numpy())
    blind_pairs(pictures["Original EMA"], pictures["Landmark guide"], np.random.default_rng(args.seed + 3),
                args.out, alternative="landmarks")
    chosen = np.array([0, 1, 2, 8, 9, 16, 17, 18])
    maps = torch.stack((guides[:, 0:11].amax(1), guides[:, 11:23].amax(1), guides[:, 23:].amax(1)), dim=-1)
    coloured = (maps[chosen].cpu().numpy() * 255).round().astype(np.uint8)
    labelled_rows([("Landmark heatmaps", coloured)] + [(label, group[chosen]) for label, group in pictures.items()],
                  args.out / "comparison.png", label_width=280)

    detector = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    rows = []
    for name, group in pictures.items():
        predicted, confidence = detector(group)
        target = mirrored if name.startswith("Mirrored guide") else original
        target_yaw, _, _ = face_balance(target)
        yaw, _, valid = face_balance(predicted)
        visible = valid & (confidence.mean(1) >= .5)
        point_error = (predicted - target).norm(dim=-1).mean(1) * 32
        rows.extend({"group": name, "sample": i + 1, "fit_confident": bool(visible[i]),
                     "target_yaw": float(target_yaw[i]), "measured_yaw": float(yaw[i]),
                     "point_error_px": float(point_error[i])} for i in range(len(group)))
    landmarks = pd.DataFrame(rows)
    landmarks.to_csv(args.out / "landmarks.csv", index=False)
    print(landmarks[landmarks.fit_confident].groupby("group")["point_error_px"].agg(["count", "median"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    parser.add_argument("--exclude-reference", action="append", default=[], metavar="ARCHIVE_PATH")
    parser.add_argument("--reviewed-exclusions", type=Path, help="CSV of reviewed non-face archive paths to exclude")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=46231)
    parser.add_argument("--multiscale-adapter", action="store_true",
                        help="freeze the unconditional denoiser and train landmark projections at four scales")
    parser.add_argument("--amplify-guides", action="store_true",
                        help="also sample both guides with classifier-free guidance")
    parser.add_argument("--guidance-interval", type=float, nargs=2, default=(.5, 4.), metavar=("LOW", "HIGH"))
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--replay-conditional", type=Path,
                         help="evaluate an existing conditional EMA without fitting new weights")
    initial.add_argument("--from-adapter", type=Path,
                         help="fit an existing multiscale adapter on the new frozen base")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("use a positive update count and batch size")
    if not 0 <= args.guidance_interval[0] <= args.guidance_interval[1]:
        parser.error("use ordered non-negative guidance bounds")
    if args.from_adapter and not args.multiscale_adapter:
        parser.error("--from-adapter requires --multiscale-adapter")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = unconditional_options(state["config"])
    parent = Denoiser(**cfg).to(args.device).eval()
    parent.load_state_dict(state["ema"])
    excluded_paths = reviewed_exclusions(args.reviewed_exclusions)
    data = load(Path(__file__).resolve().parents[1], include_paths=True, exclude_paths=excluded_paths)
    if set(args.exclude_reference) - set(data["val"][2]):
        parser.error("each excluded path must identify an image in the screened validation split")
    if args.replay_conditional is not None:
        continuation = torch.load(args.replay_conditional, map_location="cpu", weights_only=False)
        config = continuation["config"]
        if continuation["parent_step"] != state["step"] or unconditional_options(config) != cfg:
            parser.error("use the original unconditional parent of the continuation")
        if continuation["seed"] != args.seed:
            parser.error("use the continuation's original random seed when replaying")
        model = Denoiser(**cfg, layout_channels=config["layout_channels"],
                         multiscale_layout=config.get("multiscale_layout", False)).to(args.device).eval()
        model.load_state_dict(continuation["ema"])
        args.out.mkdir(parents=True, exist_ok=False)
        evaluate(parent, model, data["val"], args)
        return
    layout_cfg = {"layout_channels": 28, "multiscale_layout": args.multiscale_adapter}
    model = Denoiser(**cfg, **layout_cfg).to(args.device)
    missing, extra = model.load_state_dict(state["ema"], strict=False)
    adaptation = {name for name, _ in model.named_parameters()
                  if name.startswith(("net.layout.", "net.layout_pyramid."))}
    if set(missing) != adaptation or extra:
        parser.error("start from an unconditional EMA checkpoint")
    source = {}
    if args.from_adapter:
        previous = torch.load(args.from_adapter, map_location="cpu", weights_only=False)
        previous_config = previous["config"]
        if (any(previous_config.get(key) != value for key, value in layout_cfg.items())
                or previous_config.get("excluded_paths", []) != excluded_paths):
            parser.error("the source adapter must share the layout and screened crops")
        model.load_state_dict(replace_adapter_base(previous["ema"], state["ema"]))
        source = {"source_parent_step": previous["parent_step"], "source_steps": previous["steps"]}
    ema = deepcopy(model).eval().requires_grad_(False)
    images, points, _ = data["train"]
    noise_cfg = {}
    if args.multiscale_adapter:
        model.eval().requires_grad_(False)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in adaptation)
        noise_cfg = {"p_mean": .2, "p_std": .9}
    trained = [(average, parameter) for average, parameter in zip(ema.parameters(), model.parameters())
               if parameter.requires_grad]
    parameters = [parameter for _, parameter in trained]
    optimiser = torch.optim.AdamW(parameters, lr=2.e-4 if args.multiscale_adapter else 1.e-4)
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Training {sum(p.numel() for p in parameters):,} parameters", flush=True)
    log = []
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(images), (args.batch,), generator=rng)
        clean = pixels(images[ids], args.device)
        coords = points[ids].to(args.device)
        flip = (torch.rand(args.batch, generator=rng) < .5).to(args.device)
        clean = torch.where(flip[:, None, None, None], clean.flip(-1), clean)
        coords = torch.where(flip[:, None, None], mirror_points(coords), coords)
        jitter = .02 * torch.randn(coords.shape, generator=rng).to(args.device)
        present = (torch.rand(args.batch, generator=rng) >= .25).to(args.device)
        layout = landmark_heatmaps(coords + jitter, 64) * present[:, None, None, None]
        loss = edm_loss(partial(model, layout=layout), clean, generator=rng, **noise_cfg)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimiser.step()
        with torch.no_grad():
            for average, parameter in trained:
                average.lerp_(parameter, .015)
        if step == 1 or step % 80 == 0 or step == args.steps:
            row = {"step": step, "edm_loss": loss.item()}
            log.append(row)
            print(row, flush=True)
    pd.DataFrame(log).to_csv(args.out / "training.csv", index=False)
    torch.save({"ema": ema.state_dict(), "config": {**cfg, **layout_cfg, **noise_cfg,
                                                   "excluded_paths": excluded_paths},
                "parent_step": state["step"],
                "steps": args.steps, "seed": args.seed, **source}, args.out / "landmark-denoiser.pt")
    evaluate(parent, ema, data["val"], args)


if __name__ == "__main__":
    main()
