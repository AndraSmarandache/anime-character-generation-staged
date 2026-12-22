"""Draw reproducible 64 px portraits from a saved EMA diffusion checkpoint."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from anime_faces.visuals.grids import labelled_rows, to_uint8
from anime_faces.models.edm import sample
from anime_faces.inference.edm_checkpoints import ema_denoiser, replace_adapter_base
from anime_faces.inference.edm_guidance import flip_averaged_prediction, lowpass_residual_prediction, perturbed_attention_guide
from anime_faces.structure.balance import face_balance
from anime_faces.models.stylegan import device_name, landmark_heatmaps

from anime_faces.paths import ARTIFACT_ROOT


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--steps", type=int, default=18)
    guide_source = parser.add_mutually_exclusive_group()
    guide_source.add_argument("--guide", type=Path, help="earlier unconditional EMA for autoguidance")
    guide_source.add_argument("--perturb-attention", choices=("bottleneck", "decoder"), nargs="?", const="bottleneck",
                              help="use the same EMA with identity attention at the selected site")
    guide_source.add_argument("--smooth-attention", choices=("bottleneck", "decoder"),
                              help="use the same EMA with spatially smoothed queries at the selected site")
    guide_source.add_argument("--flip-average", action="store_true", help="average denoising predictions across horizontal flips")
    parser.add_argument("--query-blur", type=float, help="positive Gaussian width in tokens, or inf for spatial averaging")
    parser.add_argument("--guide-with-landmarks", action="store_true",
                        help="share the landmark adapter and cue with the earlier EMA")
    parser.add_argument("--guidance", type=float, default=1.)
    parser.add_argument("--guidance-rescale", type=float, default=0.,
                        help="blend toward the base prediction's standard deviation, from 0 to 1")
    parser.add_argument("--guidance-interval", type=float, nargs=2, default=(0., float("inf")),
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--churn", type=float, default=0., help="extra noise strength from EDM Algorithm 2")
    parser.add_argument("--churn-interval", type=float, nargs=2, default=(0., float("inf")),
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--churn-seed", type=int, default=0)
    parser.add_argument("--training-guides-seed", type=int, help="draw pose guides from the screened training split")
    parser.add_argument("--pose-prior", type=Path, help="draw fitted shapes in the same seeded pose groups")
    parser.add_argument("--adapter-base", type=Path, help="use the frozen adapter's projections on a later base EMA")
    parser.add_argument("--draws-per-guide", type=int, default=1)
    parser.add_argument("--landmark-min-sigma", type=float, default=0.,
                        help="remove the pose guide below this noise level")
    parser.add_argument("--landmark-strength", type=float, default=1.,
                        help="scale the adapter's projected features")
    parser.add_argument("--landmark-pool", type=int, choices=(2, 4, 8),
                        help="pool the landmark-induced RGB change by this factor before adding it")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if args.pose_prior is not None and args.training_guides_seed is None:
        parser.error("a pose prior needs --training-guides-seed to draw its pose groups")
    if args.landmark_pool is not None and args.training_guides_seed is None:
        parser.error("residual pooling requires a landmark guide")
    if args.count < 1 or args.steps < 2:
        parser.error("use a positive sample count and at least two Heun steps")
    attention_site = args.perturb_attention or args.smooth_attention
    query_blur = args.query_blur
    if args.smooth_attention and query_blur is None:
        query_blur = float("inf")
    if args.guidance != 1. and args.guide is None and not attention_site:
        parser.error("supply a guide for a guidance weight other than 1")
    if attention_site and (not np.isfinite(args.guidance) or args.guidance < 1. or args.training_guides_seed is not None):
        parser.error("attention guidance requires unconditional sampling and a finite weight of at least 1")
    if args.query_blur is not None and (not args.smooth_attention or not args.query_blur > 0):
        parser.error("query blur requires --smooth-attention and a positive width")
    if args.flip_average and args.training_guides_seed is not None:
        parser.error("flip averaging requires unconditional sampling")
    if not 0 <= args.guidance_interval[0] <= args.guidance_interval[1]:
        parser.error("supply ordered non-negative noise bounds")
    if (not 0 <= args.guidance_rescale <= 1
            or args.guidance_rescale and (args.guide is None or not np.isfinite(args.guidance)
                                         or args.guidance <= 1 or args.training_guides_seed is not None)):
        parser.error("rescaling requires a fraction from 0 to 1 and active unconditional autoguidance")
    if args.guide_with_landmarks and (args.guide is None or args.guidance == 1. or args.training_guides_seed is None
                                     or args.guidance_interval[0] < args.landmark_min_sigma):
        parser.error("shared landmarks require active autoguidance entirely within the pose guidance interval")
    if not 0 <= args.churn or not 0 <= args.churn_interval[0] <= args.churn_interval[1]:
        parser.error("supply non-negative churn and ordered non-negative churn bounds")
    if args.draws_per_guide < 1 or args.count % args.draws_per_guide:
        parser.error("count must be divisible by a positive number of draws per guide")
    if args.draws_per_guide != 1 and args.training_guides_seed is None:
        parser.error("repeated draws require training pose guides")
    if not 0 <= args.landmark_min_sigma or (args.landmark_min_sigma > 0 and args.training_guides_seed is None):
        parser.error("a non-negative landmark cutoff requires training pose guides when enabled")
    if (not np.isfinite(args.landmark_strength) or args.landmark_strength < 0
            or (args.landmark_strength != 1. and args.training_guides_seed is None)):
        parser.error("a finite non-negative landmark strength requires training pose guides when changed")
    torch.set_num_threads(4)
    device = device_name() if args.device == "auto" else args.device
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    channels = config.get("layout_channels", 0)
    adapter_weights = weights = state["ema"]
    checkpoint_step = state.get("step", state.get("parent_step"))
    if args.adapter_base is not None:
        if not config.get("multiscale_layout", False):
            parser.error("overriding the base requires a frozen multiscale landmark adapter")
        parent = torch.load(args.adapter_base, map_location="cpu", weights_only=False)
        weights = replace_adapter_base(adapter_weights, parent["ema"])
        checkpoint_step = parent["step"]
    model = ema_denoiser(config, weights, device)
    guide, guide_step = None, -1
    if args.guide:
        earlier = torch.load(args.guide, map_location="cpu", weights_only=False)
        guide_config = dict(earlier["config"], layout_channels=0, multiscale_layout=False)
        guide_weights = earlier["ema"]
        if args.guide_with_landmarks:
            guide_config.update(layout_channels=channels, multiscale_layout=config.get("multiscale_layout", False))
            guide_weights = replace_adapter_base(adapter_weights, guide_weights)
        guide = ema_denoiser(guide_config, guide_weights, device)
        guide_step = earlier["step"]
    if attention_site and args.guidance != 1.:
        guide = perturbed_attention_guide(model, attention_site, query_blur=query_blur)
        guide_step = checkpoint_step
    noise = torch.randn(args.count, 3, 64, 64, generator=torch.Generator().manual_seed(args.seed))
    churn_rng = torch.Generator().manual_seed(args.churn_seed)
    metadata = {}
    layouts = [None] * len(noise.split(16))
    if args.training_guides_seed is not None:
        from anime_faces.data.landmark_dataset import load

        if channels != 28:
            parser.error("training pose guides require a 28-channel landmark checkpoint")
        _, points, paths = load(ARTIFACT_ROOT, include_paths=True,
                                exclude_paths=config.get("excluded_paths", []))["train"]
        yaw, _, valid = face_balance(points)
        candidates = np.flatnonzero(valid.numpy())
        guide_count = len(noise) // args.draws_per_guide
        if len(candidates) < guide_count:
            parser.error("the screened training split has too few distinct pose guides")
        rng = np.random.default_rng(args.training_guides_seed)
        selected = rng.choice(candidates, guide_count, replace=False)
        guide_points, guide_paths = points[selected], paths[selected].astype(str)
        prior_metadata = {}
        if args.pose_prior is not None:
            from anime_faces.structure.landmark_prior import pose_groups, sample_pose_prior

            groups = pose_groups(yaw[selected].numpy())
            with np.load(args.pose_prior, allow_pickle=False) as prior:
                if not np.array_equal(prior["excluded_paths"], sorted(config.get("excluded_paths", []))):
                    parser.error("the pose prior and the adapter must use the same crop exclusions")
                guide_points = sample_pose_prior(prior, groups, rng, anchors=guide_points)
            guide_paths = np.array([f"prior:{i:04d}" for i in range(guide_count)])
            prior_metadata = {"guide_source": "pose-prior", "guide_pose_groups": np.repeat(groups, args.draws_per_guide)}
        guide_points = guide_points.repeat_interleave(args.draws_per_guide, dim=0)
        layouts = [landmark_heatmaps(coords.to(device), 64) for coords in guide_points.split(16)]
        metadata = {"training_guides_seed": args.training_guides_seed, "guide_points": guide_points.numpy(),
                    "guide_paths": np.repeat(guide_paths, args.draws_per_guide), "adapter_steps": state["steps"],
                    "adapter_origin_step": state["parent_step"],
                    "adapter_source_step": state.get("source_parent_step", -1),
                    "adapter_source_updates": state.get("source_steps", -1),
                    "landmark_min_sigma": args.landmark_min_sigma, "landmark_strength": args.landmark_strength,
                    "landmark_pool": args.landmark_pool or 1, **prior_metadata}
    args.out.mkdir(parents=True, exist_ok=False)
    drawn = []
    sampler_model = partial(flip_averaged_prediction, model) if args.flip_average else model
    for batch, layout in zip(noise.split(16), layouts, strict=True):
        conditioned = partial(model, layout=layout, layout_strength=args.landmark_strength) if layout is not None else None
        if args.landmark_pool is not None:
            conditioned = partial(lowpass_residual_prediction, model, conditioned, args.landmark_pool)
        sampling_guide = partial(guide, layout=layout, layout_strength=args.landmark_strength) if args.guide_with_landmarks else guide
        drawn.append(to_uint8(sample(sampler_model, batch.to(device), steps=args.steps, guide=sampling_guide,
                                    guidance=args.guidance, guidance_interval=args.guidance_interval,
                                    guidance_rescale=args.guidance_rescale,
                                    s_churn=args.churn, churn_interval=args.churn_interval,
                                    churn_generator=churn_rng, conditioned_model=conditioned,
                                    condition_min_sigma=args.landmark_min_sigma).cpu()))
        print(f"Sampled {sum(len(group) for group in drawn)}/{args.count} portraits", flush=True)
    images = np.concatenate(drawn)
    blend = {key: state[key] for key in ("blend_kind", "blend_steps", "blend_weights") if key in state}
    settings = ("batch", "base", "device", "dropout", "ema_halflife_kimg", "ema_rampup", "excluded_paths",
                "lr", "precision", "seed", "train_images", "warmup")
    training_setup = json.dumps({name: config.get(name) for name in settings}, sort_keys=True)
    np.savez_compressed(args.out / "portraits.npz", images=images, seed=args.seed,
                        checkpoint_step=checkpoint_step, heun_steps=args.steps, guide_step=guide_step,
                        guidance=args.guidance, guidance_interval=args.guidance_interval, guide_with_landmarks=args.guide_with_landmarks,
                        guidance_rescale=args.guidance_rescale,
                        training_parent_step=config.get("parent_step") or -1, contour_weight=config.get("contour_weight", 0.),
                        signed_edge_weight=config.get("signed_edge_weight", 0.),
                        structure_weight=config.get("structure_weight", 0.),
                        structure_standardized=config.get("structure_standardized", False),
                        p2_gamma=config.get("p2_gamma", 0.),
                        wavelet_weight=config.get("wavelet_weight", 0.),
                        geometry_weight=config.get("geometry_weight", 0.), perturbed_attention=bool(args.perturb_attention),
                        perceptual_weight=config.get("perceptual_weight", 0.),
                        adversarial_weight=config.get("adversarial_weight", 0.), face_weight=config.get("face_weight", 0.),
                        attention_site=attention_site or "", smoothed_attention=bool(args.smooth_attention),
                        query_blur=query_blur if query_blur is not None else 0.,
                        flip_average=args.flip_average,
                        attention32=config.get("attention32", False), bottleneck_blocks=config.get("bottleneck_blocks", 0),
                        churn=args.churn, churn_interval=args.churn_interval,
                        synthetic_per_batch=config.get("synthetic_per_batch", 0),
                        synthetic_high_noise=config.get("synthetic_high_noise", False),
                        synthetic_hash=config.get("synthetic_hash") or "", training_setup=training_setup,
                        churn_seed=args.churn_seed, **metadata, **blend)
    columns = min(8, len(images))
    rows = min(3, len(images) // columns)
    label = "Landmark adapter" if metadata else f"{checkpoint_step:,} updates"
    if args.perturb_attention and guide is not None:
        label = f"PAG {args.perturb_attention} s={args.guidance - 1:g}"
    if args.smooth_attention and guide is not None:
        label = f"SEG {args.smooth_attention} blur={query_blur:g}"
    if args.flip_average:
        label = "Flip-averaged EDM"
    if blend:
        label = "EMA plus live weights" if blend["blend_kind"] == "live" else "EMA snapshot blend"
    labelled_rows([(label, images[i:i + columns]) for i in range(0, rows * columns, columns)],
                  args.out / "preview.png")


if __name__ == "__main__":
    main()
