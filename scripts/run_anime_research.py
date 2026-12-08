"""Replay the 64 px control and compare matched regularisation arms."""
import argparse
import json
from math import isfinite
from pathlib import Path

from src.stylegan import device_name
from src.training import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--warmup", type=int, default=8000)
    parser.add_argument("--extension", type=int, default=6000)
    parser.add_argument(
        "--generator",
        choices=(
            "compact", "filtered-demod", "filtered-rgb-skip", "filtered-early-residual",
            "filtered-geometry", "filtered-spatial",
        ),
        default="compact",
    )
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--spread-weight", type=float, default=0.)
    parser.add_argument("--mix-probability", type=float, default=0.)
    parser.add_argument("--projected-weight", type=float, default=0.)
    parser.add_argument("--packed-weight", type=float, default=0.)
    parser.add_argument("--patch-weight", type=float, default=0.)
    parser.add_argument("--diversity-weight", type=float, default=0.)
    parser.add_argument("--reconstruction-weight", type=float, default=0.)
    parser.add_argument("--balanced-batches", action="store_true")
    parser.add_argument("--fixed-batch-spread", action="store_true")
    parser.add_argument("--adaptive-augmentation", action="store_true")
    parser.add_argument("--transport-weight", type=float, default=0.)
    parser.add_argument("--posterior-weight", type=float, default=0.)
    parser.add_argument("--legacy-augmentation-layout", action="store_true",
                        help="reproduce the original non-contiguous augmentation on the compact or adaptive arm")
    parser.add_argument("--layout-head", choices=("random", "pretrained"))
    parser.add_argument("--replay-from", nargs=2, type=Path, metavar=("FIRST", "SECOND"))
    parser.add_argument("--coarse-path-weight", type=float, default=0.)
    parser.add_argument("--edge-rank-weight", type=float, default=0.)
    parser.add_argument("--geometry-probe", type=Path)
    parser.add_argument("--geometry-weight", type=float, default=0.)
    args = parser.parse_args()
    projected_prefixes = (
        "projected-", "packed-", "patch-", "diversity-", "reconstruction-", "balanced-", "layout-", "replay-",
        "coarse-path-", "early-residual-", "edge-rank-", "geometry-", "spatial-geometry-", "fixed-spread-",
        "adaptive-augment-", "adaptive-contiguous-", "transport-", "posterior-",
    )
    early_residual = args.generator == "filtered-early-residual"
    ada_phase = "adaptive-augment" if args.legacy_augmentation_layout else "adaptive-contiguous"
    if args.legacy_augmentation_layout and not (
        args.adaptive_augmentation or (args.generator == "compact" and not args.resume_from)
    ):
        parser.error("The legacy view applies only to an augmentation experiment.")
    geometry = args.generator in ("filtered-geometry", "filtered-spatial")
    geometry_prefix = "spatial-geometry-" if args.generator == "filtered-spatial" else "geometry-"
    if args.warmup < 1 or args.extension < 1:
        parser.error("Both phases must contain at least one update.")
    if args.spread_weight < 0 or (args.spread_weight and not args.resume_from):
        parser.error("A positive spread weight requires a saved baseline snapshot.")
    if not 0 <= args.mix_probability <= 1 or (args.mix_probability and (
        not args.resume_from or args.spread_weight
        or (args.generator not in ("filtered-demod", "filtered-early-residual") and not geometry)
    )):
        parser.error("Style mixing requires a filtered-demod checkpoint and a probability in [0, 1].")
    if args.generator == "filtered-rgb-skip" and (not args.resume_from or args.spread_weight):
        parser.error("RGB skips require a filtered-demod baseline snapshot.")
    if early_residual and (
        not args.resume_from or args.layout_head != "pretrained"
        or not args.resume_from.stem.startswith(("layout-pretrained-", "early-residual-"))
    ):
        parser.error("Early refinements require a pretrained layout checkpoint.")
    if not isfinite(args.projected_weight) or args.projected_weight < 0 or (args.projected_weight and (
        not args.mix_probability or not args.resume_from.stem.startswith(("mix-", *projected_prefixes))
    )):
        parser.error("The projected discriminator requires a saved style-mixing snapshot.")
    if not isfinite(args.packed_weight) or args.packed_weight < 0 or (args.packed_weight and (
        not args.projected_weight or not args.resume_from.stem.startswith(("projected-", "packed-"))
    )):
        parser.error("The packed discriminator requires a saved projected checkpoint.")
    if not isfinite(args.patch_weight) or args.patch_weight < 0 or (args.patch_weight and (
        not args.projected_weight or args.packed_weight or not args.resume_from.stem.startswith(("projected-", "patch-"))
    )):
        parser.error("The local patch discriminator requires a saved projected checkpoint.")
    if not isfinite(args.diversity_weight) or args.diversity_weight < 0 or (args.diversity_weight and (
        not args.projected_weight or args.packed_weight or args.patch_weight
        or not args.resume_from.stem.startswith(("projected-", "diversity-"))
    )):
        parser.error("Close-pair regularization requires a single-image auxiliary checkpoint.")
    if not isfinite(args.reconstruction_weight) or args.reconstruction_weight < 0 or (args.reconstruction_weight and (
        not args.projected_weight or args.packed_weight or args.patch_weight or args.diversity_weight
        or not args.resume_from.stem.startswith(("projected-", "reconstruction-"))
    )):
        parser.error("Discriminator reconstruction requires a single-image auxiliary checkpoint.")
    if args.balanced_batches and (
        not args.projected_weight or args.packed_weight or args.patch_weight or args.diversity_weight
        or args.reconstruction_weight or not args.resume_from.stem.startswith(("projected-", "balanced-"))
    ):
        parser.error("Balanced batches require a single-image auxiliary checkpoint.")
    layout_sources = ("projected-", f"layout-{args.layout_head}-")
    if not isfinite(args.transport_weight) or args.transport_weight < 0 or (args.transport_weight and (
        not args.resume_from or args.layout_head != "pretrained" or args.generator != "filtered-demod"
        or args.adaptive_augmentation or args.fixed_batch_spread or args.edge_rank_weight
    )):
        parser.error("Transport requires an unaugmented pretrained layout continuation.")
    if args.transport_weight:
        layout_sources = ("layout-pretrained-", "transport-")
    if not isfinite(args.posterior_weight) or args.posterior_weight < 0 or (args.posterior_weight and (
        not args.resume_from or args.layout_head != "pretrained" or args.generator != "filtered-demod"
        or args.adaptive_augmentation or args.fixed_batch_spread or args.edge_rank_weight or args.transport_weight
    )):
        parser.error("Posterior reconstruction requires the ordinary pretrained layout continuation.")
    if args.posterior_weight:
        layout_sources = ("layout-pretrained-", "posterior-")
    if early_residual:
        layout_sources = ("layout-pretrained-", "early-residual-")
    if not isfinite(args.edge_rank_weight) or args.edge_rank_weight < 0 or (args.edge_rank_weight and (
        not args.resume_from or args.layout_head != "pretrained" or args.generator != "filtered-demod"
    )):
        parser.error("Edge ranking requires a pretrained layout continuation.")
    if args.edge_rank_weight:
        layout_sources = ("layout-pretrained-", "edge-rank-")
    if args.fixed_batch_spread:
        if (not args.resume_from or args.generator != "filtered-demod"
                or args.layout_head != "pretrained" or args.edge_rank_weight):
            parser.error("Fixed batch spread requires a pretrained layout continuation.")
        layout_sources = ("layout-pretrained-", "fixed-spread-")
    if args.adaptive_augmentation:
        if (not args.resume_from or args.generator != "filtered-demod" or args.layout_head != "pretrained"
                or args.fixed_batch_spread or args.edge_rank_weight):
            parser.error("Adaptive augmentation requires a pretrained layout continuation.")
        layout_sources = ("layout-pretrained-", f"{ada_phase}-")
    if geometry and (
        not args.resume_from or args.layout_head != "pretrained" or not args.geometry_probe
        or not args.geometry_probe.is_file() or not isfinite(args.geometry_weight) or args.geometry_weight <= 0
        or not args.resume_from.stem.startswith(("layout-pretrained-", geometry_prefix))
    ):
        parser.error("Geometry requires a saved probe, a positive weight and a pretrained layout checkpoint.")
    if not geometry and (args.geometry_probe or args.geometry_weight):
        parser.error("Geometry guidance is only available for the geometry generator.")
    if geometry:
        layout_sources = ("layout-pretrained-", geometry_prefix)
    if args.layout_head and (
        not args.projected_weight or args.packed_weight or args.patch_weight or args.diversity_weight
        or args.reconstruction_weight or args.balanced_batches
        or not args.resume_from.stem.startswith(layout_sources)
    ):
        parser.error("The layout head requires a single-image auxiliary checkpoint.")
    if args.replay_from and (
        not args.projected_weight or args.packed_weight or args.patch_weight or args.diversity_weight
        or args.reconstruction_weight or args.balanced_batches or args.layout_head
        or not args.resume_from.stem.startswith(("projected-", "replay-"))
        or not all(path.is_file() for path in args.replay_from)
    ):
        parser.error("Replay requires a single-image auxiliary checkpoint and two source checkpoints.")
    if not isfinite(args.coarse_path_weight) or args.coarse_path_weight < 0 or (args.coarse_path_weight and (
        not args.projected_weight or args.packed_weight or args.patch_weight or args.diversity_weight
        or args.reconstruction_weight or args.balanced_batches or args.layout_head or args.replay_from
        or not args.resume_from.stem.startswith(("projected-", "coarse-path-"))
    )):
        parser.error("Coarse path regularization requires a single-image auxiliary checkpoint.")

    root = Path(__file__).resolve().parents[1]
    prefix = "" if args.generator == "compact" else f"{args.generator}-"
    suffix = f"-from-{args.resume_from.stem}" if args.resume_from else ""
    if args.spread_weight:
        suffix = f"-spread-{args.spread_weight:g}{suffix}"
    if args.mix_probability:
        suffix = f"-mix-{args.mix_probability:g}{suffix}"
    if args.projected_weight:
        suffix = f"-projected-{args.projected_weight:g}{suffix}"
    if args.packed_weight:
        suffix = f"-packed-{args.packed_weight:g}{suffix}"
    if args.patch_weight:
        suffix = f"-patch-{args.patch_weight:g}{suffix}"
    if args.diversity_weight:
        suffix = f"-diversity-{args.diversity_weight:g}{suffix}"
    if args.reconstruction_weight:
        suffix = f"-reconstruction-{args.reconstruction_weight:g}{suffix}"
    if args.balanced_batches:
        suffix = f"-balanced{suffix}"
    if args.fixed_batch_spread:
        suffix = f"-fixed-spread{suffix}"
    if args.transport_weight:
        suffix = f"-transport-{args.transport_weight:g}{suffix}"
    if args.posterior_weight:
        suffix = f"-posterior-{args.posterior_weight:g}{suffix}"
    if args.adaptive_augmentation:
        suffix = f"-{ada_phase}{suffix}"
    elif args.legacy_augmentation_layout:
        suffix = f"-legacy-view{suffix}"
    if args.layout_head:
        suffix = f"-layout-{args.layout_head}{suffix}"
    if args.replay_from:
        suffix = f"-replay{suffix}"
    if args.coarse_path_weight:
        suffix = f"-coarse-path-{args.coarse_path_weight:g}{suffix}"
    if args.edge_rank_weight:
        suffix = f"-edge-rank-{args.edge_rank_weight:g}{suffix}"
    if geometry:
        suffix = f"-geometry-{args.geometry_weight:g}{suffix}"
    if args.resume_from:
        name = args.resume_from.stem
        checkpoint_prefixes = ["baseline-"]
        if args.mix_probability:
            checkpoint_prefixes.append("mix-")
        if args.projected_weight:
            checkpoint_prefixes.append("projected-")
        if args.packed_weight:
            checkpoint_prefixes.append("packed-")
        if args.patch_weight:
            checkpoint_prefixes.append("patch-")
        if args.diversity_weight:
            checkpoint_prefixes.append("diversity-")
        if args.reconstruction_weight:
            checkpoint_prefixes.append("reconstruction-")
        if args.balanced_batches:
            checkpoint_prefixes.append("balanced-")
        if args.fixed_batch_spread:
            checkpoint_prefixes.append("fixed-spread-")
        if args.transport_weight:
            checkpoint_prefixes.append("transport-")
        if args.posterior_weight:
            checkpoint_prefixes.append("posterior-")
        if args.adaptive_augmentation:
            checkpoint_prefixes.append(f"{ada_phase}-")
        if args.layout_head:
            checkpoint_prefixes.append(f"layout-{args.layout_head}-")
        if args.replay_from:
            checkpoint_prefixes.append("replay-")
        if args.coarse_path_weight:
            checkpoint_prefixes.append("coarse-path-")
        if early_residual:
            checkpoint_prefixes.append("early-residual-")
        if args.edge_rank_weight:
            checkpoint_prefixes.append("edge-rank-")
        if geometry:
            checkpoint_prefixes.append(geometry_prefix)
        if not name.startswith(tuple(checkpoint_prefixes)):
            parser.error("Resume from a saved checkpoint that matches the selected arm.")
        settings_path = args.resume_from.with_name("settings.json")
        if name.startswith(("mix-", *projected_prefixes)) and settings_path.is_file():
            previous = json.loads(settings_path.read_text())
            if previous["mix_probability"] != args.mix_probability:
                parser.error("Keep the same style-mixing probability when extending that arm.")
            if name.startswith(projected_prefixes) and previous["projected_weight"] != args.projected_weight:
                parser.error("Keep the same auxiliary loss weight when resuming the projected arm.")
            if name.startswith("packed-") and previous["packed_weight"] != args.packed_weight:
                parser.error("Keep the same packed loss weight when resuming the packed arm.")
            if name.startswith("patch-") and previous["patch_weight"] != args.patch_weight:
                parser.error("Keep the same local patch loss weight when resuming the patch arm.")
            if name.startswith("diversity-") and previous["diversity_weight"] != args.diversity_weight:
                parser.error("Keep the same close-pair loss weight when resuming the diversity arm.")
            if name.startswith("reconstruction-") and previous["reconstruction_weight"] != args.reconstruction_weight:
                parser.error("Keep the same reconstruction loss weight when resuming the reconstruction arm.")
    geometry_labels = None
    if geometry:
        from scripts.fit_anime_landmark_probe import load_aligned_splits
        data = root / "data"
        geometry_labels = load_aligned_splits(
            data / "raw/anime-faces-v1.zip", data / "prepared64/landmarks-source.npz",
            data / "prepared/manifest.csv",
        )["train"]
    out = root / "runs/style64-study" / f"{prefix}seed{args.seed}{suffix}"
    out.mkdir(parents=True, exist_ok=False)
    arms = {}
    if args.generator == "compact" and not args.resume_from:
        arms = {"r1": {"gamma": 1.}, "augment": {"augment": True}}
    settings = {
        "device": device_name(), "arms": arms, "batch": 32,
        "seed": args.seed, "warmup": args.warmup, "extension": args.extension, "generator": args.generator,
        "resume_from": str(args.resume_from) if args.resume_from else None,
        "spread_weight": args.spread_weight,
        "mix_probability": args.mix_probability,
        "projected_weight": args.projected_weight,
        "packed_weight": args.packed_weight,
        "patch_weight": args.patch_weight,
        "diversity_weight": args.diversity_weight,
        "reconstruction_weight": args.reconstruction_weight,
        "balanced_batches": args.balanced_batches,
        "fixed_batch_spread": args.fixed_batch_spread,
        "transport_weight": args.transport_weight,
        "posterior_weight": args.posterior_weight,
        "adaptive_augmentation": args.adaptive_augmentation,
        "legacy_augmentation_layout": args.legacy_augmentation_layout,
        "layout_head": args.layout_head,
        "replay_from": [str(path) for path in args.replay_from or ()],
        "coarse_path_weight": args.coarse_path_weight,
        "edge_rank_weight": args.edge_rank_weight,
        "geometry_probe": str(args.geometry_probe) if args.geometry_probe else None,
        "geometry_weight": args.geometry_weight,
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    run_experiment(
        root / "data/prepared64/train.npy", out, warmup=args.warmup,
        extension=args.extension, seed=args.seed, include_perceptual=False, research_arms=arms,
        generator_kind=args.generator, resume_from=args.resume_from,
        spread_weight=args.spread_weight, mix_probability=args.mix_probability,
        projected_weight=args.projected_weight, packed_weight=args.packed_weight, patch_weight=args.patch_weight,
        diversity_weight=args.diversity_weight, reconstruction_weight=args.reconstruction_weight,
        balanced_batches=args.balanced_batches, layout_head=args.layout_head,
        fixed_batch_spread=args.fixed_batch_spread,
        transport_weight=args.transport_weight, posterior_weight=args.posterior_weight,
        adaptive_augmentation=args.adaptive_augmentation,
        legacy_augmentation_layout=args.legacy_augmentation_layout,
        replay_from=args.replay_from or (),
        coarse_path_weight=args.coarse_path_weight, edge_rank_weight=args.edge_rank_weight,
        geometry_probe=args.geometry_probe, geometry_labels=geometry_labels, geometry_weight=args.geometry_weight,
    )


if __name__ == "__main__":
    main()
