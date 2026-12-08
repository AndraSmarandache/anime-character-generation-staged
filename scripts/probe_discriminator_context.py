"""Score the same portrait twice with 31 real or 31 generated companions."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import torch

from src.stylegan import Discriminator, Generator, device_name, normal, uint8_images


@torch.inference_mode()
def measure(source_path, judge_paths, out):
    root = Path(__file__).resolve().parents[1]
    device = device_name()
    state = torch.load(source_path, map_location="cpu", weights_only=True)
    generator = Generator(resolution=64, kind=state["generator_kind"]).to(device).eval()
    if generator.geometry_encoder is not None:
        raise ValueError("Use an unconditional 64 px source for this comparison.")
    generator.load_state_dict(state["ema"])
    n = 512
    rng = np.random.default_rng(90123)
    validation = np.load(root / "data/prepared64/val.npy", mmap_mode="r")
    real = validation[rng.choice(len(validation), 2 * n, replace=False)]
    real = torch.from_numpy(real).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.)
    z = normal((2 * n, generator.latent), 90124, device)
    fake = torch.cat([generator(batch).cpu() for batch in z.split(32)])
    companions = [rng.choice(n, 31, replace=False) for _ in range(n)]
    tables = []
    for path in judge_paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        judge = Discriminator(resolution=64, fixed_spread=checkpoint.get("fixed_batch_spread")).eval()
        judge.load_state_dict(checkpoint["discriminator"])
        real_maps, fake_maps = [torch.cat([judge.features(b) for b in x.split(32)]) for x in (real, fake)]
        real_pool, fake_pool = real_maps[n:], fake_maps[n:]
        for anchor_name, anchors in (("real", real_maps[:n]), ("generated", fake_maps[:n])):
            scores = []
            for index, neighbours in enumerate(companions):
                anchor = anchors[index:index + 1]
                pair = [
                    judge.score_features(torch.cat((anchor, pool[neighbours])))[0].item()
                    for pool in (real_pool, fake_pool)
                ]
                scores.append(pair)
            scores = np.asarray(scores)
            tables.append(pd.DataFrame({
                "judge": path.stem, "anchor": anchor_name, "index": np.arange(n),
                "with_real": scores[:, 0], "with_generated": scores[:, 1],
                "changed_verdict": (scores[:, 0] > 0) != (scores[:, 1] > 0),
                "absolute_shift": np.abs(scores[:, 0] - scores[:, 1]),
            }))
    data = pd.concat(tables, ignore_index=True)
    out.mkdir(parents=True, exist_ok=False)
    data.to_csv(out / "scores.csv", index=False)
    summary = data.groupby(["judge", "anchor"], sort=False).agg(
        anchors=("index", "size"), changed_verdicts=("changed_verdict", "sum"),
        mean_absolute_shift=("absolute_shift", "mean"), max_absolute_shift=("absolute_shift", "max"),
    )
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())

    fig = Figure(figsize=(4.2 * len(judge_paths), 4.3), facecolor="white", layout="constrained")
    axes = fig.subplots(1, len(judge_paths), squeeze=False, sharex=True, sharey=True)[0]
    bounds = [data[["with_real", "with_generated"]].min().min() - .5,
              data[["with_real", "with_generated"]].max().max() + .5]
    for ax, (judge_name, group) in zip(axes, data.groupby("judge", sort=False)):
        for anchor_name, subset in group.groupby("anchor"):
            ax.scatter(subset.with_real, subset.with_generated, s=7, alpha=.35, label=anchor_name)
        ax.plot(bounds, bounds, color="0.55", lw=1, zorder=0)
        ax.axhline(0, color="0.55", lw=.7, ls=":")
        ax.axvline(0, color="0.55", lw=.7, ls=":")
        ax.set(xlim=bounds, ylim=bounds, xlabel="Score with real companions", title=judge_name, aspect="equal")
    axes[0].set_ylabel("Score with generated companions")
    axes[-1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Can the neighbours change a portrait’s verdict?", fontsize=14)
    fig.savefig(out / "context-scores.png", dpi=150)

    # show the largest shifts among changed and unchanged verdicts
    first = data[(data.judge == judge_paths[0].stem) & (data.anchor == "generated")]
    ordered = first.sort_values("absolute_shift", ascending=False)
    picks = pd.concat((ordered[ordered.changed_verdict].head(4), ordered[~ordered.changed_verdict].head(4)))
    if len(picks):
        fig = Figure(figsize=(1.9 * len(picks), 2.6), facecolor="white", layout="constrained")
        axes = fig.subplots(1, len(picks), squeeze=False)[0]
        portraits = uint8_images(fake[:n])
        for ax, row in zip(axes, picks.itertuples()):
            ax.imshow(portraits[row.index], interpolation="nearest")
            ax.set(xticks=[], yticks=[], title=f"Draw {row.index}",
                   xlabel=f"{row.with_real:+.2f}    {row.with_generated:+.2f}")
        fig.suptitle("One portrait, two scores\nReal companions first, generated companions second", fontsize=11)
        fig.savefig(out / "context-examples.png", dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("judges", nargs="+", type=Path)
    args = parser.parse_args()
    if len({path.stem for path in args.judges}) != len(args.judges):
        parser.error("Choose checkpoints with distinct names.")
    torch.set_num_threads(2)
    measure(args.source, args.judges, args.out)


if __name__ == "__main__":
    main()
