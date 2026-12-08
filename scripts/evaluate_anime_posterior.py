"""Compare held-out conditional reconstructions with ordinary unconditional samples."""
import argparse
from math import log, pi
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.evaluate_anime_research import draw_grids
from src.stylegan import Generator, normal, uint8_images
from src.gan_features import PortraitPosterior, feature_net, features, layout_projection, transport_features


def posterior_information(mean, logv):
    """Integrate the empirical Gaussian mixture with one draw per portrait and replication."""
    rows = []
    for seed in range(83335, 83343):
        noise = normal(mean.shape, seed, "cpu")
        sample = mean + (.5 * logv).exp() * noise
        log_conditional = -.5 * (noise.square() + logv + log(2 * pi)).sum(1)
        log_prior = -.5 * (sample.square() + log(2 * pi)).sum(1)
        log_mixture = []
        for batch in sample.split(32):
            difference = batch[:, None, :] - mean
            density = -.5 * (difference.square() * (-logv).exp() + logv + log(2 * pi)).sum(2)
            log_mixture.append(torch.logsumexp(density, dim=1) - log(len(mean)))
        mix = torch.cat(log_mixture)
        rows.append((seed, (log_conditional - mix).mean().item(), (mix - log_prior).mean().item(),
                     (log_conditional - log_prior).mean().item()))
    return pd.DataFrame(rows, columns=["noise_seed", "index_information_nats", "aggregate_kl_nats", "conditional_kl_nats"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("phase") != "posterior":
        parser.error("Use a checkpoint trained with posterior reconstruction.")
    torch.set_num_threads(4)
    g = Generator(resolution=64, kind=state["generator_kind"]).eval()
    post = PortraitPosterior().eval()
    post.load_state_dict(state["posterior"])
    encoder = feature_net("cpu")
    layout = layout_projection("cpu", "pretrained", state["seed"])
    def vectors(images):
        maps = features(encoder, images)
        return transport_features(maps, layout(maps))

    val = np.load("data/prepared64/val.npy", mmap_mode="r")
    ids = np.random.default_rng(83333).choice(len(val), 512, replace=False)
    target = torch.from_numpy(val[ids]).permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1.
    target_vectors = torch.cat([vectors(b) for b in target.split(32)])
    mean, logv = post(target_vectors)
    noise = normal(mean.shape, 83334, "cpu")
    kl = .5 * (mean.square() + logv.exp() - 1 - logv).mean(dim=1)
    args.out.mkdir(parents=True, exist_ok=True)
    posterior_information(mean, logv).to_csv(args.out / "posterior-information.csv", index=False)
    rows = []
    for weights in ("generator", "ema"):
        g.load_state_dict(state[weights])
        grid = {"Real input": uint8_images(target[:8])}
        for name, z in (("Posterior mean", mean), ("Posterior sample", mean + (.5 * logv).exp() * noise),
                        ("Random prior", noise)):
            images = torch.cat([g(b) for b in z.split(16)])
            generated_vectors = torch.cat([vectors(b) for b in images.split(32)])
            thumbnail = F.avg_pool2d(images, 4)
            real_thumbnail = F.avg_pool2d(target, 4)
            grid[name] = uint8_images(images[:8])
            for shifted in (False, True):
                truth = target_vectors.roll(1, 0) if shifted else target_vectors
                reference = real_thumbnail.roll(1, 0) if shifted else real_thumbnail
                cosine = 1 - (generated_vectors * truth).sum(1)
                coarse = (thumbnail - reference).abs().mean(dim=(1, 2, 3))
                rows.append(dict(weights=weights, code=name, target="shifted" if shifted else "paired",
                                 images=len(target), feature_cost=cosine.mean().item(),
                                 coarse_l1=coarse.mean().item(), total=(coarse + cosine).mean().item()))
        draw_grids(args.out / f"reconstruction-{weights}.png", grid, {}, title="Can the generator redraw a held-out portrait?",
                   detail="Original input and its two reconstructions · last row uses independent random codes")
    pd.DataFrame(dict(validation_index=ids, kl_per_coordinate=kl.numpy())).to_csv(args.out / "posterior-kl.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "reconstruction.csv", index=False)
    print(f"Mean held-out KL per coordinate: {kl.mean().item():.5f}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
