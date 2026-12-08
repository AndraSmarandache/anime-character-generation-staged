"""Measure the new feature-gradient scale on training batches at the fork."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.stylegan import Discriminator, Generator, device_name
from src.gan_features import (feature_net, features, layout_projection, portrait_reconstruction,
                          projected_classifier, transport_energy, transport_features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--objective", choices=("transport", "posterior"), default="transport")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["phase"] != "layout-pretrained" or state["generator_kind"] != "filtered-demod":
        parser.error("Use an unaugmented filtered-demod pretrained layout fork.")
    device = device_name()
    model = Generator(resolution=64, kind=state["generator_kind"]).to(device)
    model.load_state_dict(state["generator"])
    d = Discriminator(resolution=64).to(device).eval()
    d.load_state_dict(state["discriminator"])
    encoder = feature_net(device)
    layout = layout_projection(device, "pretrained", state["seed"])
    shallow_head = projected_classifier(device)
    deep_head = projected_classifier(device, channels=256)
    shallow_head.load_state_dict(state["projected_discriminator"])
    deep_head.load_state_dict(state["layout_discriminator"])
    root = Path(__file__).resolve().parents[1]
    train = np.load(root / "data/prepared64/train.npy", mmap_mode="r")
    rng = torch.Generator().manual_seed(82745)
    batch = state["batch"]
    rows = []
    for group in range(12):
        idx = torch.randint(len(train), (batch,), generator=rng).numpy()
        real = torch.from_numpy(train[idx]).permute(0, 3, 1, 2).contiguous().to(device).float().div_(127.5).sub_(1.)
        z = torch.randn(batch, model.latent, generator=rng).to(device)
        with torch.no_grad():
            shallow_real = features(encoder, real)
            real_vectors = transport_features(shallow_real, layout(shallow_real))
        fake = model(z)
        maps = features(encoder, fake)
        deep = layout(maps)
        adv = F.softplus(-d(fake)).mean() + state["projected_weight"] * F.softplus(-shallow_head(maps)).mean()
        adv = adv + state["layout_weight"] * F.softplus(-deep_head(deep)).mean()
        fake_vectors = transport_features(maps, deep)
        if args.objective == "posterior":
            energy = portrait_reconstruction(real, fake, real_vectors, fake_vectors)
        else:
            energy = transport_energy(real_vectors, fake_vectors)
        params = tuple(model.parameters())
        adv_grads = torch.autograd.grad(adv, params, retain_graph=True)
        energy_grads = torch.autograd.grad(energy, params)
        adv_norm, energy_norm = [float(torch.stack([v.square().sum() for v in grads]).sum().sqrt().item())
                                 for grads in (adv_grads, energy_grads)]
        rows.append((group, energy.item(), adv_norm, energy_norm, adv_norm / energy_norm))
    term = "paired_reconstruction" if args.objective == "posterior" else "energy"
    table = pd.DataFrame(rows, columns=["batch", term, "adversarial_grad_norm", f"{args.objective}_grad_norm", "norm_ratio"])
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Non-finite loss or gradient in calibration.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    # choose a quarter of the median adversarial gradient norm, rounded to one significant digit
    print("Calibration weight:", float(f"{.25 * table.norm_ratio.median():.1g}"))
    print(table.median().to_string())


if __name__ == "__main__":
    main()
