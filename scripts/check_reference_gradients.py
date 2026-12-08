"""Compare the deterministic parts of the 64 px reference training graph on CPU and the accelerator."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.stylegan import device_name
from src.stylegan_reference import reference_models
from src.training import mild_augmentation


def gradients(device, inputs, weights):
    g, d = reference_models(device)
    g.load_state_dict(weights[0])
    d.load_state_dict(weights[1])
    z, real, probe = (x.to(device) for x in inputs)
    w = g.mapping(z, None).contiguous()
    synthetic = g.synthesis(w, noise_mode="const", fused_modconv=False)
    rng = torch.Generator().manual_seed(7135)
    judge = lambda x: d(mild_augmentation(x, rng, .20), None)
    fake = judge(synthetic)
    real = real.requires_grad_(True)
    scores = judge(real)
    adv = F.softplus(-fake).mean()
    slope = torch.autograd.grad(scores.sum(), real, create_graph=True)[0]
    penalty = slope.square().flatten(1).sum(1).mean()
    direction = torch.autograd.grad((synthetic * probe).sum(), w, create_graph=True)[0]
    path = direction.square().sum(2).mean(1).sqrt().square().mean()
    gweights = [g.mapping.fc0.weight, g.synthesis.b4.conv1.weight, g.synthesis.b64.torgb.weight]
    dweights = [d.b64.fromrgb.weight, d.b4.out.weight]
    results = {"pixels": synthetic, "real_logits": scores, "fake_logits": fake}
    for name, objective, params in [("Gmain", adv, gweights), ("Greg", path, gweights),
                                     ("Dmain", (F.softplus(-scores) + F.softplus(fake)).mean(), dweights),
                                     ("Dreg", penalty, dweights)]:
        for i, value in enumerate(torch.autograd.grad(objective, params, retain_graph=True)):
            results[f"{name}_{i}"] = value
    return {name: x.detach().cpu().numpy() for name, x in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    device = device_name()
    if device == "cpu":
        parser.error("This diagnostic needs an accelerator for the paired comparison.")
    torch.set_num_threads(3)
    torch.manual_seed(7134)
    g, d = reference_models("cpu")
    weights = g.state_dict(), d.state_dict()
    train = np.load("data/prepared64/train.npy", mmap_mode="r")
    real = torch.from_numpy(train[[0, 1, 2, 3]]).permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1
    inputs = torch.randn(4, 64), real, torch.randn_like(real) / 64
    reference = gradients("cpu", inputs, weights)
    candidate = gradients(device, inputs, weights)
    rows = []
    for name, ref in reference.items():
        delta = candidate[name] - ref
        rows.append((name, np.linalg.norm(delta) / max(np.linalg.norm(ref), 1.e-12),
                     np.abs(delta).max(), np.linalg.norm(ref)))
    table = pd.DataFrame(rows, columns=["quantity", "relative_l2", "max_absolute", "cpu_l2"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
