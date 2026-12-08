"""Evaluate whether a fresh linear classifier can recognise generated portraits by their power spectra."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import torch

from scripts.evaluate_anime_research import power_fractions, real_auc
from src.stylegan import Generator, normal, uint8_images
from src.stylegan_reference import reference_latents, reference_models


def features(images):
    return np.log(np.maximum(power_fractions(images), 1.e-12))


def fit(real, comparison):
    x = np.concatenate((real, comparison))
    y = np.repeat([1., -1.], [len(real), len(comparison)])
    centre, scale = x.mean(0), x.std(0).clip(1.e-8)
    x = (x - centre) / scale

    def objective(params):
        w, b = params[:-1], params[-1]
        margin = y * (np.einsum("ij,j->i", x, w) + b)
        deriv = -y * expit(-margin)
        loss = np.logaddexp(0., -margin).sum() + .5 * (w @ w)
        return loss, np.r_[np.einsum("ij,i->j", x, deriv) + w, deriv.sum()]

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 750, "ftol": 1.e-11})
    if not result.success:
        raise RuntimeError(result.message)
    def predict(values):
        scores = np.einsum("ij,j->i", (values - centre) / scale, result.x[:-1]) + result.x[-1]
        if not np.isfinite(scores).all():
            raise ValueError("The spectral classifier produced a non-finite score.")
        return scores

    return predict


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    n = 512
    prepared = Path("data/prepared64")
    train = np.load(prepared / "train.npy", mmap_mode="r")
    val = np.load(prepared / "val.npy", mmap_mode="r")
    train_ids = np.random.default_rng(75100).choice(len(train), 2 * n, replace=False)
    standard = np.random.default_rng(173).choice(len(val), n, replace=False)
    unused = np.setdiff1d(np.arange(len(val)), standard)
    val_ids = np.random.default_rng(75101).choice(unused, 2 * n, replace=False)
    real_fit, null_fit = np.split(features(train[train_ids]), 2)
    real_eval, null_eval = np.split(features(val[val_ids]), 2)
    training = {"real-null": null_fit}
    evaluation = {"real-null": null_eval}
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        kind = state["generator_kind"]
        if kind == "nvidia-stylegan2":
            g, _ = reference_models("cpu", ffhq_prefix=bool(state["options"].get("ffhq_source_sha256")))
        else:
            g = Generator(resolution=64, kind=kind)
        g.eval().load_state_dict(state["ema"])
        for seed, dest in zip((75102, 75103), (training, evaluation)):
            z = reference_latents(n, g.z_dim, seed, "cpu") if kind == "nvidia-stylegan2" else normal((n, 64), seed, "cpu")
            batches = [g(b, None, noise_mode="const", fused_modconv=False) if kind == "nvidia-stylegan2"
                       else g(b) for b in z.split(16)]
            dest[path.stem] = features(np.concatenate([uint8_images(b) for b in batches]))
    rows = []
    for judge, fit_set in training.items():
        score = fit(real_fit, fit_set)
        authentic = score(real_eval)
        for label, candidate in evaluation.items():
            result = score(candidate)
            rows.append(dict(judge=judge, source=label, per_class=n, real_positive=int((authentic > 0).sum()),
                             comparison_positive=int((result > 0).sum()), auc=real_auc(authentic, result),
                             balanced_accuracy=((authentic > 0).mean() + (result <= 0).mean()) / 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
