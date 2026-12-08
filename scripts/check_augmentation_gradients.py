"""Compare transformed pixels and GAN gradients to an explicit slicing reference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.stylegan import Discriminator, Generator, normal
from src.gan_features import feature_net, features, layout_projection, projected_classifier
from src.training import mild_augmentation


def reference_view(images, probability):
    choices = torch.rand(len(images), 4, generator=torch.Generator().manual_seed(810))
    result = []
    h, w = images.shape[-2:]
    for image, draw in zip(images, choices):
        if draw[0] < probability:
            y, x = (draw[2:] * 5).long().tolist()
            padded = F.pad(image, (2, 2, 2, 2), mode="reflect")
            image = padded[:, y:y + h, x:x + w]
            if draw[1] < .5:
                image = image.flip((-1,))
        result.append(image)
    return torch.stack(result)


def check(state, device):
    model = Generator(resolution=64, kind=state["generator_kind"]).to(device).eval()
    model.load_state_dict(state["generator"])
    d = Discriminator(resolution=64, fixed_spread=state.get("fixed_batch_spread")).to(device).eval()
    d.load_state_dict(state["discriminator"])
    encoder = feature_net(device)
    layout = layout_projection(device, state["layout_head"], state["seed"])
    shallow = projected_classifier(device)
    deep = projected_classifier(device, channels=256)
    shallow.load_state_dict(state["projected_discriminator"])
    deep.load_state_dict(state["layout_discriminator"])
    z = normal((8, model.latent), 1028, device)
    rows = []
    for probability in (0., .2, 1.):
        for method in ("reference", "legacy", "contiguous"):
            pixels = model(z)
            if method == "reference":
                view = reference_view(pixels, probability)
            else:
                rng = torch.Generator().manual_seed(810)
                view = mild_augmentation(pixels, rng, probability, legacy_layout=method == "legacy")
            maps = features(encoder, view)
            loss = F.softplus(-d(view)).mean()
            loss = loss + state["projected_weight"] * F.softplus(-shallow(maps)).mean()
            loss = loss + state["layout_weight"] * F.softplus(-deep(layout(maps))).mean()
            params = (pixels, model.mapping[0].weight, model.layers[0].conv.weight, model.to_rgb.weight)
            grads = [g.detach().flatten().cpu() for g in torch.autograd.grad(loss, params)]
            if method == "reference":
                base = grads
                base_image = view.detach().cpu()
                continue
            pixel_error = (view.detach().cpu() - base_image).abs().max().item()
            for name, grad, ref in zip(("pixels", "mapping", "first_conv", "rgb"), grads, base):
                relative = ((grad - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                cosine = F.cosine_similarity(grad, ref, dim=0).item()
                rows.append((str(torch.__version__), device, probability, method, name, pixel_error, relative, cosine))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["generator_kind"] != "filtered-demod" or state.get("layout_head") != "pretrained":
        parser.error("Supply the filtered-demod checkpoint with the pretrained layout head.")
    torch.set_num_threads(3)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    rows = [row for device in devices for row in check(state, device)]
    table = pd.DataFrame(rows, columns=["torch", "device", "p", "view", "parameter", "max_pixel_error",
                                        "relative_gradient_error", "gradient_cosine"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.groupby(["device", "view"])[["max_pixel_error", "relative_gradient_error"]].max().to_string())
    numeric = table[["max_pixel_error", "relative_gradient_error", "gradient_cosine"]]
    corrected = table.loc[table["view"] == "contiguous", "relative_gradient_error"]
    if not np.isfinite(numeric).all().all() or table.max_pixel_error.max() != 0 or corrected.max() > 1e-4:
        raise RuntimeError("The transformed views or corrected gradients differ from the slicing reference.")


if __name__ == "__main__":
    main()
