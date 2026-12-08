"""Train small 64 px decoders on matched features and portraits from TWDNEv3."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.probe_twdne3_prefix import as_rgb, source_session
from scripts.sample_twdne3 import TWDNE3_SHA256, resize_batch
from src.face_edges import signed_contour_loss
from src.portrait_grid import labelled_rows, to_uint8
from src.stylegan import device_name
from src.twdne3_readout import StyleDecoder, decoder, predict, project_hidden, readout_outputs


def draw_targets(checkpoint, count, seed, *, style=False):
    outputs = readout_outputs(style)
    session = source_session(checkpoint, outputs)
    latents = np.random.default_rng(seed).standard_normal((count, 1, 512), dtype=np.float32)
    projection = np.random.default_rng(seed + 1).standard_normal((64, 512), dtype=np.float32) / np.sqrt(np.float32(512))
    features = np.empty((count, 64, 64, 64), dtype=np.float16)
    portraits, styles = [], []
    for i, latent in enumerate(latents):
        full, hidden, *mapped = session.run(["images", *outputs],
                                           {"latents": latent, "truncation": np.array(1., dtype=np.float32)})
        if not all(np.isfinite(array).all() for array in (full, hidden, *mapped)):
            raise FloatingPointError("non-finite teacher features, style or pixels")
        features[i] = project_hidden(hidden, projection)
        portraits.append(as_rgb(full))
        styles.extend(mapped)
        if (i + 1) % 32 == 0 or i + 1 == count:
            print(f"Saved activations and targets for {i + 1}/{count} latents", flush=True)
    styles = torch.from_numpy(np.concatenate(styles)) if style else None
    return torch.from_numpy(features), resize_batch(portraits), projection, styles


def fit(features, targets, config, out, styles, parent=None):
    device = config["device"]
    train, steps, seed = config["train"], config["steps"], config["seed"]
    models = {}
    variants = (("Pointwise decoder", 1), ("Spatial decoder", 3))
    if parent is not None:
        variants = ()
    elif styles is not None:
        variants = variants[-1:]
    for label, kernel in variants:
        torch.manual_seed(seed + 2)
        models[label] = decoder(kernel).to(device)
    if styles is not None:
        torch.manual_seed(seed + 2)
        conditioned = StyleDecoder()
        if parent is None:
            conditioned.style_mean.copy_(styles[:train].mean(0))
            conditioned.style_scale.copy_(styles[:train].std(0).clamp_min(1.e-3))
        else:
            conditioned.load_state_dict(parent)
            control = StyleDecoder()
            control.load_state_dict(parent)
            models["RGB control"] = control.to(device)
        models["Style decoder"] = conditioned.to(device)
    optimizers = {label: torch.optim.AdamW(model.parameters(), lr=1.e-3) for label, model in models.items()}
    rng = torch.Generator().manual_seed(config.get("batch_seed", seed + 3))
    history = []
    for step in range(1, steps + 1):
        ids = torch.randint(train, (8,), generator=rng)
        hidden = features[ids].to(device=device, dtype=torch.float32)
        rgb = targets[ids].to(device).permute(0, 3, 1, 2).float().div(127.5).sub(1.)
        w = styles[ids].to(device) if styles is not None else None
        for label, model in models.items():
            opt = optimizers[label]
            opt.zero_grad(set_to_none=True)
            output = predict(model, hidden, w)
            error = F.l1_loss(output, rgb)
            edge = signed_contour_loss(output, rgb) if parent is not None else None
            weight = config.get("edge_weight", 0.) if label == "Style decoder" else 0.
            loss = error + weight * edge if weight else error
            loss.backward()
            opt.step()
            if step in (1, steps) or step % 64 == 0:
                row = {"step": step, "decoder": label, "rgb_l1": error.item()}
                if edge is not None:
                    row.update(contour_l1=edge.item(), objective=loss.item())
                history.append(row)
        if step in (1, steps) or step % 64 == 0:
            print(history[-2:], flush=True)
    table = pd.DataFrame(history)
    if not np.isfinite(table.select_dtypes(include="number")).all().all():
        raise FloatingPointError("non-finite student loss")
    table.to_csv(out / "training.csv", index=False)
    return models


@torch.inference_mode()
def render(model, features, styles, device):
    model.eval()
    batches = features.split(8)
    w_batches = styles.to(device).split(8) if styles is not None else [None] * len(batches)
    images = [predict(model, batch.to(device=device, dtype=torch.float32), w).cpu()
              for batch, w in zip(batches, w_batches, strict=True)]
    return to_uint8(torch.cat(images))


def review(models, features, target, config, out, styles, parent=None):
    device = config["device"]
    generated = {label: render(model, features, styles, device) for label, model in models.items()}
    if parent is not None:
        initial = StyleDecoder().to(device)
        initial.load_state_dict(parent)
        initial_images = render(initial, features, styles, device)
        np.savez_compressed(out / "validation-portraits.npz", teacher=target, parent=initial_images,
                            control=generated["RGB control"], contours=generated["Style decoder"])
        generated = {"Initial decoder": initial_images, "RGB control": generated["RGB control"],
                     "Contour decoder": generated["Style decoder"]}
    elif styles is not None:
        wrong_styles = styles.roll(1, 0)  # rotate held-out styles while fixing the feature maps
        shifted = render(models["Style decoder"], features, wrong_styles, device)
        np.savez_compressed(out / "validation-portraits.npz", teacher=target, spatial=generated["Spatial decoder"],
                            conditioned=generated["Style decoder"], shifted=shifted)
        generated["Style rotated"] = shifted
    labelled_rows([(name, images[:8]) for name, images in {"Teacher resized": target, **generated}.items()],
                  out / "comparison.png", label_width=280)
    rows = []
    target = target.astype(np.float32)
    for label, images in generated.items():
        errors = images.astype(np.float32) - target
        full = np.abs(errors).mean((1, 2, 3))
        pooled = np.abs(errors.reshape(-1, 32, 2, 32, 2, 3).mean((2, 4))).mean((1, 2, 3))
        rows.append({"decoder": label, "held_out": len(target), "rgb_mae_median": np.median(full),
                     "pooled_32px_mae_median": np.median(pooled)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation.csv", index=False)
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--seed", type=int, default=359063)
    parser.add_argument("--style", action="store_true", help="compare a spatial decoder with and without mapped style")
    parser.add_argument("--from-readout", type=Path, help="start a paired contour trial from a trained style decoder")
    parser.add_argument("--edge-weight", type=float, default=0.)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.train, args.validation) < 8 or args.steps < 1:
        parser.error("use at least eight training and validation latents and a positive update count")
    if (not math.isfinite(args.edge_weight) or args.edge_weight < 0 or bool(args.edge_weight) != bool(args.from_readout)
            or (args.from_readout and not args.style)):
        parser.error("use --style, --from-readout and a positive --edge-weight together for a contour trial")
    torch.set_num_threads(3)
    config = {key: getattr(args, key) for key in ("train", "validation", "steps", "seed", "device", "style")}
    if config["device"] == "auto":
        config["device"] = device_name()
    config["teacher_sha256"] = TWDNE3_SHA256
    parent = None
    if args.from_readout is not None:
        with args.from_readout.open("rb") as file:
            config["parent_sha256"] = file_digest(file, "sha256").hexdigest()
            file.seek(0)
            checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        parent = checkpoint["readouts"].get("Style decoder")
        if parent is None or any(checkpoint["config"].get(key) != config[key]
                                 for key in ("train", "validation", "seed", "teacher_sha256")):
            parser.error("use a trained style decoder with the same teacher, seed and held-out split")
        config.update(edge_weight=args.edge_weight, batch_seed=args.seed + 10003)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    features, targets, projection, styles = draw_targets(args.checkpoint, args.train + args.validation, args.seed,
                                                         style=args.style)
    if parent is not None and not np.array_equal(projection, checkpoint["projection"].numpy()):
        raise ValueError("parent checkpoint uses a different spatial feature projection")
    models = fit(features, torch.from_numpy(targets), config, args.out, styles, parent)
    validation_styles = styles[args.train:] if styles is not None else None
    review(models, features[args.train:], targets[args.train:], config, args.out, validation_styles, parent)
    torch.save({"readouts": {label: model.cpu().state_dict() for label, model in models.items()},
                "projection": torch.from_numpy(projection), "config": config}, args.out / "readouts.pt")


if __name__ == "__main__":
    main()
