"""Train a plain DCGAN control on the native 64 px anime split."""

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from anime_faces.training.batches import EpochBatches
from anime_faces.models.stylegan import device_name, normal, uint8_images
from anime_faces.training.gan_regularizers import mild_augmentation
from anime_faces.visuals.grids import sheet


LATENT = 64
VARIANTS = ("plain", "resize", "smooth", "augment", "spectral", "r1")


def networks(width, *, resize=False):
    generator = []
    inputs = LATENT
    for level, channels in enumerate((width * 8, width * 4, width * 2, width, 3)):
        if resize and level:
            generator.extend((nn.Upsample(scale_factor=2, mode="nearest"),
                              nn.Conv2d(inputs, channels, 3, padding=1, bias=False)))
        else:
            generator.append(nn.ConvTranspose2d(inputs, channels, 4, 1 if level == 0 else 2,
                                               0 if level == 0 else 1, bias=False))
        generator.extend((nn.BatchNorm2d(channels), nn.ReLU()) if channels != 3 else (nn.Tanh(),))
        inputs = channels

    discriminator = []
    inputs = 3
    for level, channels in enumerate((width, width * 2, width * 4, width * 8)):
        discriminator.append(nn.Conv2d(inputs, channels, 4, 2, 1, bias=False))
        if level:
            discriminator.append(nn.BatchNorm2d(channels))
        discriminator.append(nn.LeakyReLU(.2))
        inputs = channels
    discriminator.extend((nn.Conv2d(inputs, 1, 4), nn.Flatten(start_dim=0)))
    return nn.Sequential(*generator), nn.Sequential(*discriminator)


def init_weights(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0., .02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1., .02)
        nn.init.zeros_(module.bias)


@torch.inference_mode()
def dcgan_pool(checkpoint, count, seed):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    generator, _ = networks(config["width"], resize=config.get("variant") == "resize")
    generator.load_state_dict(state["ema"])
    generator.eval()
    latent = normal((count, LATENT, 1, 1), seed, "cpu")
    return np.concatenate([uint8_images(generator(batch)) for batch in latent.split(32)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="screened-train.npy from the StyleGAN run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--variant", choices=VARIANTS, default="plain")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.width) < 1:
        parser.error("epochs, batch and width must be positive")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    device = device_name() if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    data = np.load(args.train, allow_pickle=False)
    if data.shape[1:] != (64, 64, 3) or data.dtype != np.uint8:
        parser.error("train must be a uint8 array of native 64 px RGB portraits")
    config = {"device": device, "seed": args.seed, "width": args.width, "batch": args.batch, "variant": args.variant,
              "train_images": len(data), "split_hash": sha256(data).hexdigest()}
    data = torch.from_numpy(data).to(device).permute(0, 3, 1, 2).contiguous()
    order = EpochBatches(len(data), args.batch, args.seed + 20_000)
    rng = torch.Generator().manual_seed(args.seed)
    aug_rng = torch.Generator().manual_seed(args.seed + 10_000)
    g, d = (model.apply(init_weights).to(device) for model in networks(args.width, resize=args.variant == "resize"))
    if args.variant == "spectral":
        for layer in d:
            if isinstance(layer, nn.Conv2d):
                nn.utils.spectral_norm(layer)  # real-valued dot product supported on mps
    ema = copy.deepcopy(g).eval().requires_grad_(False)
    opt_g, opt_d = (torch.optim.Adam(model.parameters(), lr=.0002, betas=(.5, .999)) for model in (g, d))
    fixed = normal((32, LATENT, 1, 1), args.seed + 1000, device)
    latest = args.out / "latest.pt"
    total = args.epochs * order.steps_per_epoch
    offset, rows = 0, []
    if args.resume:
        record = torch.load(latest, map_location="cpu", weights_only=True)
        if any(record["config"][name] != value for name, value in config.items()) or record["step"] > total:
            parser.error("checkpoint and requested run settings differ")
        for target, key in ((g, "generator"), (d, "discriminator"), (ema, "ema"),
                            (opt_g, "optimizer_g"), (opt_d, "optimizer_d")):
            target.load_state_dict(record[key])
        rng.set_state(record["rng"])
        if "augment_rng" in record:
            aug_rng.set_state(record["augment_rng"])
        offset, rows = record["step"], record["history"]
    (args.out / "config.json").write_text(json.dumps({**config, "epochs": args.epochs}, indent=2) + "\n")
    elapsed = rows[-1]["seconds"] if rows else 0.
    started = monotonic()
    epoch_loss = torch.zeros(2, device=device)
    print(json.dumps({**config, "epochs": args.epochs, "steps": total}), flush=True)

    def view(images):
        return mild_augmentation(images, aug_rng) if args.variant == "augment" else images

    for index in range(offset, total):
        ids = order[index]
        real = data[ids.to(device)].float().div_(127.5).sub_(1.)
        z = torch.randn(len(ids), LATENT, 1, 1, generator=rng).to(device)
        fake = g(z)
        d.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        regularize = args.variant == "r1" and index % 16 == 0
        real.requires_grad_(regularize)
        real_logit = d(view(real))
        negative = F.softplus(-real_logit)
        if args.variant == "smooth":
            negative = negative + .1 * real_logit  # use 0.9 as the real target
        loss_d = negative.mean() + F.softplus(d(view(fake.detach()))).mean()
        if regularize:
            gradient, = torch.autograd.grad(real_logit.sum(), real, create_graph=True)
            loss_d = loss_d + 16 * .5 * gradient.flatten(1).square().sum(1).mean()
        loss_d.backward()
        opt_d.step()

        d.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        loss_g = F.softplus(-d(view(fake))).mean()
        loss_g.backward()
        opt_g.step()
        with torch.no_grad():
            for average, live in zip(ema.parameters(), g.parameters(), strict=True):
                average.lerp_(live, .01)
            for average, live in zip(ema.buffers(), g.buffers(), strict=True):
                average.copy_(live)
            epoch_loss += torch.stack((loss_d, loss_g)).detach() * len(ids)

        step = index + 1
        if step % order.steps_per_epoch == 0:
            epoch = step // order.steps_per_epoch
            losses = (epoch_loss / order.size).tolist()
            if not np.isfinite(losses).all():
                raise ArithmeticError(f"Non-finite loss at epoch {epoch}.")
            row = {"step": step, "epoch": epoch, "images_seen": order.seen(step), "D": losses[0],
                   "G": losses[1], "seconds": elapsed + monotonic() - started}
            rows.append(row)
            epoch_loss.zero_()
            record = {"config": config, "step": step, "history": rows, "rng": rng.get_state(),
                      "augment_rng": aug_rng.get_state(),
                      "generator": g.state_dict(), "discriminator": d.state_dict(), "ema": ema.state_dict(),
                      "optimizer_g": opt_g.state_dict(), "optimizer_d": opt_d.state_dict()}
            partial = latest.with_suffix(".tmp")
            torch.save(record, partial)
            partial.replace(latest)
            pd.DataFrame(rows).to_csv(args.out / "losses.csv", index=False)
            print(f"Epoch {epoch:2d} · D {losses[0]:.3f} · G {losses[1]:.3f}", flush=True)
            if epoch % 10 == 0 or step == total:
                with torch.inference_mode():
                    sheet(uint8_images(ema(fixed))).save(args.out / f"epochs-{epoch:02d}.png")


if __name__ == "__main__":
    main()
