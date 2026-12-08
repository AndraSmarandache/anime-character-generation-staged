"""Train StyleGAN2 on the native 64 px split, optionally starting from an FFHQ generator prefix."""
import argparse
import copy
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.stylegan import device_name, uint8_images
from src.stylegan_reference import FFHQ_SHA256, REVISION, reference_latents, reference_models
from src.training import mild_augmentation, sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("runs/style64-study/reference-seed29"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--ffhq-prefix", type=Path, help="initialise the wider generator from the verified 64 px prefix")
    args = parser.parse_args()
    if args.batch < 4 or args.batch % 4 or min(args.steps, args.interval) < 1:
        parser.error("Use a batch size divisible by four and positive step and interval counts.")
    device = device_name()
    data_file = Path(__file__).resolve().parents[1] / "data/prepared64/train.npy"
    with data_file.open("rb") as source:
        train_hash = file_digest(source, "sha256").hexdigest()
    data = np.load(data_file, mmap_mode="r")
    options = dict(revision=REVISION, seed=args.seed, batch=args.batch, train_sha256=train_hash,
                   device=device, torch_version=str(torch.__version__), gamma=.0002 * 64**2 / args.batch)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()) and args.resume is None:
        parser.error("Choose an empty output folder for a new run.")
    torch.manual_seed(args.seed)
    transfer = args.ffhq_prefix is not None
    prefix = "ffhq-prefix" if transfer else "reference"
    g, d = reference_models(device, ffhq_prefix=transfer)
    if transfer:
        options.update(ffhq_source_sha256=FFHQ_SHA256, readout="ridge-128", generator_lr=.001, discriminator_lr=.0025)
        if not args.resume:
            source = torch.load(args.ffhq_prefix, weights_only=True, map_location="cpu")
            if source["source_sha256"] != FFHQ_SHA256 or source.get("readout") != options["readout"]:
                parser.error("Use the verified transfer weights with the fitted RGB readout.")
            g.load_state_dict(source["generator"])
            del source
    from torch_utils import training_stats
    from training.loss import StyleGAN2Loss

    if device == "mps":
        training_stats._counter_dtype = torch.float32  # mps supports single precision for logging
    g.requires_grad_(False)
    d.requires_grad_(False)
    ema = copy.deepcopy(g).eval()
    sam = torch.Generator().manual_seed(args.seed + 100)
    aug = torch.Generator().manual_seed(args.seed + 200)
    p, sign_sum, sign_count = 0., 0., 0
    loss = StyleGAN2Loss(device, g.mapping, g.synthesis, d,
                         lambda x: mild_augmentation(x, aug, p), r1_gamma=options["gamma"])
    signs = training_stats.Collector(regex="Loss/signs/real")
    stats = training_stats.Collector(regex="Loss/(G/loss|D/loss|r1_penalty|pl_penalty)")
    optimizers = {}
    for name, module, interval in (("G", g, 4), ("D", d, 16)):
        ratio = interval / (interval + 1)
        lr = options.get("generator_lr", .0025) if name == "G" else .0025
        optimizers[name] = torch.optim.Adam(module.parameters(), lr=lr * ratio, betas=(0., .99**ratio))
    first = 0
    rows = []
    backend = {"cpu": torch, "cuda": torch.cuda, "mps": torch.mps}[device]
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["options"] != options:
            parser.error("The checkpoint uses different training data, settings or runtime.")
        first = state["step"]
        if first >= args.steps:
            parser.error("The target must exceed the saved step.")
        if any(int(path.stem.rsplit("-", 1)[1]) > first for path in args.out.glob(f"{prefix}-*.pt")):
            parser.error("This folder already has a later checkpoint. Use a new output folder to fork.")
        for net, key in ((g, "generator"), (d, "discriminator"), (ema, "ema")):
            net.load_state_dict(state[key])
        for name, opt in optimizers.items():
            opt.load_state_dict(state["optimizers"][name])
        loss.pl_mean.copy_(state["pl_mean"])
        sam.set_state(state["sample_rng"])
        aug.set_state(state["aug_rng"])
        torch.set_rng_state(state["cpu_rng"])
        backend.set_rng_state(state["backend_rng"])
        p, sign_sum, sign_count = state["controller"]
        rows = state["rows"]
        del state
    (args.out / "settings.json").write_text(json.dumps(options, indent=2) + "\n")
    fixed = reference_latents(32, g.z_dim, 1028, device)
    condition = torch.empty(args.batch, 0, device=device)
    phases = (("Gmain", g, 1), ("Greg", g, 4), ("Dmain", d, 1), ("Dreg", d, 16))
    print(f"Training from {first} on {device} with {sum(v.numel() for v in g.parameters()):,} generator parameters", flush=True)
    for step in range(first + 1, args.steps + 1):
        idx = torch.randint(len(data), (args.batch,), generator=sam).numpy()
        real = torch.from_numpy(data[idx]).permute(0, 3, 1, 2).contiguous().to(device).float().div_(127.5).sub_(1.)
        for phase, net, interval in phases:
            if (step - 1) % interval:
                continue
            opt = optimizers[phase[0]]
            opt.zero_grad(set_to_none=True)
            net.requires_grad_(True)
            z = torch.randn((args.batch, g.z_dim), generator=sam).to(device)
            loss.accumulate_gradients(phase, real, condition, z, condition, True, interval)
            net.requires_grad_(False)
            opt.step()
        signs.update()
        sign_count += signs.num("Loss/signs/real")
        sign_sum += signs["Loss/signs/real"] * signs.num("Loss/signs/real")
        if step % 4 == 0:
            p = float(np.clip(p + np.sign(sign_sum / sign_count - .6) * args.batch * 4 / 500000, 0., 1.))
            sign_sum, sign_count = 0., 0
        half_life = min(args.batch * 10 / 32 * 1000, (step - 1) * args.batch * .05)
        decay = .5 ** (args.batch / max(half_life, 1.e-8))
        with torch.no_grad():
            for target, live in zip(ema.parameters(), g.parameters()):
                target.lerp_(live, 1. - decay)
            for target, live in zip(ema.buffers(), g.buffers()):
                target.copy_(live)
        save = step % args.interval == 0 or step == args.steps
        if step == 1 or step % 50 == 0 or save:
            stats.update()
            row = dict(step=step, images=step * args.batch, augmentation=p,
                       generator=stats["Loss/G/loss"], discriminator=stats["Loss/D/loss"],
                       r1=stats["Loss/r1_penalty"], path_length=stats["Loss/pl_penalty"])
            if not np.isfinite([row["generator"], row["discriminator"]]).all():
                raise FloatingPointError(f"Non-finite losses at step {step}")
            rows.append(row)
            print(f"{step}  G {row['generator']:.4f}  D {row['discriminator']:.4f}  p {p:.4f}", flush=True)
        if save:
            with torch.no_grad():
                portraits = ema(fixed, None, noise_mode="const", fused_modconv=False)
            if not torch.isfinite(portraits).all():
                raise FloatingPointError(f"Non-finite preview at step {step}")
            stem = f"{prefix}-{step:06d}"
            sheet(uint8_images(portraits), scale=2).save(args.out / f"{stem}.png")
            state = dict(generator_kind="nvidia-stylegan2", options=options, seed=args.seed, step=step,
                         generator=g.state_dict(), discriminator=d.state_dict(), ema=ema.state_dict(),
                         optimizers={name: opt.state_dict() for name, opt in optimizers.items()},
                         pl_mean=loss.pl_mean, controller=(p, sign_sum, sign_count), rows=rows,
                         sample_rng=sam.get_state(), aug_rng=aug.get_state(), cpu_rng=torch.get_rng_state(),
                         backend_rng=backend.get_rng_state())
            pending = args.out / f"{stem}.pt.part"
            torch.save(state, pending)
            pending.replace(args.out / f"{stem}.pt")
            pd.DataFrame(rows).to_csv(args.out / "losses.csv", index=False)


if __name__ == "__main__":
    main()
