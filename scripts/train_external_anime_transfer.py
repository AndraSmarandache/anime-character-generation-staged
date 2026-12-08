"""Train the native 64 px StyleGAN2 with published or random initial weights."""
import argparse
import csv
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from scripts.sample_external_anime_stylegan import VENDOR_REVISION, display_rgb, load_external_checkpoint
from src.portrait_grid import labelled_rows
from src.stylegan import device_name


STYLEGAN2_SHA256 = "646765410ab5d4ab7ccdf77832838a6ab6eafbb1a5c75405a4bb088bff0d9ca8"
FROZEN_PREFIXES = ("fRGB.", "blocks.res 64.", "blocks.res 32.")
FINE_GENERATOR_PREFIXES = ("blocks.res 32.", "blocks.res 64.")


def normalize(images, device):
    return images.permute(0, 3, 1, 2).contiguous().to(device).float().div(255).sub(.5).div(.375)


def flip(images, rng):
    yes = torch.rand(len(images), generator=rng).to(images.device) < .5
    return torch.where(yes[:, None, None, None], images.flip(-1), images)


@torch.no_grad()
def draw(generator, latents, seed, batch):
    device = latents.device.type
    accelerator = {"cuda": torch.cuda, "mps": torch.mps}.get(device)
    cpu_state = torch.get_rng_state()
    device_state = accelerator.get_rng_state() if accelerator is not None else None
    try:
        torch.manual_seed(seed)
        return torch.cat([generator(group).cpu() for group in latents.split(batch)])
    finally:
        torch.set_rng_state(cpu_state)
        if accelerator is not None:
            accelerator.set_rng_state(device_state)


@torch.no_grad()
def judge(net, groups, device, batch):
    for label, images in groups.items():
        score = torch.cat([net(part.to(device).contiguous()).cpu().flatten() for part in images.split(batch)])
        yield {"group": label, "n": len(score), "positive": int((score > 0).sum()),
               "mean_logit": float(score.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=359041)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--initialization", choices=("published-pair", "published-generator", "random"),
                        default="published-pair", help="the last two choices use the same fresh, fully trainable critic")
    parser.add_argument("--keep-fine-blocks", action="store_true", help="freeze the pretrained 32 px and 64 px generator blocks")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.count) < 1:
        parser.error("steps, batch size and preview count must be positive")
    if args.keep_fine_blocks and args.initialization == "random":
        parser.error("freezing fine blocks requires a pretrained generator")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = device_name() if args.device == "auto" else args.device
    try:
        module, config, source, digest = load_external_checkpoint("StyleGAN2", args.checkpoint, args.vendor)
    except ValueError as error:
        parser.error(str(error))
    if digest != STYLEGAN2_SHA256 or not {"G", "D"}.issubset(source):
        parser.error("use the published WideMax native 64 px checkpoint with both networks")
    generator = module.Generator(**config["Gen_config"]).to(device)
    critic = module.Discriminator(**config["Disc_config"]).to(device)
    published_pair = args.initialization == "published-pair"
    if args.initialization != "random":
        generator.load_state_dict(source["G"])
    if published_pair:
        critic.load_state_dict(source["D"])
    frozen_generator = FINE_GENERATOR_PREFIXES if args.keep_fine_blocks else ()
    for name, value in generator.named_parameters():
        if name.startswith(frozen_generator):
            value.requires_grad_(False)
    frozen_prefixes = FROZEN_PREFIXES if published_pair else ()
    ema = deepcopy(generator).eval().requires_grad_(False)
    critic_original = deepcopy(critic).eval().requires_grad_(False)
    initial_critic_digest = sha256()
    for name, value in critic_original.state_dict().items():
        initial_critic_digest.update(name.encode())
        initial_critic_digest.update(value.cpu().numpy().tobytes())
    trainable = [value for key, value in critic.named_parameters() if not key.startswith(frozen_prefixes)]
    critic.requires_grad_(False)

    excluded = reviewed_exclusions(args.reviewed_exclusions)
    data = load(Path(__file__).resolve().parents[1], include_paths=True, exclude_paths=excluded)
    train = data["train"][0]
    validation, _, paths = data["val"]
    if args.count > len(validation):
        parser.error("preview count exceeds the screened validation set")
    fixed_rng = torch.Generator().manual_seed(args.seed + 1)
    fixed = torch.randn((args.count, config["z_dim"]), generator=fixed_rng).to(device)
    indices = torch.randperm(len(validation), generator=fixed_rng)[:args.count]
    val = normalize(validation[indices], "cpu")
    original = draw(ema, fixed, args.seed + 2, args.batch)
    train_rng = torch.Generator().manual_seed(args.seed + 3)
    aug_rng = torch.Generator().manual_seed(args.seed + 4)
    opt_g = torch.optim.RMSprop((p for p in generator.parameters() if p.requires_grad), lr=3.e-5, alpha=.99)
    opt_d = torch.optim.RMSprop(trainable, lr=1.e-4, alpha=.99)
    gamma, interval = 1., 16
    decay = .5 ** (args.batch / 512)
    args.out.mkdir(parents=True, exist_ok=False)
    options = {"checkpoint_sha256": digest, "vendor_revision": VENDOR_REVISION, "seed": args.seed,
               "batch": args.batch, "device": device, "train_images": len(train), "excluded_paths": excluded,
               "initialization": args.initialization, "initial_critic_sha256": initial_critic_digest.hexdigest(),
               "frozen_critic_prefixes": frozen_prefixes,
               "generator_lr": 3.e-5, "discriminator_lr": 1.e-4,
               "r1_gamma": gamma, "r1_every": interval, "ema_halflife_images": 512}
    if frozen_generator:
        options["frozen_generator_prefixes"] = frozen_generator
    (args.out / "config.json").write_text(json.dumps(options, indent=2) + "\n")
    print(f"Initialisation: {args.initialization}. Fitting on {len(train):,} screened crops on {device}.", flush=True)
    with (args.out / "training.csv").open("w") as file:
        log = csv.writer(file, lineterminator="\n")
        log.writerow(("step", "generator_loss", "discriminator_loss", "real_positive_fraction"))
        for step in range(1, args.steps + 1):
            ids = torch.randint(len(train), (args.batch,), generator=train_rng)
            real = flip(normalize(train[ids], device), aug_rng)
            latent = torch.randn((args.batch, config["z_dim"]), generator=train_rng).to(device)
            regularize = (step - 1) % interval == 0
            opt_d.zero_grad(set_to_none=True)
            for value in trainable:
                value.requires_grad_(True)
            with torch.no_grad():
                fake = flip(generator(latent), aug_rng)
            real.requires_grad_(regularize)
            logits_real, logits_fake = critic(real), critic(fake)
            loss_d = F.softplus(-logits_real).mean() + F.softplus(logits_fake).mean()
            if regularize:
                gradient, = torch.autograd.grad(logits_real.sum(), real, create_graph=True)
                loss_d = loss_d + gamma * interval / 2 * gradient.square().flatten(1).sum(1).mean()
            loss_d.backward()
            opt_d.step()

            critic.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            loss_g = F.softplus(-critic(flip(generator(latent), aug_rng))).mean()
            loss_g.backward()
            opt_g.step()
            with torch.no_grad():
                for average, live in zip(ema.parameters(), generator.parameters(), strict=True):
                    if live.requires_grad:
                        average.lerp_(live, 1 - decay)
            if step == 1 or step % 32 == 0 or step == args.steps:
                row = (step, loss_g.item(), loss_d.item(), float((logits_real.detach() > 0).float().mean()))
                if not np.isfinite(row).all():
                    raise FloatingPointError(f"Non-finite GAN training values at step {step}")
                log.writerow(row)
                file.flush()
                print(f"step {step} G {row[1]:.4f} D {row[2]:.4f}", flush=True)

    final_state = critic.state_dict()
    frozen = [name for name in source["D"] if name.startswith(frozen_prefixes)]
    if not all(torch.equal(source["D"][name], final_state[name].cpu()) for name in frozen):
        raise RuntimeError("a frozen critic tensor changed")
    frozen_g = [name for name in source["G"] if name.startswith(frozen_generator)]
    for state in (generator.state_dict(), ema.state_dict()):
        if not all(torch.equal(source["G"][name], state[name].cpu()) for name in frozen_g):
            raise RuntimeError("a frozen generator tensor changed")
    adapted = draw(ema, fixed, args.seed + 2, args.batch)
    generator_label = "Initial generator" if args.initialization == "random" else "Published generator"
    critic_label = "Published critic" if published_pair else "Initial critic"
    groups = {"Real validation": val, generator_label: original, "Adapted EMA": adapted}
    with (args.out / "critic-scores.csv").open("w") as file:
        table = csv.DictWriter(file, fieldnames=("critic", "group", "n", "positive", "mean_logit"), lineterminator="\n")
        table.writeheader()
        for name, net in ((critic_label, critic_original), ("Adapted critic", critic)):
            table.writerows({"critic": name, **row} for row in judge(net, groups, device, args.batch))
    initial_rgb, adapted_rgb = (display_rgb(batch).clamp(0, 1).mul(255).byte().numpy() for batch in (original, adapted))
    initial_label = "Random native 64" if args.initialization == "random" else "Published native 64"
    labelled_rows([(initial_label, initial_rgb[:8]), ("Adapted native 64", adapted_rgb[:8])], args.out / "comparison.png")
    np.savez_compressed(args.out / "portraits.npz", original=initial_rgb, adapted=adapted_rgb, seed=args.seed + 1,
                        noise_seed=args.seed + 2, validation_index=indices.numpy(),
                        validation_path=paths[indices.numpy()].astype(str))
    pending = args.out / "adapted.tmp"
    torch.save({"ema": ema.state_dict(), "critic": final_state, "steps": args.steps,
                "config": options, "frozen_tensors_verified": len(frozen),
                "frozen_generator_tensors_verified": len(frozen_g)}, pending)
    pending.replace(args.out / "adapted.pt")
    print(f"Verified {len(frozen)} frozen critic tensors and saved {len(adapted_rgb)} matched portraits.", flush=True)


if __name__ == "__main__":
    main()
