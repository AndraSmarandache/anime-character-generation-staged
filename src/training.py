"""Run a shared warm-up and two matched continuations from its last update."""
import copy
from hashlib import sha256
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from .gan_features import (
    PortraitPosterior, calibrate_close_pairs, feature_net, features, layout_projection,
    pack_features, pair_distances, portrait_decoder, portrait_reconstruction,
    portrait_vectors, projected_classifier, transport_energy, transport_features,
)
from .stylegan import Generator, Discriminator, device_name, normal, uint8_images


def mild_augmentation(images, rng, probability=.25, *, legacy_layout=False):
    """Flip and translate a subset of images with reflected borders."""
    n, _, height, width = images.shape
    choices = torch.rand((n, 4), generator=rng).to(images.device)
    enabled = choices[:, 0] < probability
    flip = enabled & (choices[:, 1] < .5)
    shifts = ((choices[:, 2:] * 5).long() - 2) * enabled[:, None]
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    rows = torch.arange(height, device=images.device)[None, :] + 2 + shifts[:, :1]
    cols = torch.arange(width, device=images.device)[None, :]
    cols = torch.where(flip[:, None], width - 1 - cols, cols) + 2 + shifts[:, 1:]
    batch = torch.arange(n, device=images.device)[:, None, None]
    view = padded[batch, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    return view if legacy_layout else view.contiguous()  # preserve the reference gradient on mps


def edge_blur(images):
    """Soften strong edges while preserving the surrounding colour fields."""
    luma = images.new_tensor([.299, .587, .114])[None, :, None, None]
    gray = (images * luma).sum(dim=1, keepdim=True)
    sobel_x = images.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel = torch.stack((sobel_x, sobel_x.T))[:, None]
    slopes = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), sobel)
    strength = slopes.square().sum(dim=1, keepdim=True)
    count = strength.shape[-1] * strength.shape[-2] // 5
    strongest = strength.flatten(1).topk(count).values
    cutoff = strongest[:, -1].reshape(-1, 1, 1, 1)
    mask = (strength > cutoff).to(images.dtype)
    mask = F.avg_pool2d(mask, 3, stride=1, padding=1, count_include_pad=False)
    taps = images.new_tensor([1, 4, 6, 4, 1]) / 16
    kernel = taps.outer(taps).expand(3, 1, 5, 5)
    smooth = F.conv2d(F.pad(images, (2, 2, 2, 2), mode="reflect"), kernel, groups=3)
    return images.lerp(smooth, mask)


@torch.no_grad()
def build_replay_pool(checkpoints, device):
    groups = []
    for index, path in enumerate(checkpoints):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["resolution"] != 64:
            raise ValueError("Replay checkpoints must generate native 64 px portraits.")
        model = Generator(resolution=64, kind=state["generator_kind"]).to(device).eval()
        model.load_state_dict(state["ema"])
        latents = normal((1024, model.latent), 42017 + index, device)
        groups.append(torch.cat([model(z) for z in latents.split(32)]))
    return torch.stack(groups)


def coarse_path_lengths(generator, latents, rng):
    w = generator.mapping(latents)
    images = generator.synthesize(w, alternate=w.detach(), cutoff=6)
    noise = torch.randn(images.shape, generator=rng, dtype=images.dtype).to(images.device) / images.shape[-1]
    direction, = torch.autograd.grad((images * noise).sum(), w, create_graph=True)
    return (direction.square().sum(dim=1) + 1e-8).sqrt()


def sheet(images, columns=8, scale=1):
    h, w = images.shape[1:3]
    grid = Image.new("RGB", (columns * w, ((len(images) + columns - 1) // columns) * h), "white")
    for i, img in enumerate(images):
        grid.paste(Image.fromarray(img), ((i % columns) * w, (i // columns) * h))
    return grid.resize((grid.width * scale, grid.height * scale), Image.Resampling.NEAREST)


def run_experiment(train_path, out, warmup=8000, extension=2000, batch=32, seed=28, weight=.1,
                   *, include_perceptual=True, research_arms=None, generator_kind="compact",
                   resume_from=None, spread_weight=0., mix_probability=0., projected_weight=0.,
                   packed_weight=0., patch_weight=0., diversity_weight=0., reconstruction_weight=0.,
                   balanced_batches=False, layout_head=None, replay_from=(), coarse_path_weight=0.,
                   edge_rank_weight=0., geometry_probe=None, geometry_labels=None, geometry_weight=0.,
                   fixed_batch_spread=False, adaptive_augmentation=False, legacy_augmentation_layout=False,
                   transport_weight=0., posterior_weight=0., face_balance_loss=None,
                   face_balance_weight=0., face_balance_key=None):
    """Sample batches with replacement. Reuse the same continuation RNG and optimizer states."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = device_name()
    torch.manual_seed(seed)
    data = torch.from_numpy(np.load(train_path)).permute(0, 3, 1, 2).contiguous().to(device)
    resolution = data.shape[-1]
    if data.shape[1:] != (3, resolution, resolution):
        raise ValueError("The training array must contain square RGB images.")
    g = Generator(resolution=resolution, kind=generator_kind).to(device)
    d = Discriminator(resolution=resolution).to(device)
    ema = copy.deepcopy(g).eval().requires_grad_(False)
    if g.rgb_skips is not None and (resume_from is None or spread_weight or mix_probability):
        raise ValueError("RGB skips require a filtered-demod baseline checkpoint.")
    if g.early_refinements is not None and (resume_from is None or layout_head != "pretrained"):
        raise ValueError("Early refinements require a pretrained layout checkpoint.")
    if g.geometry_encoder is not None and (
        resume_from is None or layout_head != "pretrained" or geometry_probe is None or geometry_labels is None
        or not np.isfinite(geometry_weight) or geometry_weight <= 0
    ):
        raise ValueError("Geometry requires training labels, a probe and a pretrained layout checkpoint.")
    if g.geometry_encoder is None and (geometry_probe is not None or geometry_labels is not None or geometry_weight):
        raise ValueError("Geometry guidance is only available for the geometry generator.")
    extensions = {
        "rgb_skips": g.rgb_skips, "early_refinements": g.early_refinements, "geometry_encoder": g.geometry_encoder,
    }
    extension_name, extension_module = next(
        ((name, layers) for name, layers in extensions.items() if layers is not None), ("", None),
    )
    restored_params = [
        param for key, param in g.named_parameters() if not key.startswith(f"{extension_name}.")
    ]
    opt_g = torch.optim.Adam(restored_params, lr=.0003, betas=(0., .99))
    opt_d = torch.optim.Adam(d.parameters(), lr=.00025, betas=(0., .99))
    fixed = normal((32, g.latent), seed + 1000, device)
    rows = []
    started = monotonic()
    tracking = research_arms is not None or resume_from is not None
    objects = (g, d, ema, opt_g, opt_d)
    columns = ["phase", "step", "D", "G_adversarial", "feature_l1", "G_total", "seconds"]
    if tracking:
        columns.extend(("R1", "real_logit", "fake_logit", "feature_spread"))
    if spread_weight < 0 or (spread_weight and resume_from is None):
        raise ValueError("Feature spread is an opt-in checkpoint continuation.")
    if not 0 <= mix_probability <= 1 or (mix_probability and (spread_weight or resume_from is None)):
        raise ValueError("Style mixing requires a baseline checkpoint and a probability in [0, 1].")
    if not np.isfinite(projected_weight) or projected_weight < 0 or (projected_weight and not mix_probability):
        raise ValueError("The projected discriminator requires a style-mixing continuation.")
    if not np.isfinite(packed_weight) or packed_weight < 0 or (packed_weight and (not projected_weight or batch % 2)):
        raise ValueError("The packed discriminator requires a projected continuation and an even batch size.")
    if not np.isfinite(patch_weight) or patch_weight < 0 or (patch_weight and (not projected_weight or packed_weight)):
        raise ValueError("The local patch arm requires the single-image auxiliary discriminator.")
    if not np.isfinite(diversity_weight) or diversity_weight < 0 or (diversity_weight and (
        not projected_weight or packed_weight or patch_weight or min(batch, len(data)) < 2
    )):
        raise ValueError("Close-pair regularization requires the single-image auxiliary arm and batches of at least two.")
    if not np.isfinite(reconstruction_weight) or reconstruction_weight < 0 or (reconstruction_weight and (
        not projected_weight or packed_weight or patch_weight or diversity_weight or resolution != 64
    )):
        raise ValueError("Reconstruction requires a 64 px single-image auxiliary arm.")
    if balanced_batches and (
        not projected_weight or packed_weight or patch_weight or diversity_weight or reconstruction_weight
        or resolution != 64 or batch < 2 or batch % 2
    ):
        raise ValueError("Balanced batches require a 64 px single-image auxiliary arm and an even batch size.")
    if layout_head is not None and (
        layout_head not in ("random", "pretrained") or resolution != 64 or not projected_weight or packed_weight
        or patch_weight or diversity_weight or reconstruction_weight or balanced_batches
    ):
        raise ValueError("The layout head requires a 64 px single-image auxiliary arm and a valid projection.")
    if not np.isfinite(edge_rank_weight) or edge_rank_weight < 0 or (edge_rank_weight and (
        resume_from is None or layout_head != "pretrained" or generator_kind != "filtered-demod"
    )):
        raise ValueError("Edge ranking requires a pretrained layout continuation.")
    if fixed_batch_spread and (
        resume_from is None or layout_head != "pretrained" or generator_kind != "filtered-demod" or edge_rank_weight
    ):
        raise ValueError("Fixed batch spread requires a pretrained layout continuation.")
    if not np.isfinite(transport_weight) or transport_weight < 0 or (transport_weight and (
        resume_from is None or layout_head != "pretrained" or generator_kind != "filtered-demod"
        or adaptive_augmentation or fixed_batch_spread or edge_rank_weight or batch % 2
    )):
        raise ValueError("Transport requires an even batch and the unaugmented pretrained layout arm.")
    if adaptive_augmentation and (
        resume_from is None or layout_head != "pretrained" or generator_kind != "filtered-demod"
        or fixed_batch_spread or edge_rank_weight
    ):
        raise ValueError("Adaptive augmentation requires a pretrained layout continuation.")
    if not np.isfinite(posterior_weight) or posterior_weight < 0 or (posterior_weight and (
        resume_from is None or layout_head != "pretrained" or generator_kind != "filtered-demod"
        or adaptive_augmentation or fixed_batch_spread or edge_rank_weight or transport_weight
    )):
        raise ValueError("Posterior reconstruction requires the ordinary pretrained layout continuation.")
    if replay_from and (
        len(replay_from) != 2 or resolution != 64 or not projected_weight or packed_weight or patch_weight
        or diversity_weight or reconstruction_weight or balanced_batches or layout_head is not None or coarse_path_weight
    ):
        raise ValueError("Replay requires two sources and a 64 px single-image auxiliary arm.")
    if not np.isfinite(coarse_path_weight) or coarse_path_weight < 0 or (coarse_path_weight and (
        resolution != 64 or generator_kind != "filtered-demod" or not projected_weight or packed_weight
        or patch_weight or diversity_weight or reconstruction_weight or balanced_batches or layout_head is not None
    )):
        raise ValueError("Coarse path regularization requires the filtered 64 px single-image auxiliary arm.")
    replay = None
    if replay_from:
        replay_hashes = tuple(sha256(Path(path).read_bytes()).hexdigest() for path in replay_from)
        if len(set(replay_hashes)) != len(replay_hashes):
            raise ValueError("Choose two distinct replay source checkpoints.")
        replay_rng = torch.Generator().manual_seed(seed + 60000)
    path_mean = None
    path_interval = 16
    if coarse_path_weight:
        path_rng = torch.Generator().manual_seed(seed + 70000)
    diversity_reference = None
    if diversity_weight:
        diversity_pairs = torch.triu_indices(batch, batch, offset=1, device=device)
    spread_encoder = feature_net(device) if spread_weight else None
    projected_encoder = feature_net(device) if projected_weight else None
    layout_encoder = layout_projection(device, layout_head, seed) if layout_head is not None else None
    auxiliary_heads = {}
    head_configs = (
        ("projected", 1, projected_weight), ("packed", 2, packed_weight), ("patch", 1, patch_weight),
        ("layout", 1, .25 if layout_encoder is not None else 0.),
    )
    for offset, (name, pack_size, loss_weight) in enumerate(head_configs, start=2):
        if not loss_weight:
            continue
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 10000 * offset)
            head = projected_classifier(device, pack_size, spatial=name == "patch",
                                        channels=256 if name == "layout" else 128)
        optimizer = torch.optim.Adam(head.parameters(), lr=.00025, betas=(0., .99))
        auxiliary_heads[name] = (head, optimizer, pack_size, loss_weight)
        columns.extend((f"{name}_D", f"{name}_G"))
    if diversity_weight:
        columns.append("close_pair_G")
    decoder = None
    if reconstruction_weight:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 50000)
            decoder = portrait_decoder().to(device)
        opt_decoder = torch.optim.Adam(decoder.parameters(), lr=.00025, betas=(0., .99))
        columns.append("reconstruction_D")
    if replay_from:
        columns.extend(("replay_D", "D_total"))
    if coarse_path_weight:
        columns.extend(("coarse_path_G", "coarse_path_target"))
    if edge_rank_weight:
        columns.append("edge_rank_D")
    if transport_weight:
        columns.append("transport_G")
    if posterior_weight:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 83000)
            posterior = PortraitPosterior().to(device)
        posterior_rng = torch.Generator().manual_seed(seed + 83100)
        opt_posterior = torch.optim.Adam(posterior.parameters(), lr=.0003, betas=(0., .99))
        columns.extend(("paired_reconstruction", "kl_per_coordinate"))
    if adaptive_augmentation:
        columns.extend(("augmentation_p", "real_sign"))
        view_rng = torch.Generator().manual_seed(seed + 82000)
        augmentation_p, sign_sum, sign_count = .2, 0., 0
        ada_phase = "adaptive-augment" if legacy_augmentation_layout else "adaptive-contiguous"
    shape_probe = None
    if g.geometry_encoder is not None:
        from .landmarks import LandmarkProbe

        positions, keep = geometry_labels
        if (
            positions.shape != (len(data), 28, 2) or keep.shape != (len(data),)
            or keep.dtype != np.bool_ or not keep.any() or not np.isfinite(positions).all()
        ):
            raise ValueError("Geometry labels must align with the training portraits.")
        positions = positions.astype(np.float32, copy=False)
        shape_hash = sha256(positions.tobytes() + keep.tobytes()).hexdigest()
        probe_path = Path(geometry_probe)
        probe_hash = sha256(probe_path.read_bytes()).hexdigest()
        with torch.random.fork_rng(devices=[]):
            shape_probe = LandmarkProbe().to(device).eval().requires_grad_(False)
        shape_probe.load_state_dict(torch.load(probe_path, map_location="cpu", weights_only=True))
        geometry_mask = torch.from_numpy(keep).to(device)
        geometry_shapes = torch.from_numpy(positions).to(device)
        valid_shapes = geometry_shapes[geometry_mask]
        geometry_mean = valid_shapes.mean(dim=0)
        shape_rng = torch.Generator().manual_seed(seed + 53911)
        sample_shapes = valid_shapes[torch.randint(len(valid_shapes), (512,), generator=shape_rng).to(device)]
        columns.append("geometry_G")

    if face_balance_loss is not None:
        if not (face_balance_weight > 0 and np.isfinite(face_balance_weight) and face_balance_key
                and resume_from is not None and layout_head == "pretrained" and generator_kind == "filtered-demod"):
            raise ValueError("Face-balance guidance needs a valid calibrated pretrained-layout continuation.")
        face_balance_loss = face_balance_loss.to(device)
        columns.append("face_balance_G")

    def save_state(name, update, rng, aug_rng):
        record = {
            "step": update, "seed": seed, "batch": batch, "resolution": resolution,
            "generator_kind": generator_kind, "phase": name, "mix_probability": mix_probability,
            "generator": g.state_dict(), "discriminator": d.state_dict(), "ema": ema.state_dict(),
            "optimizer_g": opt_g.state_dict(), "optimizer_d": opt_d.state_dict(),
            "sample_rng": rng.get_state(), "augment_rng": aug_rng.get_state(),
        }
        for kind, (head, optimizer, _, loss_weight) in auxiliary_heads.items():
            record[f"{kind}_discriminator"] = head.state_dict()
            record[f"{kind}_optimizer"] = optimizer.state_dict()
            record[f"{kind}_weight"] = loss_weight
        if diversity_reference is not None:
            record["diversity_weight"] = diversity_weight
            record["diversity_reference"] = diversity_reference
        if decoder is not None:
            record["reconstruction_weight"] = reconstruction_weight
            record["portrait_decoder"] = decoder.state_dict()
            record["optimizer_decoder"] = opt_decoder.state_dict()
        if balanced_batches:
            record["balanced_batches"] = True
        if d.fixed_spread is not None:
            record["fixed_batch_spread"] = d.fixed_spread
        if face_balance_loss is not None:
            record.update(face_balance_key=face_balance_key, face_balance_weight=face_balance_weight)
        if transport_weight:
            record["transport_weight"] = transport_weight
        if posterior_weight:
            record.update(posterior=posterior.state_dict(), posterior_weight=posterior_weight,
                          posterior_rng=posterior_rng.get_state(), posterior_optimizer=opt_posterior.state_dict())
        if adaptive_augmentation:
            record["ada_state"] = {
                "p": augmentation_p, "sign_sum": sign_sum, "sign_count": sign_count,
                "view_rng": view_rng.get_state(),
            }
        if layout_encoder is not None:
            record["layout_head"] = layout_head
        if replay is not None:
            record["replay_source_hashes"] = replay_hashes
            record["replay_rng"] = replay_rng.get_state()
        if coarse_path_weight:
            record["coarse_path_weight"] = coarse_path_weight
            record["coarse_path_mean"] = path_mean
            record["coarse_path_rng"] = path_rng.get_state()
        if edge_rank_weight:
            record["edge_rank_weight"] = edge_rank_weight
        if shape_probe is not None:
            record["geometry_weight"] = geometry_weight
            record["geometry_label_hash"] = shape_hash
            record["geometry_probe_hash"] = probe_hash
            record["geometry_samples"] = sample_shapes.cpu()
        path = out / f"{name}-{update:05d}.pt"
        partial = path.with_suffix(".tmp")
        torch.save(record, partial)
        partial.replace(path)
        pd.DataFrame(rows, columns=columns).to_csv(out / "losses.csv", index=False)

    def phase(name, steps, offset, rng_seed, perceptual=None, *, gamma=0., augment=False, state=None):
        nonlocal path_mean, augmentation_p, sign_sum, sign_count
        rng = torch.Generator().manual_seed(rng_seed)
        aug_rng = torch.Generator().manual_seed(rng_seed + 10000)
        if state is not None:
            rng.set_state(state["sample_rng"])
            aug_rng.set_state(state["augment_rng"])

        def critic_view(images):
            if adaptive_augmentation:
                return mild_augmentation(images, view_rng, augmentation_p, legacy_layout=legacy_augmentation_layout)
            return mild_augmentation(images, aug_rng, legacy_layout=legacy_augmentation_layout) if augment else images

        for step in range(1, steps + 1):
            update = offset + step
            idx = torch.randint(len(data), (batch,), generator=rng).to(device)
            real = data[idx].float().div_(127.5).sub_(1.)
            z = torch.randn(batch, g.latent, generator=rng).to(device)
            shape = None
            if shape_probe is not None:
                valid = geometry_mask[idx]
                shape = torch.where(valid[:, None, None], geometry_shapes[idx], geometry_mean)
            if mix_probability and torch.rand((), generator=aug_rng).item() < mix_probability:
                boundary = int(torch.randint(1, len(g.layers) // 2, (), generator=aug_rng)) * 2
                alternate = torch.randn(batch, g.latent, generator=aug_rng).to(device)
                fake = g(z, alternate, boundary, geometry=shape)
            else:
                fake = g(z, geometry=shape)
            d.requires_grad_(True)
            real.requires_grad_(gamma > 0)
            real_input = critic_view(real)
            real_map = d.features(real_input)
            fake_input = critic_view(fake.detach())
            if balanced_batches:
                real_logit, fake_logit = d.score_balanced(real_map, d.features(fake_input))
            else:
                real_logit, fake_logit = d.score_features(real_map), d(fake_input)
            fake_loss = F.softplus(fake_logit).mean()
            loss_d = F.softplus(-real_logit).mean() + fake_loss
            penalty = loss_d.new_zeros(())
            loss_d_total = loss_d
            auxiliary_d = {}
            if auxiliary_heads:
                with torch.no_grad():
                    real_features = features(projected_encoder, real_input if adaptive_augmentation else real)
                    fake_features = features(projected_encoder, fake_input if adaptive_augmentation else fake.detach())
                    if layout_encoder is not None:
                        real_layout, fake_layout = layout_encoder(real_features), layout_encoder(fake_features)
                    if edge_rank_weight:
                        soft_layout = layout_encoder(features(projected_encoder, edge_blur(real)))
            for kind, (head, optimizer, pack_size, _) in auxiliary_heads.items():
                head.requires_grad_(True)
                real_input_maps, fake_input_maps = (
                    (real_layout, fake_layout) if kind == "layout" else (real_features, fake_features)
                )
                real_scores = head(pack_features(real_input_maps, pack_size))
                fake_scores = head(pack_features(fake_input_maps, pack_size))
                auxiliary_d[kind] = F.softplus(-real_scores).mean() + F.softplus(fake_scores).mean()
                if kind == "layout" and edge_rank_weight:
                    soft_scores = head(soft_layout)
                    edge_rank_loss = F.softplus(soft_scores - real_scores).mean()
                    auxiliary_d[kind] = auxiliary_d[kind] + edge_rank_weight * edge_rank_loss
                optimizer.zero_grad(set_to_none=True)
                auxiliary_d[kind].backward()
                optimizer.step()
                head.requires_grad_(False)
            if gamma > 0:
                grad, = torch.autograd.grad(real_logit.sum(), real, create_graph=True)
                penalty = gamma / 2 * grad.square().flatten(1).sum(dim=1).mean()
                loss_d_total = loss_d + penalty
            if decoder is not None:
                target = F.avg_pool2d(real_input.detach().contiguous(), 4)  # keep the 16 px composition of the real image
                reconstruction = F.l1_loss(decoder(real_map), target)
                loss_d_total = loss_d_total + reconstruction_weight * reconstruction
                opt_decoder.zero_grad(set_to_none=True)
            if replay is not None:
                source = int(torch.randint(len(replay), (), generator=replay_rng))
                indices = torch.randint(replay.shape[1], (batch,), generator=replay_rng).to(device)
                replay_loss = F.softplus(d(replay[source, indices])).mean()
                loss_d_total = loss_d_total + .25 * (replay_loss - fake_loss)  # keep the total negative weight at one
            opt_d.zero_grad(set_to_none=True)
            loss_d_total.backward()
            opt_d.step()
            if decoder is not None:
                opt_decoder.step()
            d.requires_grad_(False)
            generator_input = critic_view(fake)
            if balanced_batches:
                _, generator_logit = d.score_balanced(d.features(real_input.detach()), d.features(generator_input))
            else:
                generator_logit = d(generator_input)
            adv = F.softplus(-generator_logit).mean()
            loss_p = fake.new_zeros(())
            spread_loss = fake.new_zeros(())
            if perceptual is not None:
                with torch.no_grad():
                    target = features(perceptual, real).mean(dim=(0, 2, 3))
                current = features(perceptual, fake).mean(dim=(0, 2, 3))
                loss_p = F.l1_loss(current, target)
            if spread_encoder is not None:
                with torch.no_grad():
                    target = features(spread_encoder, real).mean(dim=(2, 3))
                    target_spread = (target.var(dim=0, unbiased=False) + 1e-6).sqrt()
                current = features(spread_encoder, fake).mean(dim=(2, 3))
                current_spread = (current.var(dim=0, unbiased=False) + 1e-6).sqrt()
                spread_loss = F.l1_loss(current_spread, target_spread)
            loss_g = adv + weight * loss_p
            if spread_encoder is not None:
                loss_g = loss_g + spread_weight * spread_loss
            auxiliary_g = {}
            if auxiliary_heads:
                generated_features = features(projected_encoder, generator_input if adaptive_augmentation else fake)
                if layout_encoder is not None:
                    generated_layout = layout_encoder(generated_features)
            for kind, (head, _, pack_size, loss_weight) in auxiliary_heads.items():
                output_maps = generated_layout if kind == "layout" else generated_features
                auxiliary_g[kind] = F.softplus(-head(pack_features(output_maps, pack_size))).mean()
                loss_g = loss_g + loss_weight * auxiliary_g[kind]
            if transport_weight:
                real_vectors = transport_features(real_features, real_layout)
                fake_vectors = transport_features(generated_features, generated_layout)
                transport = transport_energy(real_vectors, fake_vectors)
                loss_g = loss_g + transport_weight * transport
            if posterior_weight:
                target_vectors = transport_features(real_features, real_layout)
                mean, log_variance = posterior(target_vectors)
                noise = torch.randn(mean.shape, generator=posterior_rng).to(device)
                reconstruction = g(mean + (.5 * log_variance).exp() * noise)
                maps = features(projected_encoder, reconstruction)
                vectors = transport_features(maps, layout_encoder(maps))
                paired = portrait_reconstruction(real, reconstruction, target_vectors, vectors)
                kl = .5 * (mean.square() + log_variance.exp() - 1 - log_variance).mean()
                loss_g = loss_g + posterior_weight * (paired + .05 * kl)
                opt_posterior.zero_grad(set_to_none=True)
            if diversity_reference is not None:
                margin, real_deficit = diversity_reference
                distances = pair_distances(portrait_vectors(generated_features), diversity_pairs)
                deficit = (margin - distances).relu().mean()
                close_pair_loss = (deficit - real_deficit).relu() / margin
                loss_g = loss_g + diversity_weight * close_pair_loss
            measure_path = bool(coarse_path_weight and update % path_interval == 0)
            path_loss = fake.new_zeros(())
            if measure_path:
                lengths = coarse_path_lengths(g, z[:4], path_rng)
                current_mean = float(lengths.detach().mean().cpu())
                path_mean = current_mean if path_mean is None else .99 * path_mean + .01 * current_mean
                path_loss = (lengths - path_mean).square().mean()
                loss_g = loss_g + coarse_path_weight * path_interval * path_loss
            if shape_probe is not None:
                point_loss = F.smooth_l1_loss(shape_probe(fake), shape, beta=.1, reduction="none")
                shape_loss = (point_loss.mean(dim=(1, 2)) * valid).sum() / valid.sum().clamp_min(1)
                loss_g = loss_g + geometry_weight * shape_loss
            if face_balance_loss is not None:
                balance_value = face_balance_loss(fake)
                loss_g = loss_g + face_balance_weight * balance_value
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            if posterior_weight:
                opt_posterior.step()
            if adaptive_augmentation:
                used_p = augmentation_p
                real_sign = real_logit.detach().sign().mean().item()
                sign_sum += real_sign * batch
                sign_count += batch
                if sign_count == 4 * batch:
                    direction = np.sign(sign_sum / sign_count - .6)
                    augmentation_p = float(np.clip(augmentation_p + direction * sign_count / 500000, 0., 1.))
                    sign_sum, sign_count = 0., 0
            with torch.no_grad():
                for avg, live in zip(ema.parameters(), g.parameters()):
                    avg.lerp_(live, .01)
            if step == 1 or step % 50 == 0 or step == steps or measure_path:
                stats = [float(x.detach().cpu()) for x in (loss_d, adv, loss_p, loss_g)]
                row = [name, update, *stats, round(monotonic() - started, 2)]
                if tracking:
                    row.extend(float(x.detach().cpu()) for x in
                               (penalty, real_logit.mean(), fake_logit.mean(), spread_loss))
                for kind in auxiliary_heads:
                    row.extend(float(x.detach().cpu()) for x in (auxiliary_d[kind], auxiliary_g[kind]))
                if diversity_reference is not None:
                    row.append(float(close_pair_loss.detach().cpu()))
                if decoder is not None:
                    row.append(float(reconstruction.detach().cpu()))
                if replay is not None:
                    row.extend(float(x.detach().cpu()) for x in (replay_loss, loss_d_total))
                if coarse_path_weight:
                    row.extend((float(path_loss.detach().cpu()), path_mean or 0.))
                if edge_rank_weight:
                    row.append(float(edge_rank_loss.detach().cpu()))
                if transport_weight:
                    row.append(float(transport.detach().cpu()))
                if posterior_weight:
                    row.extend((paired.item(), kl.item()))
                if adaptive_augmentation:
                    row.extend((used_p, real_sign))
                if shape_probe is not None:
                    row.append(float(shape_loss.detach().cpu()))
                if face_balance_loss is not None:
                    row.append(balance_value.item())
                if not np.isfinite(row[2:]).all():
                    raise ArithmeticError(f"Non-finite training statistic in {name} at {update}.")
                rows.append(row)
            if step == 1 or step % 1000 == 0 or step == steps:
                with torch.no_grad():
                    fixed_shapes = sample_shapes[:len(fixed)] if shape_probe is not None else None
                    sheet(uint8_images(ema(fixed, geometry=fixed_shapes))).save(out / f"{name}-{update:04}.png")
                print(f"{name} {update:5} | D {stats[0]:.3f} | G {stats[1]:.3f}", flush=True)
            if tracking and (step == steps or update % 2000 == 0):
                save_state(name, update, rng, aug_rng)
        torch.save(ema.state_dict(), out / f"{name}.pt")

    if resume_from is not None:
        if include_perceptual or research_arms:
            raise ValueError("A checkpoint continuation runs a single baseline arm.")
        snapshot = torch.load(resume_from, map_location="cpu", weights_only=True)
        starting_phase = snapshot.get("phase")
        adding_layers = g.rgb_skips is not None or (extension_module is not None and starting_phase == "layout-pretrained")
        starting_kind = "filtered-demod" if adding_layers else generator_kind
        expected = (seed, batch, resolution, starting_kind)
        recorded = (snapshot["seed"], snapshot["batch"], snapshot["resolution"],
                    snapshot.get("generator_kind", "compact"))
        if expected != recorded:
            raise ValueError("The checkpoint does not match the continuation settings.")
        auxiliary_phases = (
            "mix", "projected", "packed", "patch", "diversity", "reconstruction", "balanced",
            "layout-random", "layout-pretrained", "replay", "coarse-path", "early-residual", "edge-rank",
            "geometry", "spatial-geometry", "fixed-spread", "adaptive-augment", "adaptive-contiguous", "transport", "posterior", "face-balance",
        )
        if starting_phase in auxiliary_phases and snapshot["mix_probability"] != mix_probability:
            raise ValueError("Keep the same style-mixing probability when extending that arm.")
        if auxiliary_heads and starting_phase is not None and starting_phase not in auxiliary_phases:
            raise ValueError("Start the projected discriminator from the style-mixing control.")
        if packed_weight and starting_phase not in ("projected", "packed"):
            raise ValueError("Start the packed discriminator from a projected checkpoint.")
        if patch_weight and starting_phase not in ("projected", "patch"):
            raise ValueError("Start the local patch discriminator from a projected checkpoint.")
        if diversity_weight and starting_phase not in ("projected", "diversity"):
            raise ValueError("Start close-pair regularization from a projected checkpoint.")
        if starting_phase == "diversity" and snapshot["diversity_weight"] != diversity_weight:
            raise ValueError("Keep the close-pair weight when extending that arm.")
        if decoder is not None and starting_phase not in ("projected", "reconstruction"):
            raise ValueError("Start discriminator reconstruction from a projected checkpoint.")
        if starting_phase == "reconstruction":
            if snapshot["reconstruction_weight"] != reconstruction_weight:
                raise ValueError("Keep the reconstruction weight when extending that arm.")
            decoder.load_state_dict(snapshot["portrait_decoder"])
            opt_decoder.load_state_dict(snapshot["optimizer_decoder"])
        if balanced_batches and starting_phase not in ("projected", "balanced"):
            raise ValueError("Start balanced batches from a projected checkpoint.")
        if snapshot.get("balanced_batches") and not balanced_batches:
            raise ValueError("Keep balanced batches when extending that arm.")
        layout_sources = ("projected", f"layout-{layout_head}")
        if g.early_refinements is not None:
            layout_sources = ("layout-pretrained", "early-residual")
        if edge_rank_weight:
            layout_sources = ("layout-pretrained", "edge-rank")
        if fixed_batch_spread:
            layout_sources = ("layout-pretrained", "fixed-spread")
        if transport_weight:
            layout_sources = ("layout-pretrained", "transport")
        if starting_phase == "transport" and snapshot["transport_weight"] != transport_weight:
            raise ValueError("Keep the transport loss weight when extending its checkpoint.")
        if posterior_weight:
            layout_sources = ("layout-pretrained", "posterior")
        if starting_phase == "posterior":
            if not posterior_weight or snapshot["posterior_weight"] != posterior_weight:
                raise ValueError("Keep the posterior weight when extending its checkpoint.")
            posterior.load_state_dict(snapshot["posterior"])
            opt_posterior.load_state_dict(snapshot["posterior_optimizer"])
            posterior_rng.set_state(snapshot["posterior_rng"])
        if adaptive_augmentation:
            layout_sources = ("layout-pretrained", ada_phase)
        if starting_phase in ("adaptive-augment", "adaptive-contiguous"):
            if not adaptive_augmentation or starting_phase != ada_phase:
                raise ValueError("Keep the adaptive augmentation policy and tensor layout when resuming.")
            ada_state = snapshot["ada_state"]
            augmentation_p, sign_sum, sign_count = ada_state["p"], ada_state["sign_sum"], ada_state["sign_count"]
            view_rng.set_state(ada_state["view_rng"])
        if starting_phase == "fixed-spread" and not fixed_batch_spread:
            raise ValueError("Keep the calibrated spread when extending this checkpoint.")
        if shape_probe is not None:
            geometry_phase = "spatial-geometry" if g.spatial_geometry else "geometry"
            layout_sources = ("layout-pretrained", geometry_phase)
        if face_balance_loss is not None:
            layout_sources = ("layout-pretrained", "face-balance")
        if starting_phase == "face-balance" and (
            snapshot["face_balance_key"] != face_balance_key or snapshot["face_balance_weight"] != face_balance_weight
        ):
            raise ValueError("Keep the same data, calibration and weight when resuming face-balance training.")
        if layout_encoder is not None and starting_phase not in layout_sources:
            raise ValueError("The checkpoint is incompatible with the selected layout arm.")
        if snapshot.get("layout_head") and snapshot["layout_head"] != layout_head:
            raise ValueError("Keep the same layout projection when extending that arm.")
        if starting_phase == "edge-rank" and snapshot["edge_rank_weight"] != edge_rank_weight:
            raise ValueError("Keep the same edge ranking weight when extending that arm.")
        if starting_phase in ("geometry", "spatial-geometry") and (
            shape_probe is None or snapshot["geometry_weight"] != geometry_weight
            or snapshot["geometry_label_hash"] != shape_hash or snapshot["geometry_probe_hash"] != probe_hash
        ):
            raise ValueError("Keep the same geometry labels, probe and loss weight when resuming.")
        if replay_from and starting_phase not in ("projected", "replay"):
            raise ValueError("Start replay from a projected checkpoint.")
        if starting_phase == "replay":
            if not replay_from or tuple(snapshot["replay_source_hashes"]) != replay_hashes:
                raise ValueError("Keep the same replay checkpoints in the same order when extending that arm.")
            replay_rng.set_state(snapshot["replay_rng"])
        if coarse_path_weight and starting_phase not in ("projected", "coarse-path"):
            raise ValueError("Start coarse path regularization from a projected checkpoint.")
        if starting_phase == "coarse-path":
            if not coarse_path_weight or snapshot["coarse_path_weight"] != coarse_path_weight:
                raise ValueError("Keep the same coarse path weight when extending that arm.")
            path_mean = snapshot["coarse_path_mean"]
            path_rng.set_state(snapshot["coarse_path_rng"])
        for kind, _, _ in head_configs:
            key = f"{kind}_discriminator"
            if key not in snapshot:
                continue
            if kind not in auxiliary_heads or snapshot[f"{kind}_weight"] != auxiliary_heads[kind][3]:
                raise ValueError(f"Keep the {kind} discriminator and loss weight when resuming its checkpoint.")
            head, optimizer, _, _ = auxiliary_heads[kind]
            head.load_state_dict(snapshot[key])
            optimizer.load_state_dict(snapshot[f"{kind}_optimizer"])
        if not adding_layers:
            g.load_state_dict(snapshot["generator"])
            ema.load_state_dict(snapshot["ema"])
        else:
            expected_missing = {f"{extension_name}.{key}" for key in extension_module.state_dict()}
            for model, key in ((g, "generator"), (ema, "ema")):
                missing, unexpected = model.load_state_dict(snapshot[key], strict=False)
                if set(missing) != expected_missing or unexpected:
                    raise ValueError(f"The checkpoint is incompatible with {extension_name}.")
        if extension_module is not None and not adding_layers:
            opt_g.add_param_group({"params": extension_module.parameters()})
        for obj, key in ((d, "discriminator"), (opt_g, "optimizer_g"), (opt_d, "optimizer_d")):
            obj.load_state_dict(snapshot[key])
        if adding_layers:
            opt_g.add_param_group({"params": extension_module.parameters()})
        name = "spread" if spread_weight else "mix" if mix_probability else "baseline"
        if g.rgb_skips is not None:
            name = "rgb-skip"
        if auxiliary_heads:
            name = next(reversed(auxiliary_heads))
        if diversity_weight:
            name = "diversity"
            diversity_reference = snapshot.get("diversity_reference")
            if diversity_reference is None:
                diversity_reference = calibrate_close_pairs(projected_encoder, data)
            margin, deficit = diversity_reference
            print(f"Training close-pair reference | margin {margin:.6f} | mean deficit {deficit:.6f}", flush=True)
        if decoder is not None:
            name = "reconstruction"
        if balanced_batches:
            name = "balanced"
        if layout_encoder is not None:
            name = f"layout-{layout_head}"
        if g.early_refinements is not None:
            name = "early-residual"
        if replay_from:
            replay = build_replay_pool(replay_from, device)
            name = "replay"
        if coarse_path_weight:
            name = "coarse-path"
        if edge_rank_weight:
            name = "edge-rank"
        if fixed_batch_spread:
            name = "fixed-spread"
            if starting_phase == name:
                d.fixed_spread = snapshot["fixed_batch_spread"]
            else:
                calibration_rng = torch.Generator().manual_seed(seed + 81000)
                draws = torch.randint(len(data), (32, batch), generator=calibration_rng)
                with torch.no_grad():
                    spreads = [
                        d.batch_spread(d.features(data[idx.to(device)].float().div_(127.5).sub_(1.)))
                        for idx in draws
                    ]
                    d.fixed_spread = torch.stack(spreads).mean().item()
            print(f"Fixed batch spread {d.fixed_spread:.6f}", flush=True)
        if shape_probe is not None:
            name = geometry_phase
        if transport_weight:
            name = "transport"
        if posterior_weight:
            name = "posterior"
        if adaptive_augmentation:
            name = ada_phase
        if face_balance_loss is not None:
            name = "face-balance"
        print(f"Continuing the {name} arm from step {snapshot['step']}", flush=True)
        phase(name, extension, snapshot["step"], seed + 1, state=snapshot)
    else:
        phase("warmup", warmup, 0, seed)
        if include_perceptual or research_arms:
            fork = [copy.deepcopy(obj.state_dict()) for obj in objects]
        phase("baseline", extension, warmup, seed + 1)
        if include_perceptual:
            for obj, state in zip(objects, fork):
                obj.load_state_dict(state)
            phase("perceptual", extension, warmup, seed + 1, feature_net(device))
        for name, options in (research_arms or {}).items():
            for obj, state in zip(objects, fork):
                obj.load_state_dict(copy.deepcopy(state))
            phase(name, extension, warmup, seed + 1, **options)
    log = pd.DataFrame(rows, columns=columns)
    log.to_csv(out / "losses.csv", index=False)
    return log
