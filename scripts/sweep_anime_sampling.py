"""Compare full and coarse-only style truncation for a trained 64 px generator."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_anime_research import draw_grids, manifold_metrics, real_auc, review_repetition
from src.portrait_review import draw_blind_grid
from src.evaluation import embed, inception_encoder, score_embeddings
from src.stylegan import Discriminator, Generator, device_name, normal, uint8_images


@torch.inference_mode()
def compare_sampling(root, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["resolution"] != 64 or state["generator_kind"] != "filtered-demod":
        raise ValueError("The sweep uses the 64 px filtered-demod generator.")
    device = device_name()
    generator = Generator(resolution=64, kind=state["generator_kind"]).to(device).eval()
    generator.load_state_dict(state["ema"])
    discriminator = Discriminator(resolution=64, fixed_spread=state.get("fixed_batch_spread")).to(device).eval()
    discriminator.load_state_dict(state["discriminator"])

    count = 512
    draw = np.random.default_rng(173)
    validation = np.load(root / "data/prepared64/val.npy", mmap_mode="r")
    reference = validation[draw.choice(len(validation), count, replace=False)]
    pixels = torch.from_numpy(reference).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.)
    reference_logits = torch.cat([discriminator(batch) for batch in pixels.split(32)]).cpu().numpy()

    centre = generator.mapping(normal((2048, generator.latent), 828, device)).mean(dim=0)
    latents = normal((count, generator.latent), 1028, device)
    styles = [generator.mapping(batch) for batch in latents.split(32)]
    encoder = inception_encoder(device)
    real_features = embed(encoder, reference, device)
    embeddings = {"test": real_features}
    settings = (("ψ = 1.00", 1., len(generator.layers)), ("Full ψ = 0.90", .90, len(generator.layers)),
                ("Full ψ = 0.75", .75, len(generator.layers)), ("Coarse ψ = 0.90", .90, 6),
                ("Coarse ψ = 0.75", .75, 6))
    samples, neighbourhoods, scores = {}, {}, []
    for label, psi, cutoff in settings:
        batches = []
        for style in styles:
            early = centre.lerp(style, psi) if psi != 1 else style
            batches.append(generator.synthesize(early, alternate=style, cutoff=cutoff))
        samples[label] = np.concatenate([uint8_images(batch) for batch in batches])
        embeddings[label] = embed(encoder, samples[label], device)
        neighbourhoods[label] = manifold_metrics(real_features, embeddings[label])
        logits = torch.cat([discriminator(batch) for batch in batches]).cpu().numpy()
        scores.append({"setting": label, "real_positive": (reference_logits > 0).mean(),
                       "ema_positive": (logits > 0).mean(), "auc": real_auc(reference_logits, logits)})
        print(f"Evaluated {label}", flush=True)

    out = root / "outputs/resolution64/study" / f"seed{state['seed']}-{checkpoint.stem}-truncation"
    out.mkdir(parents=True, exist_ok=True)
    metrics, blocks = score_embeddings(embeddings)
    columns = ["precision_k3", "recall_k3", "density_k3", "coverage_k3"]
    metrics[columns] = [neighbourhoods[label] for label in metrics.setting]
    metrics.rename(columns={"MMD2": "MMD2_to_validation"}).to_csv(out / "metrics.csv", index=False)
    blocks.to_csv(out / "blocks.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "discriminator.csv", index=False)
    draw_grids(out / "fixed-latents.png", samples, {}, detail="First eight of 512 fixed inputs · identical EMA weights")
    draw_blind_grid(out, reference, samples, count=16, seed=39218)
    review_repetition(out, reference, samples, {"Real validation": real_features, **embeddings})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    compare_sampling(Path(__file__).resolve().parents[1], args.checkpoint)


if __name__ == "__main__":
    main()
