"""Reproduce the fixed 940-draw GAN and EDM comparison using archived inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_fid.inception import InceptionV3

from anime_faces.evaluation.distribution import fid, inception_features, manifold_metrics, repetition_metrics
from anime_faces.evaluation.features import polynomial_mmd
from anime_faces.inference.gan_checkpoints import checkpoint_model
from anime_faces.models.native_gan import METRIC_SEEDS, draw
from anime_faces.paths import ARTIFACT_ROOT, digest
from anime_faces.visuals.grids import labelled_rows

def verify_archive_split(reference):
    prepared = ARTIFACT_ROOT / 'data/prepared64'
    expected_test = np.load(prepared / 'test.npy', mmap_mode='r', allow_pickle=False)
    expected_train = np.load(prepared / 'train.npy', mmap_mode='r', allow_pickle=False)
    full_test = {image.tobytes() for image in expected_test}
    common_train = sum(image.tobytes() in full_test for image in expected_train)
    assert all(image.tobytes() in full_test for image in reference)
    assert common_train == 0
    return {'native_test_images': len(expected_test), 'native_train_images': len(expected_train),
            'approved_test_images': len(reference), 'native_train_test_exact_pixel_overlap': common_train}


def measure_faces(images, indices, run, device):
    from anime_faces.evaluation.scoring import face_extract, score_batch
    chosen = images[indices]
    with np.load(run / 'validation-calibration.npz', allow_pickle=False) as archive:
        calibration = (*(torch.from_numpy(archive[k]) for k in ('edges', 'face', 'eyes')), archive['clarity'])
    scores = score_batch(chosen, face_extract(chosen, device), calibration)
    usable = scores.loc[scores.usable]
    return {'n': len(indices), 'strong_single_face': int(scores.single_face.sum()),
            'landmark_measurable': len(usable),
            'median_geometry_excess': usable.geometry_excess.median(),
            'median_eye_excess': usable.eye_excess.median(),
            'median_eye_width_excess': usable.eye_width_excess.median(),
            'median_eye_aperture_excess': usable.eye_aperture_excess.median()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for evaluation results")
    parser.add_argument("--edm-bank", type=Path, default=ARTIFACT_ROOT / "runs/edm-matched-style-gan/edm-reference.npz")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    work = ARTIFACT_ROOT / "runs/edm-matched-style-gan"
    run = ARTIFACT_ROOT / "runs/clean-gan-anatomy"
    gan_path = work / "anatomy/checkpoint-037500.pt"
    edm_path = ARTIFACT_ROOT / "outputs/resolution64/study/diffusion-edm-base64-seed31/ema-037500.pt"
    output = args.out
    n = 940
    device = args.device
    torch.set_num_threads(4)
    reference = np.load(run / "test.npy", mmap_mode="r", allow_pickle=False)
    indices = np.random.default_rng(4110).permutation(len(reference))[:n]
    real = reference[indices]

    face_indices = np.random.default_rng(26120255).choice(n, 160, replace=False)
    with np.load(args.edm_bank, allow_pickle=False) as archive:
        edm = archive['images']
        assert archive['checkpoint_step'].item() == 37500 and archive['heun_steps'].item() == 18
        assert archive['seed'].item() == 41 and archive['guide_step'].item() == -1
        assert archive['guidance'].item() == 1 and archive['churn'].item() == 0
        edm_training = json.loads(archive['training_setup'].item())

    model, state = checkpoint_model(gan_path, device)
    assert state['step'] == 37500 and state['start'] == 33500
    assert state['run']['arm'] == 'anatomy' and state['run']['weight'] == 1.9
    assert state['config']['batch'] == 64 and state['config']['n'] == 13473
    assert state['config']['sample_with_replacement'] and state['history'][-1]['images_seen'] == 2400000
    assert state['config']['train_sha256'] == digest(work / 'train.npy')
    gan = draw(model, METRIC_SEEDS[:n], device)
    del model, state
    if device == "mps":
        torch.mps.empty_cache()
    assert gan.shape == edm.shape == real.shape == (n, 64, 64, 3)
    assert gan.dtype == edm.dtype == real.dtype == np.uint8
    inception = InceptionV3([3]).eval().to(device)
    banks = {'GAN': gan, 'EDM': edm}
    features = {'GAN': inception_features(inception, gan, device),
                'EDM': inception_features(inception, edm, device)}
    real_features = inception_features(inception, real, device)
    print('Encoded both sets of draws and the shared test set with the same Inception model.', flush=True)
    del inception
    if device == "mps":
        torch.mps.empty_cache()

    repeat = repetition_metrics(real_features, banks, features).set_index('setting')
    rows = []
    for model, embedding in features.items():
        precision, recall, density, coverage = manifold_metrics(real_features, embedding)
        pairs = repeat.loc[model]
        block_kids = [polynomial_mmd(real_features[s:s+188], embedding[s:s+188]) for s in range(0, n, 188)]
        rows.append({'model': model, 'n': n, 'FID_pool3': fid(real_features, embedding),
                     'KID': polynomial_mmd(real_features, embedding), 'coverage_k3': coverage,
                     'precision_k3': precision, 'recall_k3': recall, 'density_k3': density,
                     'exact_duplicate_images': int(pairs.exact_duplicates),
                     'feature_near_pair_fraction': pairs.close_by_features/pairs.pairs,
                     'dhash_near_pair_fraction': pairs.close_by_hash/pairs.pairs,
                     'close_by_both_pair_fraction': pairs.close_by_both/pairs.pairs,
                     'real_cosine_threshold': pairs.feature_threshold,
                     **{f'block_KID_{i}': k for i, k in enumerate(block_kids, 1)}})
    metrics = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output / 'metrics.csv', index=False)
    print(metrics.to_string(index=False), flush=True)
    selected = np.random.default_rng(1408).choice(n, 24, replace=False)
    labelled_rows([(label if offset == 0 else '', images[selected[offset:offset+8]])
                   for label, images in banks.items() for offset in (0, 8, 16)],
                  output / 'sample-grid.png', scale=2, label_width=125)
    provenance = {'n': n, 'resolution': 64, 'test_set': 'Approved native test split',
                  'test_sampling_seed': 4110, 'test_sha256': digest(run / 'test.npy'),
                  'test_row_indices': indices.tolist(), 'gan_draw_seeds': [METRIC_SEEDS[0], METRIC_SEEDS[n-1]],
                  'edm_draw_seed': 41, 'edm_heun_steps': 18,
                  'gan_checkpoint': str(gan_path.relative_to(ARTIFACT_ROOT)), 'gan_sha256': digest(gan_path),
                  'edm_checkpoint': str(edm_path.relative_to(ARTIFACT_ROOT)), 'edm_sha256': digest(edm_path),
                  'gan_train_images': 13473, 'gan_train_sha256': digest(work / 'train.npy'),
                  'gan_batch': 64, 'gan_training_updates': 37500, 'gan_real_draws': 2400000, 'edm_train_images': edm_training['train_images'],
                  'display_row_indices': selected.tolist(), 'face_sample_indices': face_indices.tolist(),
                  'face_calibration_sha256': digest(run / 'validation-calibration.npz'),
                  'split_check': verify_archive_split(reference)}
    (output / 'protocol.json').write_text(json.dumps(provenance, indent=2) + '\n')
    face = {key: measure_faces(images, face_indices, run, device) for key, images in {'Test': real, **banks}.items()}
    (output / 'face-metrics.csv').write_text(pd.DataFrame.from_dict(face, orient='index').rename_axis('model').to_csv())
    print('Face checks:', face, flush=True)



if __name__ == "__main__":
    main()
