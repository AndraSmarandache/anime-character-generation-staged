# Reproduction guide

This document identifies the recorded experimental inputs and commands. The public notebooks retain the executed evidence. Raw dataset images, intermediate caches and checkpoint weights are held in the local artifact directory.

## Environment

Use Python 3.12 and install the pinned `requirements.txt`. Set `ANIME_FACE_ARTIFACTS` to an external artifact directory containing the following paths. The source package finds this location through `anime_faces.paths`.

| Path under artifact root | Purpose |
| --- | --- |
| `data/raw/anime-faces-v1.zip` | Original public archive |
| `data/prepared/manifest.csv` | Original image identity and split membership |
| `data/prepared64/landmarks-source.npz` | Pinned landmark coordinates |
| `data/prepared64/{train,val,test}.npy` | Native RGB arrays |
| `runs/clean-gan-anatomy/test.npy` | Approved test reference |
| `runs/clean-gan-anatomy/validation-calibration.npz` | Frozen face-audit calibration |
| `runs/edm-matched-style-gan/{train.npy,dataset-audit.csv}` | Matched training bank and audit |
| `runs/edm-matched-style-gan/anatomy/checkpoint-037500.pt` | Matched GAN checkpoint |
| `outputs/resolution64/study/diffusion-edm-base64-seed31/ema-037500.pt` | Matched EDM checkpoint |
| `runs/edm-matched-style-gan/edm-reference.npz` | Archived EDM draw bank |
| `runs/direct-anatomy64/`, `runs/anatomy64/` | Frozen landmark probe and screening files |
| `outputs/resolution64/study/landmark-detector-external/` | Pinned face detector and dependencies |

The original source dataset is [Anime Faces v1](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1). See [the report](../REPORT.md) for the grouping and screening protocol. The frozen [matched evaluation protocol](../output/edm-matched-gan/protocol.json) records exact input and checkpoint hashes, test indices, sample positions and seeds. Archived detector caches and weights are required for an exact end-to-end rerun.

## Course GAN

Run the preparation and course training steps in the [README](../README.md) using the supplied Kaggle archive. Both course branches share 8,000 updates and continue for 2,000 more, with batch size 32 and seed 28.

## Matched native training

For a fresh GAN run with the recorded training bank, copy the exact bank and audit ledger to a new directory. The contour objective also reads the pinned landmark probe and the prepared source annotations.

```bash
export ANIME_FACE_ARTIFACTS=/path/to/anime-character-generation-artifacts
matched="$ANIME_FACE_ARTIFACTS/runs/edm-matched-style-gan"
fresh=reproduction/native-gan
mkdir -p "$fresh"
cp "$matched/train.npy" "$matched/dataset-audit.csv" "$fresh/"
python -m anime_faces train-gan --out "$fresh" --arm baseline \
  --architecture style-ada --sample-with-replacement --batch 64 \
  --seed 261216 --device mps --lr-g 0.00030 --lr-d 0.00025 \
  --r1 0.1 --r1-interval 16 --augment 0.2 --snapshot 2000 --steps 33500
python -m anime_faces train-gan --out "$fresh" --arm anatomy \
  --architecture style-ada --sample-with-replacement --batch 64 \
  --seed 261216 --device mps --lr-g 0.00030 --lr-d 0.00025 \
  --r1 0.1 --r1-interval 16 --augment 0.2 --snapshot 2000 --steps 4000 \
  --from-baseline "$fresh/baseline/checkpoint-033500.pt" \
  --structure-contours --anatomy-weight 1.9
```

The EDM training used the pinned landmark-screened images, batch 64, seed 31, base width 64, BF16, learning rate 0.0002, warmup 1,000, dropout 0.1 and EMA half-life cap 250,000 draws. The original run continued beyond the selected 37,500-update checkpoint.

```bash
python -m anime_faces train-edm --out reproduction/native-edm \
  --device mps --precision bf16 --batch 64 --seed 31 --base 64 \
  --steps 40000 --lr 0.0002 --warmup 1000 --dropout 0.1 \
  --ema-halflife-kimg 250 --ema-rampup 0.05 --interval 2500
```

## Matched evaluation

Use the archived checkpoint paths listed above to repeat the recorded protocol. The evaluator writes a new output directory and checks the matched checkpoint configuration and training-bank hash before sampling. The existing recorded EDM bank can be used directly, or regenerated from the original checkpoint at seed 41, with 940 draws and 18 solver intervals.

```bash
python -m anime_faces sample-edm \
  "$ANIME_FACE_ARTIFACTS/outputs/resolution64/study/diffusion-edm-base64-seed31/ema-037500.pt" \
  --out reproduction/edm-draws --seed 41 --count 940 --steps 18 --device mps

python -m scripts.evaluate_matched_gan_edm \
  --edm-bank reproduction/edm-draws/portraits.npz \
  --out reproduction/matched-evaluation --device mps
```

See the [original metric tables](../output/edm-matched-gan/) for recorded values. Exact model retraining requires the archived screening records and weights. Minor numeric differences may occur on a different execution backend.

The archived-input evaluator was rerun on Apple MPS. Its distribution metrics, face-audit metrics and protocol agree with the published records.
