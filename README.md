# Anime Portrait Generation

A computer vision study of facial geometry and distribution coverage in style-based GANs and diffusion models.

This project investigates how to preserve plausible facial structure in generated anime portraits. It implements a StyleGAN-inspired generator, a pose-aware structural contour objective, and a compact EDM diffusion model. The two final models were trained from scratch at 64 × 64 with the same image bank and training exposure.

![Selected portraits from the matched GAN and EDM models](docs/images/matched-hero.png)

*Selected examples from the 37,500-update checkpoints. See the [complete display grid](output/edm-matched-gan/sample-grid.png) for the recorded random comparison.*

[Technical report (PDF)](output/pdf/technical_report.pdf) · [Visual walkthrough](https://nbviewer.org/github/AndraSmarandache/anime-character-generation-staged/blob/main/notebooks/project_walkthrough.ipynb) · [Presentation](output/presentation/anime_character_generation_v4.pptx) · [Source code](anime_faces)

## Research contributions

### 1. Diagnosing a photometric shortcut

An eye-pair scorer could identify a contrast-only edit even when the eyelid coordinates stayed fixed. On 512 held-out portraits, standardization moved contrast-only ranking from **95.0% to 50.0%**, while lid-warp ranking stayed around 93.6%. Local shading remained a limitation.

![Controlled eye-pair comparison before and after contrast normalization](report/figures/contrast-results.png)

[Diagnostic results](report/evidence/eye-transfer.csv) · [Eye scorer and audit](anime_faces/evaluation/eye_audit.py)

### 2. Integrating geometry into GAN training

The proposed contour objective uses a frozen reference portrait, pose-conditioned landmark ranges, a local warp and contrast-normalized luminance. It adds a structural term to the generator's adversarial loss and can reduce geometric deviations without imposing exact facial symmetry.

![Examples of a pose-aware GAN continuation, including limitations](report/figures/before-after-8.png)

Both continuations began from the same 24,000-update checkpoint and ran another 4,000 updates. Relative to the adversarial-only control, mean overall geometry excess decreased by **0.00431** across 310 paired measurable faces (95% bootstrap interval for the reduction: 0.00226 to 0.00640). FID also decreased in both sample banks. Coarse near-hash repetition increased, and human preference remains unmeasured.

[Contour objective](anime_faces/structure/contours.py) · [Paired geometry evidence](report/evidence/paired-geometry.json) · [Validation selection](report/evidence/selection.json)

### 3. Comparing GAN and diffusion under matched exposure

The final GAN and EDM each trained with **13,473 portraits**, batch size 64 and 37,500 updates with replacement, amounting to 2.4 million real image draws per model. The test reference and evaluation protocol were shared.

![All 24 recorded display draws from each final checkpoint](output/edm-matched-gan/sample-grid.png)

| Metric | Matched GAN | EDM |
| --- | ---: | ---: |
| FID ↓ | 63.76 | **30.02** |
| KID ↓ | 0.03201 | **0.01108** |
| Coverage ↑ | 40.11% | **77.45%** |
| Feature-near pairs ↓ | 11.51% | **5.04%** |
| dHash-near pairs ↓ | 0.428% | **0.000%** |
| Median overall geometry excess ↓ | 0.02189 | **0.02031** |
| Median eye excess ↓ | **0.00577** | 0.00863 |
| Forward passes per image | **1** | 35 |

Distribution metrics use 940 generated portraits per model and the same 940 held-out portraits. The landmark audit uses 160 positions per source, with 160 GAN and 158 EDM portraits measurable. EDM leads on distribution agreement and coverage. The GAN retains direct style control and lower measured eye excess. Each recipe was trained with one seed. Compute and training precision differ.

[Distribution metrics](output/edm-matched-gan/metrics.csv) · [Face metrics](output/edm-matched-gan/face-metrics.csv) · [Frozen protocol](output/edm-matched-gan/protocol.json)

## Experimental pipeline

1. **Data preparation.** Deduplicate 21,551 outer-folder files into 17,029 unique RGB images. Group perceptual near-copies using dHash, then assign 16,511 connected groups to splits. Apply native portrait screening.
2. **Course GAN.** Train a compact 32 × 32 style-based GAN and test perceptual matching (MMD² 0.0746 → 0.0651 at full style strength). Explore the latent space using seed and truncation controls.
3. **Native GAN.** Compare a residual DCGAN with demodulated synthesis. Diagnose the eye score and calibrate the contour objective on validation.
4. **Matched comparison.** Evaluate native GAN and EDM at equal image-draw exposure.

![Recorded activations from two GAN seeds](report/figures/synthesis-activations.png)

## Repository structure

| Location | Purpose |
| --- | --- |
| [anime_faces/data](anime_faces/data) | Duplicate-aware splits, portrait audit, landmark inputs |
| [anime_faces/models](anime_faces/models) | StyleGAN-inspired synthesis, residual GAN, EDM, landmark probe |
| [anime_faces/training](anime_faces/training) | GAN and diffusion training, matched continuations |
| [anime_faces/structure](anime_faces/structure) | Contrast normalization, pose-conditioned geometry, contour supervision |
| [anime_faces/inference](anime_faces/inference) | EMA loading, seed sampling and latent explorer |
| [anime_faces/evaluation](anime_faces/evaluation) | Face diagnostics and distribution metrics |
| [notebooks](notebooks) | Executed experiments and visual walkthrough |
| [report](report) | Selected figures and frozen measurements |

## Reproduce the experiments

Python 3.12 and pinned PyTorch dependencies are required. The course model can be trained on CPU for small runs. The recorded native training used Apple MPS.

```bash
git clone https://github.com/AndraSmarandache/anime-character-generation-staged.git
cd anime-character-generation-staged
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m anime_faces --help
```

Download the [Anime Faces v1 archive](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) and set its path before recreating the course splits and training runs.

```bash
python -m anime_faces prepare-data --archive /path/to/anime-faces-v1.zip \
  --prepared reproduction/prepared32 --native reproduction/prepared64
python -m anime_faces train-course --train reproduction/prepared32/train.npy \
  --out reproduction/course --batch 32 --seed 28
```

The native calibration and matched evaluation depend on the pinned artifact directory. Set `ANIME_FACE_ARTIFACTS` to a copy containing the screened native arrays, archived detector and landmark records, and model checkpoints. The public source, notebook outputs, run protocol and frozen metrics remain accessible without those assets. See the [technical report appendix](output/pdf/technical_report.pdf) for precise hyperparameters and [reproduction details](report/reproduction.md) for native training and evaluation commands.

```bash
python -m anime_faces sample-gan \
  "$ANIME_FACE_ARTIFACTS/runs/edm-matched-style-gan/anatomy/checkpoint-037500.pt" \
  --seeds 26121000 26121004 26121018 --out /tmp/anime-final-samples.png
```

## Notebook walkthroughs

- [Data inspection and preprocessing](notebooks/01_eda_and_preprocessing.ipynb)
- [StyleGAN baseline and extensions](notebooks/02_stylegan_baseline_and_extensions.ipynb)
- [Evaluation and error analysis](https://nbviewer.org/github/AndraSmarandache/anime-character-generation-staged/blob/main/notebooks/03_evaluation_and_error_analysis.ipynb)
- [Final visual walkthrough](notebooks/project_walkthrough.ipynb)

<details>
<summary>Earlier research experiments and theory</summary>

The earlier experiments explored pose conditioning, local discriminators, diffusion guidance, transfer and refinement. Their supporting material is preserved in the [research study](docs/64px-research.md), [training study](docs/64px-training-study.md), [theory chapters](docs/theory/README.md), [scripts](scripts) and [historical modules](src).

</details>

## Limitations and future work

The controlled fork demonstrates a geometry gain on the studied anime dataset. Its coarse repetition trade-off, sensitivity to local shadows and reliance on one training seed require further investigation. Independent runs, blinded human ratings and experiments on other portrait datasets are needed to measure generalization. A separate direction is to decouple pose and facial landmarks from pixel synthesis to allow independent appearance and geometry controls.

**Author:** Smarandache Andra-Maria, University of Craiova. Deep Learning Project 28, AIAC 1.B.

[StyleGAN](https://arxiv.org/abs/1812.04948) · [StyleGAN2](https://arxiv.org/abs/1912.04958) · [Perceptual losses](https://arxiv.org/abs/1603.08155) · [EDM](https://arxiv.org/abs/2206.00364) · [Dataset](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1)
