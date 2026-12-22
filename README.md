# Anime Character Generation

**Deep Learning · Project 28 (6.4)** · Smarandache Andra-Maria · AIAC 1.B · University of Craiova

Can a one-pass, style-based GAN compete with iterative EDM diffusion when both see the same anime portraits for the same number of updates? This project builds the GAN from a 32 × 32 course baseline up to native 64 × 64, adds a pose-aware contour loss, and compares it with EDM at matched training exposure.

![Three selected portraits from the Matched Final GAN and three from EDM Diffusion, both at 37,500 updates](docs/images/matched-hero.png)

*Selected portraits from each 37.5k-update model. The [recorded random grid](output/edm-matched-gan/sample-grid.png) shows 24 unselected draws per model.*

## Submission materials

| Material | Link |
| --- | --- |
| Technical report (PDF) | [technical_report.pdf](output/pdf/technical_report.pdf) |
| Workshop presentation (PowerPoint, with speaker notes) | [anime_character_generation_v2.pptx](output/presentation/anime_character_generation_v2.pptx) |
| Executed walkthrough notebook | [View on nbviewer](https://nbviewer.org/github/AndraSmarandache/anime-character-generation-staged/blob/main/notebooks/project_walkthrough.ipynb) · [Open on GitHub](notebooks/project_walkthrough.ipynb) |
| Written project report | [REPORT.md](REPORT.md) |
| Frozen results of the matched comparison | [output/edm-matched-gan](output/edm-matched-gan) |

## Main results

Both models trained on the same 13,473 native 64 × 64 portraits, with batch size 64 and 37,500 updates (2.4 million real image draws each). Each was evaluated with 940 generated portraits against the same 940 held-out test portraits.

| Metric | Matched Final GAN | EDM Diffusion |
| --- | ---: | ---: |
| FID ↓ | 63.76 | **30.02** |
| KID ↓ | 0.03201 | **0.01108** |
| Coverage ↑ | 40.11% | **77.45%** |
| Feature-near pairs ↓ | 11.51% | **5.04%** |
| Measurable faces (automated audit, n = 160) | **160 / 160** | 158 / 160 |
| Median eye deviation ↓ | **0.00577** | 0.00863 |
| Network calls per portrait | **1** | 35 |

EDM covers more of the held-out distribution. The GAN draws a portrait in one forward pass and has the lower median eye deviation in the landmark audit. Each model was trained with one seed, so these are single-run results. [Metrics](output/edm-matched-gan/metrics.csv) · [Face audit](output/edm-matched-gan/face-metrics.csv) · [Protocol](output/edm-matched-gan/protocol.json)

## Project roadmap

1. **Data hygiene.** 21,551 files reduce to 17,029 unique images and 16,511 near-copy groups (dHash, at most 3 differing bits). Each group stays in a single split, so near-duplicates cannot leak into the test set.
2. **32 × 32 foundation.** A StyleGAN-inspired generator with a mapping network, a perceptual feature-matching loss (MMD² 0.0746 → 0.0651) and the truncation trick, explored in an interactive seed and ψ widget.
3. **Native 64 × 64 GAN.** A demodulated generator (FID 101.38 versus 309.63 for a residual DCGAN at 6,000 updates), a contrast diagnostic for the eye scorer, and a contour loss selected on validation (weight 1.9).
4. **Matched comparison.** The final GAN and EDM at equal training exposure, evaluated on distribution metrics and an automated face audit.

## Repository layout

| Location | Contents |
| --- | --- |
| [anime_faces/data](anime_faces/data) | Exact and near-copy grouping, native splits, portrait audit and landmark inputs |
| [anime_faces/models](anime_faces/models) | Style-based GAN, residual GAN, landmark probe and compact EDM |
| [anime_faces/training](anime_faces/training) | Course experiment, native continuations and diffusion training |
| [anime_faces/structure](anime_faces/structure) | Contrast normalization, pose-conditioned geometry and the contour loss |
| [anime_faces/inference](anime_faces/inference) | EMA loading, sampling and the latent / truncation explorer |
| [anime_faces/evaluation](anime_faces/evaluation) | Contrast diagnostic, blind evaluation and distribution quality |
| [report](report) | Figures and frozen measurements cited in the report |
| [output](output) | Report PDF, slides and the frozen matched-comparison results |
| [notebooks](notebooks) | The final walkthrough and the three earlier executed research notebooks |
| [docs](docs), [src](src), [scripts](scripts) | Earlier research stage: illustrated guides, modules and experiment scripts |

## Reproduce

The project uses Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m anime_faces --help
```

The data is the [Anime Faces v1 archive](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) from Kaggle. Data preparation, training and evaluation each have a command-line entry point:

```bash
python -m anime_faces prepare-data --help
python -m anime_faces audit-data --help
python -m anime_faces train-course --help
python -m anime_faces train-gan --help
python -m anime_faces evaluate --help
```

The native GAN run used batch 32, seed 261216, architecture `style-ada`, learning rates 0.00030 (generator) and 0.00025 (discriminator), R1 0.1 every 16 updates and initial augmentation 0.2. Continuations require `--from-baseline`. The contour continuation used `--structure-contours --anatomy-weight 1.9`.

Training data, checkpoints and run directories are not stored in Git. The code looks for them in the sibling directory `anime-character-generation-artifacts`, or in the directory named by `ANIME_FACE_ARTIFACTS`. With the matched GAN checkpoint in place, sampling runs on CPU:

```bash
python -m anime_faces sample-gan \
  "${ANIME_FACE_ARTIFACTS:-../anime-character-generation-artifacts}/runs/edm-matched-style-gan/anatomy/checkpoint-037500.pt" \
  --seeds 26121000 26121004 26121018 --out /tmp/anime-final-samples.png
```

The report, the slides and the executed notebooks can be read without these artifacts, because every figure and table is saved with its outputs.

## Earlier research stage

Before the final study, the project went through a broader exploration of 32 px and native 64 px training, evaluation, landmarks and diffusion. Those executed notebooks and illustrated guides remain in this repository:

- [01 Data inspection and preprocessing](notebooks/01_eda_and_preprocessing.ipynb), [02 StyleGAN baseline and extensions](notebooks/02_stylegan_baseline_and_extensions.ipynb) and [03 Evaluation and error analysis](notebooks/03_evaluation_and_error_analysis.ipynb)
- [Data audit and preprocessing guide](docs/eda-theory.md), [native 64 px experiments](docs/64px-research.md), [training study](docs/64px-training-study.md) and the [theory chapters](docs/theory/README.md)

Notebook 03 is large, so GitHub may not preview it. It opens on [nbviewer](https://nbviewer.org/github/AndraSmarandache/anime-character-generation-staged/blob/main/notebooks/03_evaluation_and_error_analysis.ipynb) or locally in JupyterLab. The `scripts` and `src` modules of this stage are documented in the theory chapters.

## Limitations and next steps

- Each model in the matched comparison was trained once. Repeating the runs with several seeds would give intervals for the model ranking.
- The face audit is automated. A blinded human rating would test whether the landmark measures match what people see.
- The next direction is to decouple head pose and facial geometry from pixel synthesis, so that pose and appearance can be varied independently at higher resolution.
