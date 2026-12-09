# Anime Character Generation

Project 28, AIAC 1.B. Smarandache Andra-Maria.

This project studies a compact style-based GAN for anime portrait generation. It compares a 32 × 32 adversarial baseline with a perceptual extension, then follows native 64 × 64 experiments in training, evaluation, face structure and diffusion. The executed notebooks preserve the measured outputs and the illustrated guides describe the study.

- [Data audit and preprocessing](docs/eda-theory.md) explains the dataset, pixel measurements, resize and grouped splits.
- [Native 64 px experiments](docs/64px-research.md) and [training study](docs/64px-training-study.md) document model changes and measured comparisons.
- [Theory chapters](docs/theory/README.md) cover the model components, experiment design, landmarks, diffusion and transfer.

## Reproduce the notebooks

Use Python 3.12 and create the environment from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

| Notebook | Runtime | Inputs and outputs |
| --- | --- | --- |
| [01 Data inspection and preprocessing](notebooks/01_eda_and_preprocessing.ipynb) | CPU | Verifies the pinned Kaggle archive and prepares identical split assignments at 32 × 32 and 64 × 64. |
| [02 StyleGAN baseline and extensions](notebooks/02_stylegan_baseline_and_extensions.ipynb) | CPU for inference, GPU for training | Opens the compact checkpoints and training log, shows generated examples and provides latent exploration. |
| [03 Evaluation and error analysis](notebooks/03_evaluation_and_error_analysis.ipynb) | T4 GPU recommended in Colab | Runs the 32 px evaluation and reads the archived 64 px research outputs. |

Notebook 01 caches the [Anime Faces v1 archive](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) in `data/raw/` and checks its SHA-256. It writes prepared arrays to `data/prepared/` and `data/prepared64/`. The saved notebook results can be inspected without downloading the archive.

To re-execute notebooks 02 and 03 with the archived compact models, place the six checkpoint files and `models/losses.csv` in `models/` at the paths used in the notebooks. The corresponding local archive is `anime-faces-local-models.zip`, SHA-256 `4a72537ed3bc02bfdbec119481ec668f7ec708daa79c9b10c2a83967a4e770be`. The original 32 px run can also be regenerated using the training option in notebook 02. Torch and torchvision are pinned as a pair. The feature extractors obtain their official torchvision weights on first use.

The optional native diffusion demo expects the separate `native64-edm-model.zip` at the path shown in notebook 02. Its SHA-256 is `dd59636cc99408b9db0c280883a9fcd666153f96c5ee7c70579c88b8d2f0cecf`. Other research reruns may require third-party models and local checkpoints identified in the corresponding theory chapter. The saved outputs let you inspect those results directly.

## Colab

Use `python -m scripts.make_colab_bundle` to package the source, dependencies and archived results. Upload the bundle to a private Colab session, extract it under `/content` and install the included `requirements.txt`. Add the optional model inputs to the corresponding paths before running their notebook cells. The `--source-only` flag packages the files required for a fresh training run and leaves out archived results.

## Evidence

Figures and tables under `docs/` accompany the technical descriptions. The individual experiments document their sample counts and limits.
