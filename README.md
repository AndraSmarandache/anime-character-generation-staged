# Anime Character Generation

Project 28, AIAC 1.B. Smarandache Andra-Maria.

The planned experiment uses a StyleGAN-inspired model with the Anime Face Dataset.

## Folders

| Path | Use |
| --- | --- |
| `src/` | Python source. |
| `notebooks/` | Experiments and saved notebook outputs. |
| `reports/` | Written results and figures. |
| `presentation/` | Slides and presentation assets. |

## Set up Python on macOS

Use Python 3.11 or newer. This project was set up with Python 3.12. Run these commands from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `python3 --version` shows the macOS Python 3.9, use a newer interpreter. With `uv` installed, replace the first command with `uv venv --python 3.12 --seed .venv`.
