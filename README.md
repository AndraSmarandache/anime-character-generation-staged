# Anime Character Generation

Project 28, AIAC 1.B. Smarandache Andra-Maria.

## Stage 1. Dataset audit

This stage checks what is inside Anime Faces v1 and prepares consistent train, validation and test inputs. The [executed notebook](notebooks/01_eda_and_preprocessing.ipynb) contains the measured outputs. The [illustrated guide](docs/eda-theory.md) explains the pixels, blur score, duplicate detection and split.

| Check | Result |
| --- | ---: |
| Decoded outer PNGs | 21,551 |
| Failed decodes | 0 |
| Distinct RGB images | 17,029 |
| Train / validation / test portraits | 13,647 / 1,697 / 1,685 |

## Run the notebook

Use Python 3.12 and a CPU. Run these commands from the repository root, then open notebook 01 and select the project kernel.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

The notebook checks the SHA-256 of the versioned Kaggle download. Allow about 462 MB for the archive, plus space for the prepared arrays. It writes the audit and arrays to `data/prepared/` and the native arrays to `data/prepared64/`. Both folders are local outputs. The historical 32 px inputs and the native 64 px inputs use the same split assignments. [Dataset source](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1)

### Colab

Choose **Python 3 with CPU**. Upload notebook 01 and a ZIP named `anime-eda-source.zip` with `src/face_data.py` and `requirements.txt` at its root. Upload the ZIP to `/content`, then run these lines in a Colab cell before running the notebook.

```python
!unzip -o /content/anime-eda-source.zip -d /content
%pip install -r /content/requirements.txt
```

Run the notebook from `/content`. The saved notebook outputs can be read without downloading the archive.
