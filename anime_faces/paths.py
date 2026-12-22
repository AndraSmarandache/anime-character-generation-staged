
"""Paths for local research assets and common runtime utilities."""

from hashlib import file_digest
from os import environ
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path(environ.get(
    "ANIME_FACE_ARTIFACTS", REPOSITORY.parent / "anime-character-generation-artifacts"
)).expanduser().resolve()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def available_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
