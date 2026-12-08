"""Build a local, allowlisted archive for manual Colab uploads."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

SOURCES = (
    "src/face_data.py", "src/stylegan.py", "src/training.py", "src/evaluation.py", "src/gan_features.py",
    "src/landmarks.py", "src/face_balance.py", "src/stylegan_reference.py", "src/diffusion.py",
    "src/diffusion_checkpoints.py", "src/diffusion_guidance.py", "src/diffusion_adversary.py",
    "src/portrait_grid.py", "src/portrait_review.py", "src/unet_heatmaps.py", "src/eye_pair_judge.py",
    "src/haar.py", "src/landmark_prior.py", "src/face_edges.py", "src/portrait_components.py",
    "src/portrait_line_repair.py", "src/twdne3_readout.py",
)
WEIGHTS = (
    "models/baseline.pt", "models/perceptual.pt",
    "models/native64_baseline.pt", "models/native64_selected.pt", "models/native64_control.pt",
    "models/native64_reconstruction.pt", "models/losses.csv",
)
DOC_ASSETS = {".md", ".csv", ".json", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".txt"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="bundle Python files for a fresh Colab training run")
    args = parser.parse_args()
    files = [ROOT / name for name in SOURCES]
    files.append(ROOT / "requirements.txt")
    files += sorted((ROOT / "scripts").glob("*.py"))
    if not args.source_only:
        files.append(ROOT / "README.md")
        files += [ROOT / name for name in WEIGHTS if (ROOT / name).is_file()]
        files += sorted((ROOT / "notebooks").glob("0[123]_*.ipynb"))
        files += sorted(p for p in (ROOT / "docs").rglob("*") if p.is_file() and p.suffix in DOC_ASSETS)
    missing = [str(path.relative_to(ROOT)) for path in files if not path.is_file()]
    if missing:
        raise SystemExit("Missing input(s): " + ", ".join(missing))
    out = ROOT / "outputs" / ("anime-colab-source.zip" if args.source_only else "anime-colab.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp) / out.name
        with ZipFile(draft, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT))
        draft.replace(out)
    print(f"Created {out.name} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
