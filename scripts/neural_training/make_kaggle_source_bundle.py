"""Build the minimal portable training-source bundle for Kaggle (CP05B Part B).

Copies an allowlist of source files from this checkout into an output
directory (preserving repository-relative paths) plus a
``bundle_manifest.json`` recording the source git revision and the SHA-256
and size of every bundled file. The bundle deliberately excludes legacy
model binaries, raw datasets, credentials, ``.git`` history and unrelated
development evidence. Upload the bundle directory (or the optional zip) as a
*private* Kaggle dataset input; ``notebooks/05_kaggle_neural_training.ipynb``
verifies it before doing anything else.

    python scripts/neural_training/make_kaggle_source_bundle.py --output-dir ../a6_kaggle_bundle
    python scripts/neural_training/make_kaggle_source_bundle.py --output-dir ../a6_kaggle_bundle --archive ../a6_kaggle_bundle.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = "bundle_manifest.json"
SCHEMA_VERSION = "1.0"

# The exact training closure: CP01 model package, CP02 knowledge package
# (select_policy depends on it), the training/policy/download scripts, and
# the three committed metadata inputs the pipeline verifies against.
INCLUDE_DIRS = (
    "src/neural_knowledge/model",
    "src/neural_knowledge/knowledge",
    "scripts/neural_training",
)
INCLUDE_FILES = (
    "src/__init__.py",
    "scripts/neural_knowledge/select_policy.py",
    "scripts/download_plant_disease.py",
    "data/plant_disease/manifest.json",
    "results/images/split_manifest.csv",
    "models/images/metadata.json",
    "requirements.txt",
    "requirements-neural.txt",
    "constraints.txt",
)
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".joblib", ".pkl", ".onnx", ".env"}
FORBIDDEN_NAMES = {".git", ".env", "credentials.json"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def collect_files() -> list[Path]:
    """Repository-relative files in the bundle allowlist, sorted."""
    files: list[Path] = []
    for relative in INCLUDE_DIRS:
        directory = REPO_ROOT / relative
        files.extend(
            path
            for path in sorted(directory.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    files.extend(REPO_ROOT / relative for relative in INCLUDE_FILES)
    missing = [path.relative_to(REPO_ROOT).as_posix() for path in files if not path.is_file()]
    if missing:
        raise SystemExit(f"Bundle allowlist is missing files: {', '.join(missing)}")
    forbidden = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in files
        if path.suffix in FORBIDDEN_SUFFIXES or path.name in FORBIDDEN_NAMES
    ]
    if forbidden:
        raise SystemExit(f"Refusing to bundle forbidden files: {', '.join(forbidden)}")
    return sorted(files, key=lambda p: p.relative_to(REPO_ROOT).as_posix())


def build_bundle(output_dir: Path, *, source_revision: str, allow_dirty: bool) -> dict:
    output_dir = Path(output_dir)
    if output_dir.resolve() == REPO_ROOT or REPO_ROOT in output_dir.resolve().parents:
        raise SystemExit("Output directory must be outside the repository checkout.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_dir}")
    dirty = bool(_git("status", "--porcelain"))
    if dirty and not allow_dirty:
        raise SystemExit(
            "Working tree is dirty; commit first or pass --allow-dirty "
            "(the manifest records working_tree_dirty either way)."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for source in collect_files():
        relative = source.relative_to(REPO_ROOT)
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        entries.append(
            {
                "path": relative.as_posix(),
                "sha256": _sha256(source),
                "size_bytes": source.stat().st_size,
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_revision": source_revision,
        "working_tree_dirty": dirty,
        "files": entries,
        "file_count": len(entries),
        "total_bytes": sum(entry["size_bytes"] for entry in entries),
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def write_archive(output_dir: Path, archive: Path) -> Path:
    archive = Path(archive)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output_dir).as_posix())
    return archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="empty directory to populate")
    parser.add_argument("--source-revision", help="default: git HEAD of this checkout")
    parser.add_argument("--archive", type=Path, help="also write a zip archive of the bundle here")
    parser.add_argument("--allow-dirty", action="store_true", help="bundle a dirty working tree (recorded)")
    args = parser.parse_args(argv)

    try:
        revision = args.source_revision or _git("rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit("Cannot determine the source revision from git; pass --source-revision.") from exc
    manifest = build_bundle(args.output_dir, source_revision=revision, allow_dirty=args.allow_dirty)
    print(f"bundle: {args.output_dir} ({manifest['file_count']} files, revision {revision})")
    print(f"manifest sha256: {_sha256(args.output_dir / MANIFEST_NAME)}")
    if args.archive:
        archive = write_archive(args.output_dir, args.archive)
        print(f"archive: {archive} sha256: {_sha256(archive)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
