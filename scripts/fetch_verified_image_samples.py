"""Acquire the two pinned, SHA-256-verified PlantVillage sample images for local testing.

Never downloads the full PlantVillage dataset and never commits raw images to Git.
Destination ``data/plant_disease/verified_samples/`` is ignored by ``.gitignore``.

Usage (Linux / macOS / Windows):
    python scripts/fetch_verified_image_samples.py
    python scripts/fetch_verified_image_samples.py --output-dir <custom_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.backend.image_fixtures import (  # noqa: E402
    DEFAULT_VERIFIED_CACHE_DIR,
    PINNED_DATASET_REVISION,
    PINNED_GITHUB_REPO,
    load_pinned_sample_specs,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_bytes_verified_tls(url: str) -> bytes:
    """Download via GitHub API with verified TLS (stdlib urllib, with curl fallback)."""
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github.raw",
            "User-Agent": "ecovision-verified-sample-fetcher/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} fetching {url}")
            return resp.read()
    except Exception as urllib_exc:
        # Some minimal Linux containers lack CA wiring in Python while system curl succeeds.
        curl = shutil.which("curl")
        if not curl:
            raise urllib_exc
        proc = subprocess.run(
            [
                curl,
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "30",
                "-H",
                "Accept: application/vnd.github.raw",
                "-H",
                "User-Agent: ecovision-verified-sample-fetcher/1.0",
                url,
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Download failed via urllib ({urllib_exc}) and curl ({err})"
            ) from urllib_exc
        return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_VERIFIED_CACHE_DIR,
        help="Destination directory (default: data/plant_disease/verified_samples).",
    )
    args = parser.parse_args(argv)
    output_dir: Path = args.output_dir.resolve()
    specs = load_pinned_sample_specs()

    for spec in specs:
        dest = output_dir / Path(*spec.relative_path.split("/"))
        if dest.is_file():
            existing_sha = _sha256_bytes(dest.read_bytes())
            if existing_sha == spec.expected_sha256:
                print(f"OK (cached): {spec.sample_id} -> {dest} (sha256={existing_sha})")
                continue
            print(f"REFRESH (hash mismatch): {dest}", file=sys.stderr)

        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in f"raw/color/{spec.relative_path}".split("/"))
        url = (
            f"https://api.github.com/repos/{PINNED_GITHUB_REPO}/contents/{encoded_path}"
            f"?ref={PINNED_DATASET_REVISION}"
        )
        print(f"Fetching {spec.sample_id} from pinned revision {PINNED_DATASET_REVISION}...")
        data = _download_bytes_verified_tls(url)
        actual_sha = _sha256_bytes(data)
        if actual_sha != spec.expected_sha256:
            raise ValueError(
                f"Downloaded {spec.sample_id} failed SHA-256 verification: "
                f"expected {spec.expected_sha256}, got {actual_sha}"
            )
        if spec.expected_size_bytes is not None and len(data) != spec.expected_size_bytes:
            raise ValueError(
                f"Downloaded {spec.sample_id} failed byte-size verification: "
                f"expected {spec.expected_size_bytes}, got {len(data)}"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        print(f"SAVED & VERIFIED: {spec.sample_id} -> {dest} ({len(data)} B, sha256={actual_sha})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
