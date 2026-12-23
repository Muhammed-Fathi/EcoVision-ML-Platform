"""Download and verify the official torchvision ImageNet weights (training only).

    python scripts/neural_training/fetch_pretrained_weights.py [--weights-dir DIR] [--verify-only]

Exit code 2 means BLOCKED: the files could not be obtained or verified. Nothing
is substituted; download them manually from the printed official URLs into
the weights directory and rerun with --verify-only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights-dir", type=Path, default=_common.DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    from src.neural_knowledge.model.weights import (
        LICENSE_NOTE,
        PRETRAINED_SOURCES,
        WeightsUnavailableError,
        download_weights,
        verify_weight_bytes,
    )

    blocked = []
    for name, source in PRETRAINED_SOURCES.items():
        try:
            if args.verify_only:
                path = args.weights_dir / source.filename
                if not path.is_file():
                    raise WeightsUnavailableError(f"{source.filename} not found")
                digest = verify_weight_bytes(path.read_bytes(), source)
            else:
                _, digest = download_weights(args.weights_dir, source)
            print(f"OK {name}: {source.filename} sha256={digest}")
        except WeightsUnavailableError as exc:
            blocked.append(source)
            print(f"BLOCKED {name}: {exc}")
    print(f"\nLicense: {LICENSE_NOTE}")
    if blocked:
        print("\nManual download (official source), then rerun with --verify-only:")
        for source in blocked:
            print(f"  {source.url}")
        print(f"  target folder: {_common.display_path(args.weights_dir)}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
