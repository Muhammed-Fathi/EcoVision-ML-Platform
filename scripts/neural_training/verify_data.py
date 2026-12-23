"""Verify dataset manifest, class order, split manifest and group isolation.

    python scripts/neural_training/verify_data.py [--data-root DIR] [--hash-images] [--output report.json]

``--hash-images`` additionally checks the SHA-256 of every train and
validation image against the approved inventory (test bytes are not read).
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import _common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_argument(parser)
    parser.add_argument("--hash-images", action="store_true")
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    from src.neural_knowledge.model.artifacts import atomic_write_json
    from src.neural_knowledge.model.data import image_path, rows_for_split
    from src.neural_knowledge.model.spec import sha256_file

    class_names, rows, inventory, report, color_root = _common.load_data(args.data_root)
    usable = [*rows_for_split(rows, "train"), *rows_for_split(rows, "validation")]
    missing = [r.relative_path for r in rows if not image_path(color_root, r.relative_path).is_file()]
    report["missing_files"] = len(missing)
    report["files_checked"] = len(rows)
    if missing:
        print(f"FAILED: {len(missing)} split files missing, e.g. {missing[:3]}", file=sys.stderr)
        return 1
    if args.hash_images:
        def mismatch(row) -> bool:
            return sha256_file(image_path(color_root, row.relative_path)) != inventory[row.relative_path][1]

        with ThreadPoolExecutor(max_workers=4) as pool:
            bad = sum(pool.map(mismatch, usable))
        report["train_validation_images_hashed"] = len(usable)
        report["hash_mismatches"] = bad
        if bad:
            print(f"FAILED: {bad} images differ from the approved inventory.", file=sys.stderr)
            return 1
    report["data_root"] = _common.display_path(color_root)
    report["class_names_count"] = len(class_names)
    report["verified_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary = {k: v for k, v in report.items() if not k.endswith("_per_class")}
    for key, value in summary.items():
        print(f"{key}: {value}")
    if args.output:
        atomic_write_json(args.output, report)
    print("VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
