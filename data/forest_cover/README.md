# Forest Cover Dataset — Acquisition Record (A2)

Approved dataset: **UCI Covertype** — <https://archive.ics.uci.edu/dataset/31/covertype> (DOI 10.24432/C50K5N, license CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)).

- Acquired at: `2026-12-14T13:15:10Z`
- Route: `verified_github_mirror`
- Source URL: https://codeload.github.com/Alsaxian/coverType/tar.gz/refs/heads/master
- Raw records: **581,012** (expected 581,012)
- Input features: **54** (+ target `Cover_Type`)
- Classes: **7** — 1: Spruce/Fir, 2: Lodgepole Pine, 3: Ponderosa Pine, 4: Cottonwood/Willow, 5: Aspen, 6: Douglas-fir, 7: Krummholz
- Raw file SHA-256: `0a9371cef7c964b5475d6053cc3e0894a5aa6f65ad1ed3ecb01c45aa96217945`
- Verification passed: **True** (13/13 checks)

## Class distribution (actual counts)

| Class | Label | Records |
|---|---|---|
| 1 | Spruce/Fir | 211,840 |
| 2 | Lodgepole Pine | 283,301 |
| 3 | Ponderosa Pine | 35,754 |
| 4 | Cottonwood/Willow | 2,747 |
| 5 | Aspen | 9,493 |
| 6 | Douglas-fir | 17,367 |
| 7 | Krummholz | 20,510 |

## Verification checks

| Check | Passed | Detail |
|---|---|---|
| sha256 | yes | `{"expected": "0a9371cef7c964b5475d6053cc3e0894a5aa6f65ad1ed3ecb01c45aa96217945", "actual": "0a9371cef7c964b5475d6053cc3e` |
| size_bytes | yes | `{"expected": 75169317, "actual": 75169317}` |
| shape | yes | `{"expected": [581012, 55], "actual": [581012, 55]}` |
| missing_values | yes | `{"count": 0}` |
| wilderness_group_binary | yes | `{"all_values_in_{0,1}": true}` |
| wilderness_group_one_hot | yes | `{"rows_with_exactly_one_active": 581012, "total_rows": 581012}` |
| soil_group_binary | yes | `{"all_values_in_{0,1}": true}` |
| soil_group_one_hot | yes | `{"rows_with_exactly_one_active": 581012, "total_rows": 581012}` |
| class_identifiers | yes | `{"expected": [1, 2, 3, 4, 5, 6, 7], "actual": [1, 2, 3, 4, 5, 6, 7]}` |
| class_distribution | yes | `{"expected": {"1": 211840, "2": 283301, "3": 35754, "4": 2747, "5": 9493, "6": 17367, "7": 20510}, "actual": {"2": 28330` |
| official_summary_statistics | yes | `{"Elevation": {"mean": [2959.37, 2959.36, true], "std": [279.98, 279.98, true]}, "Aspect": {"mean": [155.66, 155.65, tru` |
| hillshade_range_0_255 | yes | `{"ok": true}` |
| duplicate_feature_rows_reported | yes | `{"rows_involved_in_duplicates": 0, "duplicate_groups": 0, "groups_with_conflicting_labels": 0}` |

## Notes

- The raw payload (`raw/`) is **not committed**; only this README and
  `manifest.json` are tracked (see `.gitignore`).
- The official UCI transport was tested first and its network error is recorded
  in `manifest.json` → `acquisition_attempts` and in
  `docs/evidence/A2/CP01/network_acquisition_tests.txt`.
- When UCI access is available, re-run
  `python scripts/download_forest_cover.py --source uci --force` to re-confirm
  byte equality with the official archive.
