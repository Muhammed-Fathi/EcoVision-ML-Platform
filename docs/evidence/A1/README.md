# A1 Evidence Index — Checkpoint CP01 (Dataset Acquisition & Verified Preparation)

Generated during session A1 of the EcoVision ML Platform. Every file in this directory is
actual command output or a machine-readable report produced by executed code. Nothing here
is hand-authored to look like a result.

## Entry verification

| Item | Value |
|---|---|
| Repository | `Muhammed-Fathi/EcoVision-ML-Platform-Dev` |
| Origin | `https://github.com/Muhammed-Fathi/EcoVision-ML-Platform-Dev.git` |
| Execution branch (Arena) | `arena/4103a930-ecovision-ml-platform-dev` |
| Logical branch | `parallel/regression` |
| Approved base SHA | `59796baab6d58ab2446d5c07f5fc2b4db4c29fa4` |
| HEAD at entry | `59796baab6d58ab2446d5c07f5fc2b4db4c29fa4` (tree `a4ec2a7122257e49b4732d631ca8e956e4b4cd96`) |
| Base ancestry | `59796ba…` is an ancestor of HEAD; 0 commits ahead at entry; working tree clean |
| Protected refs | `main` (`4f446998…`) and `central/integration` (`59796ba…`) not modified; no force-push |

## Network / acquisition evidence

| File | What it shows |
|---|---|
| `a1_cp01_official_download_blocked.txt` | Official UCI acquisition attempt: DNS resolves `128.195.10.252`, TCP:443 connects, TLS is severed by the sandbox egress policy for **both** official archive URLs. Exit code 1, no dataset produced. |
| `a1_cp01_acquisition_summary.txt` | Machine-readable summary of the successful `--from-local-archive` import. |
| `a1_cp01_payload_verification_failure.txt` | An **earlier, real** verification failure caused by a defect in our own verifier (CSV headers are quoted; they were parsed with a naive `split(",")`). The verifier was fixed to use `csv.reader` and the run was repeated. Kept as evidence that verification fails loudly rather than silently passing. The dataset itself was never at fault. |

### Official-source checks performed before falling back

1. `https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip` → blocked.
2. `https://archive.ics.uci.edu/machine-learning-databases/00501/PRSA2017_Data_20130301-20170228.zip` → blocked.
3. Official UCI GitHub organisation `uci-ml-repo` enumerated (6 repositories):
   `ucimlrepo-data` contains **metadata JSON only** (`datasets/<id>.json`) — deliberately *not*
   mistaken for a dataset payload. Metadata for id 501 was used as the authoritative
   expectation record for schema/count/date-range verification.

## Provenance / cross-verification

| File | What it shows |
|---|---|
| `a1_cp01_cross_verification.json` | Full cross-verification: transport archive URL + source revision, archive SHA-256/size, all 5 independent verification sources with their commit SHAs, per-file SHA-256 match results, official-metadata comparison, license/attribution status, and the honest `official_archive_byte_identity = NOT VERIFIED` statement. |
| `a1_cp01_data_profile.json` | Schema, per-column and per-station missing-value distributions, duplicate checks, timestamp range, per-station row counts, numeric summaries, and invalid-value checks on the acquired payload. |

### Verification result (executed)

- **6 sources total**: 1 transport + 5 independent.
- **All 12 CSV files match all 5 independent sources** (byte-identical SHA-256 against four
  git-LFS-recorded content hashes; content-identical after line-ending normalisation against
  the sixth source).
- **Official UCI metadata (id 501) matches on**: 420,768 records, 18 attributes with exact
  names, 12 stations, 2013-03-01 → 2017-02-28 hourly range.

## Dataset identity

| Field | Value |
|---|---|
| Original publisher | UCI Machine Learning Repository (dataset id 501) |
| Actual acquisition transport | verified third-party mirror (conditionally approved at A1-CP01) |
| Transport URL | see `a1_cp01_cross_verification.json → transport.url` |
| Transport revision | see `a1_cp01_cross_verification.json → transport.commit` |
| Archive SHA-256 | `d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8` |
| Archive size | 7,959,991 bytes |
| Raw records | 420,768 |
| Stations | 12 |
| Timestamp range | 2013-03-01 00:00 → 2017-02-28 23:00 (hourly, Beijing local time UTC+8) |
| Missing target (PM2.5) | 8,739 rows (2.0769 %) |
| Duplicates (station+timestamp) | 0 |
| Invalid values found | 0 |

**Official archive byte identity is NOT claimed.** UCI publishes no authoritative checksum for
this archive and the official host is unreachable from this sandbox; content identity was
established by multi-source cross-verification instead.

## Commands executed

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c constraints.txt   # INSTALL_DONE
.venv/bin/python -m pip check                                            # No broken requirements found.
.venv/bin/python scripts/download_air_quality.py                         # official attempt -> exit 1 (blocked)
.venv/bin/python scripts/download_air_quality.py --from-local-archive <zip> --source-url <url> --source-revision <sha>   # OK
.venv/bin/python scripts/download_air_quality.py                         # ALREADY ACQUIRED (idempotent, exit 0)
.venv/bin/python scripts/download_air_quality.py --verify-only           # VERIFY OK (exit 0)
```

---

# A1 Evidence Index — Checkpoints CP02–CP04 (Modelling, Evaluation, Deliverables)

All files listed below are produced by executed code. The canonical machine-readable
results live in `results/regression/` and `models/regression/`; this index records the
executed gates and where each required deliverable landed.

## Notebook execution (the single source of truth for all reported numbers)

| Item | Value |
|---|---|
| Notebook | `notebooks/01_air_pollution_regression.ipynb` |
| Command | `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/01_air_pollution_regression.ipynb` |
| Cells | 46 total (17 markdown sections, 29 code) |
| Code cells executed | 29 / 29, execution counts 1…29, **0 error outputs** |
| Embedded PNG figures | 7 (also written to `results/regression/figures/`) |
| Warnings surfaced | sklearn `handle_unknown` notices from time-aware CV folds — expected, not suppressed |

## Held-out results (written by the notebook, never hand-entered)

| Model | CV RMSE (train folds) | Validation RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|---|
| Linear Regression | 20.036 | 21.000 | 21.070 | 10.966 | 0.9484 |
| Ridge Regression | 20.030 | 21.007 | 21.077 | 10.972 | 0.9484 |
| Linear SVR | 20.035 | 21.001 | 21.071 | 10.969 | 0.9484 |
| Decision Tree | 21.450 | 21.032 | 21.354 | 10.881 | 0.9470 |
| **Random Forest (selected)** | **17.259** | **19.958** | **20.120** | **10.129** | **0.9530** |
| Hist Gradient Boosting | 24.572 | 21.181 | 20.757 | 10.272 | 0.9499 |
| Persistence reference (n = 61,238 matched) | — | — | 21.404 | 10.731 | 0.9469 |

Selection was frozen on validation RMSE in `results/regression/model_selection.json`
**before** any held-out test metric was computed.

## Required deliverables produced

| Deliverable | Path |
|---|---|
| Executed notebook (17 sections, visible training) | `notebooks/01_air_pollution_regression.ipynb` |
| Model card / metadata | `models/regression/metadata.json` |
| Serialized winner | `models/regression/best_model.joblib` — 49,932,877 bytes, SHA-256 `e5e5a8c0c9ca0cd48dd06e541113e0e6bd89b5d7d5bf44ecc00151ff70776b6b` |
| Model comparison | `results/regression/model_comparison.csv` |
| Tuning results | `results/regression/tuning_results.csv` |
| Data quality | `results/regression/data_quality.json` |
| Split summary | `results/regression/split_summary.json` |
| Persistence comparison | `results/regression/persistence_comparison.csv` |
| Handoff report | `results/regression/handoff.md` |
| Demo inputs / parity fixture | `results/regression/demo_inputs.json`, `results/regression/parity_predictions.json` |
| Evaluation figures | `results/regression/figures/01…07*.png` |
| Inference contract | `src/regression/inference.py` |
| Tests | `tests/regression/` (target alignment, leakage guards, A1 inference, dataset manifest) |

The artifact is written with `joblib.dump(..., compress=3)`; the uncompressed RandomForest
payload is ~172 MB and would exceed GitHub's 100 MB per-file limit. Compression keeps it
committable and reloads transparently through `joblib.load` (verified by the fresh-process
parity test).

## Executed gates

```bash
.venv/bin/python -m pip check                          # No broken requirements found.
.venv/bin/python scripts/check_environment.py          # 58/58 checks passed, 0 failed.
.venv/bin/python scripts/download_air_quality.py --verify-only   # VERIFY OK (exit 0)
.venv/bin/python -m pytest -q                          # 104 passed, 0 failed
```

`pytest -q` was run **after** the notebook executed, so the artifact-backed, parity-backed
and notebook-lifecycle tests all execute for real rather than being skipped.

---

# R1 — Bounded corrections (disposition A1-CP04-R1)

CP01 evidence above is preserved unchanged. The bounded corrections required by
central engineering (C01 target-time partition isolation, C02 timestamp
validation, C03 fair persistence visualisation, C04 provenance/attribution,
C05 full re-execution) have their own evidence index:

→ **[`R1/README.md`](R1/README.md)**

Headline: 12 training rows and 11 validation rows purged at the outer
boundaries, 12 rows purged per CV training fold; final splits
286,840 / 61,449 / 61,711; gates `pip check` OK, `check_environment.py` 58/58,
`--verify-only` OK, `pytest -q` **154 passed**.
