# EcoVision — Environment (A0 Foundation)

## 1. Target

- **Python:** 3.11.x (A0 verification used Python 3.11.2 available on the runner)
- **OS:** cross-platform (Windows/Linux). A0 evidence captured on Debian Linux (see evidence).
- **Package scope:** CPU-compatible only. No TensorFlow, no PyTorch, no GPU/CUDA requirements.
- **Dependency source:** `requirements.txt` (pinned direct deps) + `constraints.txt` (tested transitive constraints).

## 2. Setup Commands

### 2.1 Linux (bash)

```bash
# From repository root
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -c constraints.txt
python -m pip check
python scripts/check_environment.py
python -m pytest -q
```

### 2.2 Windows (CMD)

```cmd
:: From repository root
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -c constraints.txt
python -m pip check
python scripts\check_environment.py
python -m pytest -q
```

> If `py -3.11` is not available on Windows, use an installed Python 3.11.x path explicitly
> (e.g. `C:\Python311\python.exe -m venv .venv`).

## 3. What Must NOT Be Committed

- `.venv/`, `venv/`, virtual-env directories
- downloaded dataset payloads / extracted archives / caches
- credentials, tokens, `.env` secrets, private keys
- `__pycache__/`, `.ipynb_checkpoints/`, OS junk
- downloaded packages/wheels

See `.gitignore` for enforced rules.

## 4. Dependency Notes

The required packages (pinned in `requirements.txt`):

- numpy, pandas, scipy, scikit-learn
- matplotlib, seaborn
- pillow, scikit-image
- joblib
- fastapi, uvicorn, pydantic, python-multipart, httpx (added in A4-CP01; `starlette==0.41.3` pinned in `constraints.txt`)
- jupyterlab, ipykernel, nbformat, nbconvert
- pytest
- requests
- openpyxl
- datasets (Hugging Face datasets; used for the approved PlantVillage source workflow)

> **Streamlit removal (A4-CP01):** `streamlit==1.40.1` was removed from `requirements.txt`,
> `scripts/check_environment.py`, and `tests/test_foundation_structure.py` after auditing zero
> Python imports across the repository and obtaining owner approval for the React + FastAPI stack.
> Historical A0 verification tables below preserve the A0 record verbatim.

No TensorFlow, PyTorch, Docker, database drivers, or authentication frameworks are included.

### 4.1 Transitive constraints (R1)

`constraints.txt` pins critical transitive dependencies where unbounded resolution caused
reproducibility or compatibility risk:

- `huggingface_hub==0.26.2` — `datasets==3.1.0` declares `huggingface-hub>=0.23.0` with no
  upper bound. Unconstrained resolution pulled `huggingface_hub==2.7.0` (major-version jump)
  which brought `httpx2`/`httpcore2`/`hf-xet`/`truststore`. The constrained 0.x version is
  contemporary with `datasets==3.1.0`, uses `requests` (already in scope), and was verified by
  local datasets functional smoke + full test suite in a fresh venv.
  See `docs/evidence/A0/R1/dependency_investigation.txt`.

### 4.2 A0 dependency resolution note

During A0 verification, the initial pin set (`numpy==1.26.4`, `scipy==1.13.1`) installed
successfully and passed `pip check`, but `import datasets` failed because the resolved
`pyarrow==26.0.1` (transitive dependency of `datasets==3.1.0` / `huggingface_hub==2.7.0`)
requires NumPy >= 2.0 at runtime.

Minimal fix applied and verified:
- `numpy==1.26.4` -> `numpy==2.0.2`
- `scipy==1.13.1` -> `scipy==1.14.1`

After the fix: `pip check` passed and all 18 required package imports succeeded.
See `docs/evidence/A0/dependency_resolution_note.txt`.

## 5. Environment Check Script

`scripts/check_environment.py` verifies:
- Python version is 3.11.x
- required packages import successfully
- package versions are reported
- project contract paths exist

Run:

```bash
python scripts/check_environment.py
```

## 6. Actual A0 Verification (Executed)

Verification was executed on 2026-12-14 (UTC) on Debian GNU/Linux 12 (bookworm), Python 3.11.2,
in a fresh `.venv` inside the repository workspace.

| Check | Result | Evidence |
|---|---|---|
| Python 3.11.x | PASS — Python 3.11.2 | `docs/evidence/A0/environment_record.txt` |
| Fresh `.venv` created | PASS — `.venv/` created, pip upgraded to 26.3.1 | `docs/evidence/A0/environment_record.txt`, `docs/evidence/A0/pip_upgrade.txt` |
| `pip install -r requirements.txt` (initial) | PASS (install completed; incompatibility found at import-check stage) | `docs/evidence/A0/pip_install.txt` |
| Dependency fix (numpy/scipy) | PASS — `numpy==2.0.2`, `scipy==1.14.1` (see note §4.1) | `docs/evidence/A0/dependency_resolution_note.txt`, `docs/evidence/A0/import_check_initial_failure.txt` |
| `pip check` (final) | PASS — "No broken requirements found." | `docs/evidence/A0/pip_check.txt` |
| Dependency imports (final) | PASS — 18/18 imports succeeded | `docs/evidence/A0/import_check.txt` |
| `scripts/check_environment.py` | PASS — 57/57 checks passed | `docs/evidence/A0/check_environment.txt` |
| `pytest -q` (foundation tests) | PASS — 33 passed | `docs/evidence/A0/pytest.txt` |
| Notebook scaffold execution (clean kernel) | PASS — 3/3 executed (status scaffold outputs only; no training) | `docs/evidence/A0/notebook_execution.txt` |

Installed direct package versions (final, verified): see `docs/evidence/A0/pip_freeze.txt` and
`docs/evidence/A0/import_check.txt`.

## 7. A0 R1 Correction Verification (Executed)

Bounded correction pass (A0-CP01-R1) executed on 2026-12-14 (UTC) on Debian GNU/Linux 12
(bookworm), Python 3.11.2. Fresh-venv verification used `requirements.txt` + `constraints.txt`.

| Check | Result | Evidence |
|---|---|---|
| Fresh `.venv` (requirements + constraints) | PASS — Python 3.11.2, pip 26.3.1 | `docs/evidence/A0/R1/fresh_venv_pip_check.txt` |
| `pip check` (fresh venv) | PASS — No broken requirements found | `docs/evidence/A0/R1/fresh_venv_pip_check.txt` |
| Dependency imports (fresh venv) | PASS — 18/18 imports succeeded (incl. `datasets==3.1.0`, `huggingface_hub==0.26.2`) | `docs/evidence/A0/R1/fresh_venv_import_check.txt` |
| `scripts/check_environment.py` (fresh venv) | PASS — 58/58 checks passed | `docs/evidence/A0/R1/fresh_venv_check_environment.txt` |
| `pytest -q` (fresh venv) | PASS — 74 passed | `docs/evidence/A0/R1/fresh_venv_pytest.txt` |
| Datasets functional smoke (local/offline, fresh venv) | PASS — Dataset creation, Arrow ops, save/load disk + parquet roundtrip, image feature decode from local fixture | `docs/evidence/A0/R1/fresh_venv_datasets_smoke.txt` |
| PlantVillage lightweight metadata request | BLOCKED — sandbox allowlist does not permit `huggingface.co` (no dataset downloaded) | `docs/evidence/A0/R1/plantvillage_metadata_request.txt` |
| Notebook scaffold execution (clean kernel) | PASS — 3/3 executed (honest scaffold outputs only) | `docs/evidence/A0/R1/notebook_execution.txt` |

Full resolved environment (fresh venv): `docs/evidence/A0/R1/fresh_venv_pip_freeze.txt`.
Dependency investigation/provenance record: `docs/evidence/A0/R1/dependency_investigation.txt`.

## 8. A4-CP01 Backend Migration Verification (Executed)

Verified on 2026-12-14 (UTC) on Debian GNU/Linux 12 (bookworm), Python 3.11.2, in a brand-new
rebuilt `.venv/` created strictly from the updated `requirements.txt` + `constraints.txt`.
Windows CMD commands are documented in `docs/WEB_ARCHITECTURE.md`; Windows execution is **PENDING**
because this environment is Linux.

Added pinned backend dependencies (preserving every A0 ML package pin unchanged):
- `fastapi==0.115.6` (with `starlette==0.41.3` pinned in `constraints.txt`)
- `uvicorn==0.34.0`
- `pydantic==2.10.4` (`pydantic-core==2.27.2`, `annotated-types==0.8.0`)
- `python-multipart==0.0.20`
- `httpx==0.28.1`
Removed:
- `streamlit==1.40.1` (verified absent via `pip show streamlit`)

Evidence files: `docs/evidence/A4/CP01/pip_check.txt`, `docs/evidence/A4/CP01/pip_freeze.txt`,
`docs/evidence/A4/CP01/check_environment.txt`, `docs/evidence/A4/CP01/pytest_backend.txt`,
`docs/evidence/A4/CP01/pytest_full.txt`, `docs/evidence/A4/CP01/real_server_verification.json`,
`docs/evidence/A4/CP01/direct_inference_parity.json`, `docs/evidence/A4/CP01/inference_timings.json`,
`docs/evidence/A4/CP01/uvicorn_server_output.txt`.

## 9. A4-CP01-R1 Backend Closure & Portable Fixtures

- **Pure ASGI body limits:** configurable via `ECOVISION_MAX_IMAGE_UPLOAD_BYTES` (`10 MiB`),
  `ECOVISION_MULTIPART_OVERHEAD_BYTES` (`1 MiB`), and `ECOVISION_MAX_JSON_BODY_BYTES` (`1 MiB`).
- **Portable verified PlantVillage test fixtures (not committed):** run
  `python scripts/fetch_verified_image_samples.py` (writes gitignored
  `data/plant_disease/verified_samples/`), or point `ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR` to an
  existing directory containing the SHA-256-verified samples. Set
  `ECOVISION_REQUIRE_IMAGE_FIXTURES=1` to fail closed if either sample is absent.
- Evidence files: `docs/evidence/A4/CP01_R1/`.
