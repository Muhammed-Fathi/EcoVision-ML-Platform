# A6 — Windows CMD training runbook (owner machine)

CP05A Phase 4 runbook for genuine full training of the three A6 architectures
(`custom_cnn`, `mobilenet_v3_small`, `efficientnet_b0`). All commands are
Windows Command Prompt (CMD) syntax, run from the root of a **training copy**
of this repository.

Hard rules while following this runbook:

- **The held-out test partition stays sealed.** No script here reads test
  images for training, tuning, selection, indexing or policy choice
  (`rows_for_split(..., "test")` raises by design).
- **Do not train in, or modify, the approved clean checkout.** Clone/copy this
  repository to a separate training folder (example below:
  `E:\EcoVision-Training\EcoVision-ML-Platform-Dev`) and keep the verified
  local dataset read-only.
- **Never commit** the virtual environment, `.cache\`, staging runs,
  checkpoints, case indexes, or raw images. Only small metrics/evidence files
  under `results\images_neural\training\` belong in Git.
- The generated reasoning policy candidate is **disabled**
  (`CANDIDATE_PENDING_CENTRAL_REVIEW`). Do not edit its `status`/`enabled`
  fields; activation requires central review.

Verified local dataset (external, read-only):

```bat
E:\EcoVision-Local\EcoVision-ML-Platform\data\plant_disease\plantvillage\raw\color
```

The scripts accept this folder directly via `--data-root` (it is the
`raw\color` folder itself) or via `ECOVISION_LOCAL_PLANT_DATASET_DIR`.

---

## 1. Python 3.11 environment

```bat
cd /d E:\EcoVision-Training\EcoVision-ML-Platform-Dev
py -3.11 --version
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

### 1a. CPU option (simplest; slow for full runs)

```bat
pip install -r requirements-neural.txt -c constraints.txt
if %ERRORLEVEL% neq 0 goto :fail
```

### 1b. NVIDIA CUDA option (recommended for full training)

1. Install the NVIDIA driver for your GPU.
2. Install CUDA-enabled `torch`/`torchvision` wheels matching the driver,
   following the selector at <https://pytorch.org/get-started/locally/>
   (choose Windows, pip, your CUDA version). Example shape only — use the
   exact command the selector prints:

   ```bat
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX
   ```

3. Install the remaining pinned dependencies:

   ```bat
   pip install -r requirements-neural.txt -c constraints.txt
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   Expect `True` for CUDA. If it prints `False`, training will fall back to
   CPU — fix the driver/wheel before starting a full run.

Verify the environment imports cleanly:

```bat
python -c "import torch, torchvision, numpy, PIL, fastapi; print('imports ok')"
if %ERRORLEVEL% neq 0 goto :fail
```

## 2. Dataset integrity (read-only check)

Point the scripts at the approved dataset and prove byte-identity against the
committed inventory (`data\plant_disease\manifest.json`). Test-split bytes are
not read.

```bat
set ECOVISION_LOCAL_PLANT_DATASET_DIR=E:\EcoVision-Local\EcoVision-ML-Platform\data\plant_disease\plantvillage\raw\color
python scripts\neural_training\verify_data.py --hash-images --output results\images_neural\training\data_verification.json
if %ERRORLEVEL% neq 0 goto :fail
```

Success means: manifest, class order (38 classes), split manifest
(`results\images\split_manifest.csv`, reused verbatim) and leaf-group
isolation all verify, and every train/validation image hash matches.

## 3. Pretrained weights (MobileNetV3-Small, EfficientNet-B0)

Downloads torchvision's official `IMAGENET1K_V1` files into
`.cache\neural_weights\` and verifies their SHA-256 prefixes. Nothing is ever
substituted; `custom_cnn` trains from scratch (`pretrained=false` is recorded
in its artifact metadata).

```bat
python scripts\neural_training\fetch_pretrained_weights.py
if %ERRORLEVEL% neq 0 goto :fail
```

If the machine is offline, download the two URLs the script prints into
`.cache\neural_weights\` yourself and rerun with `--verify-only`. Exit code 2
means BLOCKED (files missing/unverified) — do not continue a pretrained run
until it passes.

Optional cost benchmark (no training; run on an idle machine):

```bat
python scripts\neural_training\benchmark.py --output results\images_neural\training\efficiency_benchmark.json
```

## 4. Smoke training (pipeline check first)

4 train / 2 validation images per class. A smoke artifact can never become a
model candidate; it only proves plumbing.

```bat
python scripts\neural_training\train.py --arch custom_cnn --run-kind smoke --device cpu
if %ERRORLEVEL% neq 0 goto :fail
python scripts\neural_training\export_case_index.py --allow-unqualified --per-class 1 --device cpu
if %ERRORLEVEL% neq 0 goto :fail
```

Repeat the export with `--device cuda` if you configured CUDA. If smoke runs
pass, delete nothing — full runs use separate run folders.

## 5. Full pipeline (one command)

Runs, in order: data verification (hashing) → pretrained-weight verification
→ bounded tuning of all three architectures → full training of all three →
validation-based selection, temperature calibration and export to
`models\images_neural\` → train-only case-index and validation-output export
into local staging. Stops at the first failure. The test split is never used.

GPU:

```bat
set STAGING=E:\EcoVision-Training\a6_staging
python scripts\neural_training\run_full_pipeline.py --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%"
if %ERRORLEVEL% neq 0 goto :fail
```

CPU (same command, much slower; add `--threads 8` to use 8 threads):

```bat
python scripts\neural_training\run_full_pipeline.py --device cpu --threads 8 --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%"
```

Resume after any interruption (finished steps are reused where the scripts
support it; interrupted training resumes from checkpoint):

```bat
python scripts\neural_training\run_full_pipeline.py --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --resume
```

### Manual equivalent (same steps, individually)

```bat
python scripts\neural_training\tune.py --arch mobilenet_v3_small --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --evidence-dir results\images_neural\training\tuning
python scripts\neural_training\tune.py --arch efficientnet_b0 --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --evidence-dir results\images_neural\training\tuning
python scripts\neural_training\tune.py --arch custom_cnn --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --evidence-dir results\images_neural\training\tuning

python scripts\neural_training\train.py --arch mobilenet_v3_small --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --config "%STAGING%\tuning\mobilenet_v3_small\best_config.json" --evidence-dir results\images_neural\training\mobilenet_v3_small
python scripts\neural_training\train.py --arch efficientnet_b0 --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --config "%STAGING%\tuning\efficientnet_b0\best_config.json" --evidence-dir results\images_neural\training\efficientnet_b0
python scripts\neural_training\train.py --arch custom_cnn --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%" --config "%STAGING%\tuning\custom_cnn\best_config.json" --evidence-dir results\images_neural\training\custom_cnn
```

(Add `--resume` to any interrupted `train.py` line. On CUDA out-of-memory,
lower `--batch-size`. On Windows, `--num-workers 0` is the safe fallback if
dataloader workers misbehave.)

Validation-based selection (validation split only; contract rule across all
three full runs), then calibration + artifact export:

```bat
python scripts\neural_training\select_model.py --runs "%STAGING%\runs\custom_cnn-full" "%STAGING%\runs\mobilenet_v3_small-full" "%STAGING%\runs\efficientnet_b0-full"
if %ERRORLEVEL% neq 0 goto :fail
```

Train-only embedding export + validation outputs (canonical CP05A v1.0
manifests: `case_index_manifest.json`, `validation_manifest.json`):

```bat
python scripts\neural_training\export_case_index.py --device cuda --data-root "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" --staging-dir "%STAGING%"
if %ERRORLEVEL% neq 0 goto :fail
```

## 6. Reasoning policy candidate (validation evidence only)

Chooses thresholds from validation images retrieved against the verified
train-only index. `--min-accuracy` / `--min-coverage` have no defaults — both
are central-review decisions; agree them before running. Example targets
`0.90` / `0.50` below are placeholders, not approved values.

```bat
python scripts\neural_knowledge\select_policy.py ^
  --checkpoint models\images_neural\best_model.pt ^
  --index-dir "%STAGING%\case_index" ^
  --validation-dir "%STAGING%\validation_outputs" ^
  --output-dir "%STAGING%\policy_selection" ^
  --min-accuracy 0.90 ^
  --min-coverage 0.50
if %ERRORLEVEL% neq 0 goto :fail
```

Outputs in `%STAGING%\policy_selection\`:

- `validation_report.json` — per-class results; every input hash-bound.
- `policy_sweep.csv` — the full threshold grid.
- `policy_candidate.json` — **only if a feasible point exists**; always
  `status=CANDIDATE_PENDING_CENTRAL_REVIEW`, `enabled=false`. Its
  `validation_evidence_sha256` binds it to the report above, and its
  model/index hashes bind it to the exact artifacts from step 5. Any edit
  invalidates that binding. Central review must approve before it can ever
  support a result.

## 7. What was produced (and what stays out of Git)

| Path | Content | In Git? |
|---|---|---|
| `%STAGING%\` (default `.cache\a6_staging\`) | runs, checkpoints, `case_index\`, `validation_outputs\`, policy selection | **never** |
| `models\images_neural\` | selected artifact (`best_model.pt`, `metadata.json`, `artifact_manifest.json`) | no, until central approval |
| `results\images_neural\training\` | metrics, curves, confusion matrices, comparison, data verification | yes (small files) |
| `.venv\`, `.cache\neural_weights\` | environment / downloaded weights | never |

## 8. Troubleshooting

- `BLOCKED` from weight fetching (exit 2): use the printed official URLs and
  `--verify-only`; never place unverified files in `.cache\neural_weights\`.
- CUDA out of memory: add `--batch-size 16` (or lower) to `train.py`.
- `torch.cuda.is_available()` is `False`: driver/wheel mismatch — reinstall
  per section 1b or consciously switch to `--device cpu`.
- Interrupted run: rerun with `--resume` (same `--staging-dir`).
- Any hash/binding error from `CaseIndex.load`, `select_policy.py` or
  `NeuralRuntime.load`: stop and report it. These checks are fail-closed by
  design; do not edit manifests or hashes to make a run "pass".

## 9. Explicitly not in this runbook

- Final held-out test evaluation — **sealed** until central approval. The
  centrally gated CP06 evaluator and exact owner CMD sequence are prepared in
  `docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md`; final evaluation remains
  NOT_RUN until central authorization is issued.
- Activating/approving the policy candidate — central review only.
- Publishing any model artifact — no publication is authorised by CP05A.

---

```bat
echo TRAINING RUNBOOK COMPLETE
goto :eof
:fail
echo FAILED with ERRORLEVEL %ERRORLEVEL% - see output above. Do not edit hashes to force a pass.
exit /b %ERRORLEVEL%
```
