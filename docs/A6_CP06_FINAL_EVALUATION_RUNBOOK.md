# A6 CP06 — Windows CMD final held-out evaluation runbook (owner CPU)

CP06 prepares the **centrally gated** final evaluator for the frozen
EfficientNet-B0 model and validation-selected policy candidate. **Do not run
the evaluation step until central review issues the authorization record in
§4.** The audit-only step (§3) is safe to run before authorization: it reads
no held-out image bytes and selects no test rows.

Hard rules:

- Evaluate **only** the fixed held-out partition (11,532 images) and only
  after every image byte verifies against `data\plant_disease\manifest.json`.
- Never retrain, recalibrate (temperature is frozen at 0.5408735256274),
  retune thresholds (k=5, min_agreement=3, min_score=0.65,
  min_similarity=0.65), change `results\images\split_manifest.csv`, or rebuild
  the train-only case index from test data.
- Never edit the policy candidate to `REVIEWED`/`enabled=true`. Offline
  threshold evaluation in CP06 does **not** activate production decisions.
- Never commit model artifacts, the case index, predictions, or raw images.
  Full evaluation outputs stay in staging; only centrally approved summary
  reports may later be copied into `results\images_neural\cp06_final_evaluation\`.

Expected frozen identities (SHA-256):

```text
model              ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77
index manifest     d318827f93317da2b4e98428592971fc3f753c7c063a81925a9c70801fabe0e6
validation report  c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9
result ZIP         6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702
split manifest     38aa9688ee8d6c06869c9da256d63132f4f9fe6e1c71c876417d8c69e9505df7
```

## 1. Separate clean CP06 checkout and environment

Use a separate Dev checkout at the CP06 commit (not the approved clean
checkout and not a Kaggle bundle). Adjust only the drive/folder variables if
your folders differ; keep the artifact hashes unchanged.

```bat
set CP06_ROOT=E:\EcoVision-CP06
set REPO=E:\EcoVision-CP06\EcoVision-ML-Platform-Dev
set IMPORT_ROOT=E:\EcoVision-DevImport
set STAGING=E:\EcoVision-CP06\a6_final_eval_staging
set EVAL_OUT=%STAGING%\cp06_final_evaluation
set ARTIFACT_DIR=%IMPORT_ROOT%\models\images_neural
set INDEX_DIR=%IMPORT_ROOT%\case_index
set POLICY_DIR=%IMPORT_ROOT%\policy_selection
set POLICY_PATH=%POLICY_DIR%\policy_candidate.json
set REPORT_PATH=%POLICY_DIR%\validation_report.json
set DATA_ROOT=E:\EcoVision-Local\EcoVision-ML-Platform\data\plant_disease\plantvillage\raw\color
set RESULT_ZIP=E:\EcoVision-DevImport\a6_result_bundle.zip
set CENTRAL_AUTH=%CP06_ROOT%\central_authorization.json
set EXPECTED_MODEL_SHA256=ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77
set EXPECTED_INDEX_SHA256=d318827f93317da2b4e98428592971fc3f753c7c063a81925a9c70801fabe0e6
set EXPECTED_REPORT_SHA256=c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9
set EXPECTED_RESULT_ZIP_SHA256=6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702

cd /d %REPO%
git status --porcelain
git rev-parse HEAD
py -3.11 --version
if not exist .venv\Scripts\activate.bat py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-neural.txt -c constraints.txt
if %ERRORLEVEL% neq 0 goto :fail
python -c "import torch, torchvision, numpy, PIL, sklearn; print(torch.__version__, torchvision.__version__)"
if %ERRORLEVEL% neq 0 goto :fail
```

`git status --porcelain` must print nothing. Record the `git rev-parse HEAD`
output: central must bind exactly that commit in §4.

## 2. Verify the downloaded result ZIP and extracted inventory

Set `RESULT_ZIP` above to the actual downloaded `a6_result_bundle.zip` path
if it is not under `%IMPORT_ROOT%`.

```bat
certutil -hashfile "%RESULT_ZIP%" SHA256
```

The printed hash must equal `EXPECTED_RESULT_ZIP_SHA256`. After extraction to
`%IMPORT_ROOT%`, verify every inventoried file:

```bat
cd /d %IMPORT_ROOT%
python -c "import json,hashlib,pathlib; inv=json.loads(pathlib.Path('artifact_inventory.json').read_text()); bad=[f['path'] for f in inv['files'] if hashlib.sha256(pathlib.Path(f['path']).read_bytes()).hexdigest()!=f['sha256']]; print('OK' if not bad else f'MISMATCH: {bad}')"
if %ERRORLEVEL% neq 0 goto :fail
cd /d %REPO%
```

## 3. Audit-only preflight (no held-out bytes read)

```bat
mkdir %STAGING%\cp06_final_evaluation\audit_only 2>nul
python scripts\neural_knowledge\evaluate_final_heldout.py ^
  --artifact-dir "%ARTIFACT_DIR%" ^
  --index-dir "%INDEX_DIR%" ^
  --policy-path "%POLICY_PATH%" ^
  --validation-report "%REPORT_PATH%" ^
  --output-dir "%EVAL_OUT%\audit_only" ^
  --data-root "%DATA_ROOT%" ^
  --result-zip "%RESULT_ZIP%" ^
  --expected-model-sha256 %EXPECTED_MODEL_SHA256% ^
  --expected-index-sha256 %EXPECTED_INDEX_SHA256% ^
  --expected-validation-report-sha256 %EXPECTED_REPORT_SHA256% ^
  --expected-result-zip-sha256 %EXPECTED_RESULT_ZIP_SHA256% ^
  --audit-only
if %ERRORLEVEL% neq 0 goto :fail
type "%EVAL_OUT%\audit_only\artifact_audit.json"
```

Expected console end:

```text
CP06 artifact audit: PASS
Final held-out evaluation: NOT_RUN (audit-only; no test rows selected, no test bytes read)
```

This audit verifies the model manifest/checkpoint, canonical class order,
preprocessing, split/inventory bindings, train-only index identity and image
hashes, the disabled candidate against the exact validation-report bytes, and
the recorded training source provenance. Any refusal is terminal: do not edit
hashes or manifests to force a pass; report the message to central.

CP06-R1 audit-only corrections (same §3 command; no held-out bytes read):
the audit now also proves (a) the policy is exactly the disabled candidate
(`CANDIDATE_PENDING_CENTRAL_REVIEW`, `enabled=false`, no review record),
(b) exact train-index membership — indexed paths equal the complete train
split with nothing missing or extra, regardless of manifest claims —
(c) frozen calibration identity (validation-report `score_type` and
`temperature` equal the model artifact's), and (d) artifact-manifest
bindings equal frozen metadata. If `--authorization-file` is passed in
audit-only mode it is bound to the actual readable git HEAD of a clean
checkout, exactly as in §5; there is no expected-commit bypass.

## 4. Central authorization record (issued by central review only)

Central creates `%CENTRAL_AUTH%` **after** reviewing the CP06 commit. The
owner must not create or edit this file. Template (central replaces the three
review fields; hashes must remain exactly as shown):

```json
{
  "schema_version": "1.0",
  "status": "AUTHORIZED",
  "scope": "CP06_FINAL_HELDOUT_EVALUATION_ONLY",
  "authorized_by": "<central reviewer or role>",
  "authorized_on": "<YYYY-MM-DD>",
  "model_sha256": "ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77",
  "index_sha256": "d318827f93317da2b4e98428592971fc3f753c7c063a81925a9c70801fabe0e6",
  "validation_report_sha256": "c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9",
  "split_manifest_sha256": "38aa9688ee8d6c06869c9da256d63132f4f9fe6e1c71c876417d8c69e9505df7",
  "result_zip_sha256": "6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702",
  "evaluator_commit": "<full 40-char CP06 commit SHA from git rev-parse HEAD>"
}
```

Without this file the evaluator exits with code 2 before selecting any test
row. That refusal is the intended gate, not an error to bypass.

CP06-R1: `result_zip_sha256` binds the verified owner result bundle (§2)
into the authorization. §5 passes `--result-zip "%RESULT_ZIP%"`; if the pin
is present but the ZIP is omitted or hashes differently, the evaluator
refuses before selecting test rows. The verified ZIP identity is recorded
in the evaluation binding/state and final report.

## 5. Authorized final evaluation (CPU, resumable)

Run only after §3 passes and §4 exists. This first verifies all 11,532
held-out image bytes/sizes against the approved inventory, then evaluates in
batches on CPU (`--threads 8` matches the owner i7-6700HQ; lower it if the
machine is busy). Progress streams live.

```bat
python scripts\neural_knowledge\evaluate_final_heldout.py ^
  --artifact-dir "%ARTIFACT_DIR%" ^
  --index-dir "%INDEX_DIR%" ^
  --policy-path "%POLICY_PATH%" ^
  --validation-report "%REPORT_PATH%" ^
  --output-dir "%EVAL_OUT%" ^
  --data-root "%DATA_ROOT%" ^
  --authorization-file "%CENTRAL_AUTH%" ^
  --expected-model-sha256 %EXPECTED_MODEL_SHA256% ^
  --expected-index-sha256 %EXPECTED_INDEX_SHA256% ^
  --expected-validation-report-sha256 %EXPECTED_REPORT_SHA256% ^
  --result-zip "%RESULT_ZIP%" ^
  --expected-result-zip-sha256 %EXPECTED_RESULT_ZIP_SHA256% ^
  --evaluate-heldout --batch-size 32 --threads 8
if %ERRORLEVEL% neq 0 goto :fail
```

Resume after an interruption (Ctrl+C, reboot, closed CMD): rerun **exactly**
the same command with the same `%CENTRAL_AUTH%` and `%EVAL_OUT%`. It re-verifies
all held-out bytes, validates prior per-batch records against the authorized
bindings, truncates only a torn final append from a crash mid-write, and
continues. CP06-R1: resume also verifies `evaluation_state.json`
`predictions_sha256` against the hash of exactly the acknowledged record
prefix; a tampered prefix or internally inconsistent state refuses instead
of resuming. Do not delete `heldout_predictions.jsonl`/`evaluation_state.json`
mid-run. `--no-resume` is only for a centrally instructed fresh output
directory; it refuses to overwrite existing records.

Outputs in `%EVAL_OUT%\`:

| File | Content |
|---|---|
| `artifact_audit.json` | PASS audit: bindings, provenance, policy/report identities |
| `final_evaluation_report.json` | classifier + frozen-policy + matched-coverage metrics, group-aware bounds, rule failures |
| `heldout_predictions.jsonl` | one record per held-out image (staging only; do not commit) |
| `evaluation_state.json` | resumable binding/completion state (staging only) |
| `per_class_metrics.csv` | classifier per-class precision/recall/F1/support |
| `per_class_policy.csv` | per-true-class supported/abstained/selective counts |
| `confusion_matrix.csv` | 38×38 classifier confusion matrix |

Show the headline numbers without opening raw predictions:

```bat
python -c "import json; r=json.load(open(r'%EVAL_OUT%\final_evaluation_report.json')); print(r['status'], r['heldout_count']); print(r['classifier']); print(r['frozen_threshold_policy']); print(r['classifier_only_at_matched_coverage'])"
```

## 6. Real-artifact API acceptance (owner-local tests)

These pytest cases are skipped unless the CP06 env vars point at the genuine
artifacts. The candidate policy remains disabled, so the acceptance-image
case must fail closed as `unavailable` until central activation.

```bat
cd /d %REPO%
set ECOVISION_CP06_ARTIFACT_DIR=%ARTIFACT_DIR%
set ECOVISION_CP06_INDEX_DIR=%INDEX_DIR%
set ECOVISION_CP06_POLICY_PATH=%POLICY_PATH%
set ECOVISION_CP06_EXPECTED_MODEL_SHA256=%EXPECTED_MODEL_SHA256%
set ECOVISION_CP06_DATA_ROOT=%DATA_ROOT%
python -m pytest tests\neural_knowledge\service\test_cp06_real_artifacts.py -q
if %ERRORLEVEL% neq 0 goto :fail
```

Choose a **validation** image (never a test image) for acceptance prompts,
for example the first validation row printed by:

```bat
python -c "import csv; rows=list(csv.DictReader(open(r'results/images/split_manifest.csv', newline=''))); print(next(r['relative_path'] for r in rows if r['split']=='validation'))"
set ECOVISION_CP06_ACCEPTANCE_IMAGE=%DATA_ROOT%\<printed relative path with backslashes>
```

Re-run the pytest command above. Supported/uncertain-specific cases are
additionally gated on `ECOVISION_CP06_SUPPORTED_IMAGE` /
`ECOVISION_CP06_UNCERTAIN_IMAGE` and a REVIEWED+enabled policy file; do not
set them while the candidate is disabled.

## 7. Real-artifact browser acceptance (Playwright)

Build once, then start the backend with real artifacts in CMD window 1:

```bat
cd /d %REPO%\frontend
npm ci
npm run build
if %ERRORLEVEL% neq 0 goto :fail
cd /d %REPO%
set ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true
set ECOVISION_NEURAL_ARTIFACT_DIR=%ARTIFACT_DIR%
set ECOVISION_NEURAL_INDEX_DIR=%INDEX_DIR%
set ECOVISION_NEURAL_POLICY_PATH=%POLICY_PATH%
set ECOVISION_LOCAL_PLANT_DATASET_DIR=%DATA_ROOT%
scripts\run_web.bat
```

In CMD window 2:

```bat
cd /d %REPO%\frontend
set ECOVISION_CP06_REAL_BROWSER=true
set ECOVISION_CP06_ACCEPTANCE_IMAGE=%DATA_ROOT%\<validation relative path>
npm run test:e2e -- e2e/cp06RealArtifacts.spec.ts
if %ERRORLEVEL% neq 0 goto :fail
```

Disabled-state browser case: restart window 1 with
`set ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false` and rerun; the UI must report
`Disabled` and show no upload control.

Corrupt-artifact browser case (never against the only artifact copy):

```bat
xcopy /E /I /Y "%ARTIFACT_DIR%" "%CP06_ROOT%\corrupt_artifacts"
python -c "import pathlib; p=pathlib.Path(r'%CP06_ROOT%\corrupt_artifacts\best_model.pt'); d=bytearray(p.read_bytes()); d[len(d)//2]^=1; p.write_bytes(d)"
```

Restart window 1 with `ECOVISION_NEURAL_ARTIFACT_DIR=%CP06_ROOT%\corrupt_artifacts`,
then in window 2 run
`set ECOVISION_CP06_CORRUPT_SERVER=true` plus the Playwright command above.
The UI must report `Invalid artifacts` with no upload control. Delete
`%CP06_ROOT%\corrupt_artifacts` afterwards.

## 8. Failure handling

- `Refused/failed: Central authorization ...` — stop; the gate is working.
  Do not invent an authorization file.
- Any `SHA-256`, binding, split, inventory or bytes-differ refusal — stop and
  send the exact stderr line plus `%EVAL_OUT%\artifact_audit.json` (if present)
  to central. Never edit artifacts/manifests to make the run pass.
- Interrupted run — rerun §5 exactly; abrupt loss is recoverable only from the
  append-only records already fsynced in `%EVAL_OUT%`.
- Do not copy `heldout_predictions.jsonl`, checkpoints, indexes or images into
  Git. Only central-approved summary files may be copied to
  `results\images_neural\cp06_final_evaluation\` in a later reviewed commit.

```bat
echo CP06 RUNBOOK COMPLETE
goto :eof
:fail
echo FAILED with ERRORLEVEL %ERRORLEVEL% - see output above. Do not edit hashes to force a pass.
exit /b %ERRORLEVEL%
```
