# A6 CP07 — Owner-Local Import & Demo Runbook (Windows CMD)

Purpose: run the complete EcoVision system (legacy Tasks 1–3 + A6 Neural Knowledge Base)
on the owner machine using the **genuine externally staged artifacts**. Nothing here
trains, downloads, publishes, or activates a policy. The neural feature default stays
**OFF**; enabling it is an explicit per-launch opt-in. The staged policy candidate
remains disabled — supported decisions in the service require a separate central
activation decision (the reviewed copy used in owner-local experimental acceptance
stays outside this repository and is never committed).

## 1. Expected external staging layout

Stage the byte-identical artifacts extracted from the original Kaggle result bundle
(SHA-256 `6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702`) here
(defaults used by `scripts\run_a6_demo.bat`; all overridable by env var):

```text
%REPO%\models\images_neural\
  metadata.json  best_model.pt  artifact_manifest.json      (selected EfficientNet-B0)
%REPO%\case_index\
  cases.jsonl  case_embeddings.npz  case_index_manifest.json (train-only index)
%REPO%\policy_selection\
  policy_candidate.json  validation_report.json              (disabled candidate + sibling evidence)
```

Frozen identities to verify after staging (SHA-256):

```text
model (best_model.pt)      ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77
index manifest             d318827f93317da2b4e98428592971fc3f753c7c063a81925a9c70801fabe0e6
validation report          c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9
disabled policy candidate  62b1d4b4889218846eabdb5c532f679da244ce4f297333ab9766a67418a25d77
```

```bat
certutil -hashfile "%REPO%\models\images_neural\best_model.pt" SHA256
certutil -hashfile "%REPO%\case_index\case_index_manifest.json" SHA256
certutil -hashfile "%REPO%\policy_selection\validation_report.json" SHA256
certutil -hashfile "%REPO%\policy_selection\policy_candidate.json" SHA256
```

Any mismatch = wrong/corrupt staging. Stop; do not edit files to force a pass.
The backend re-verifies every hash at startup and fails closed (`invalid`) otherwise.

## 2. One-time environment (if not already prepared)

```bat
cd /d %REPO%
scripts\setup_web.bat
```

This creates `.venv`, installs Python + npm dependencies, builds `frontend\dist`,
and verifies the three legacy model artifacts. It downloads no A6 artifacts.

## 3. Legacy demo (neural OFF — default)

```bat
cd /d %REPO%
scripts\run_a6_demo.bat
```

Open `http://127.0.0.1:8000/`. The Plant Disease page shows the classical scanner;
the Neural Knowledge workspace reports `Disabled` with no upload control. This is
the shipped default.

## 4. Neural demo (explicit opt-in, candidate still disabled)

```bat
cd /d %REPO%
set ECOVISION_A6_NEURAL_MODE=true
set ECOVISION_LOCAL_PLANT_DATASET_DIR=<PATH_TO_PLANTVILLAGE_RAW_COLOR>
scripts\run_a6_demo.bat
```

Behavior with the genuine disabled candidate: status shows components `ok`, but every
prediction returns `unavailable` at reasoning rule R2 (policy unreviewed) with all
diagnostic channels withheld. That fail-closed result is correct — it proves the
artifacts loaded and verified while production activation remains a separate central
decision. `ECOVISION_LOCAL_PLANT_DATASET_DIR` (optional) enables local case thumbnails.

Custom staging locations (all optional):

```bat
set ECOVISION_NEURAL_ARTIFACT_DIR=<PATH>
set ECOVISION_NEURAL_INDEX_DIR=<PATH>
set ECOVISION_NEURAL_POLICY_PATH=<PATH>\policy_candidate.json
```

## 5. Failure handling

- `Refusing non-localhost bind host` — the launcher is localhost-only by design.
- `[ERROR] Missing staged A6 artifact: ...` — stage per §1; nothing was downloaded.
- UI state `Invalid artifacts` — a hash/binding check failed inside the backend.
  Send the exact status payload to central; never edit staged files to force a pass.
- UI state `Disabled` with neural mode requested — check `ECOVISION_A6_NEURAL_MODE=true`
  was set in the *same* CMD window before launching.

## 6. What never to commit

Model weights, case index payloads, validation embeddings/logits, per-image held-out
predictions, the reviewed policy copy, raw images/datasets, and any private paths or
credentials. The clean-export allowlist (`docs/evidence/A6/CP07/clean_export_allowlist.txt`)
is the only publication boundary; everything in §1 stays external to Git.
