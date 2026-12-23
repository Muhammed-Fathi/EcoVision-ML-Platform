# CP07 — Final Closeout & Release Candidate Preparation (handoff)

Status target: **`CP07_FINAL_CLOSEOUT_READY_FOR_CENTRAL_REVIEW`**
Starting commit: `0bf6c57a4874169d15df9b4d391de192013a0985` · Branch:
`arena/48bde7ec-ecovision-ml-platform-dev` only · PR #7 remains OPEN/unmerged ·
public repository untouched. This was a documentation/evidence/release-preparation
phase: no retraining, no recalibration, no threshold changes, no held-out rerun,
no policy activation.

## 1–2. Commits

- Starting: `0bf6c57a4874169d15df9b4d391de192013a0985` (CP06-R2)
- Final: recorded in the delivery message (this handoff is part of that commit).

## 3. Evidence ZIP decoding and SHA-256 verification (§0)

- Attachment `EcoVision_A6_Final_Evidence_Transport.txt` (600,012 bytes, single-line
  Base64) read directly as a file and decoded with `base64.b64decode(..., validate=True)`
  (no whitespace repair needed) into external staging outside the repository.
- Reconstructed `EcoVision_A6_Final_Evidence.zip`: 450,007 bytes,
  **SHA-256 `e4ba8ae08089bacb9bc461c40d5d29868c7f4fa07242c64a962437cc21bce53c` —
  matches the expected digest supplied for CP07 exactly.**
- `zipfile.testzip` clean; 43 members; member-path inspection found no absolute
  paths or `..` traversal. The transport TXT and reconstructed ZIP are **not**
  committed (staging only).

## 4. Verified evidence inventory (internal cross-verification)

Every §3/§4 anchor inside the archive matched exactly:

- `policy_selection/validation_report.json` SHA-256 == `c4d8895f…abb9`
- `policy_selection/policy_candidate.json` SHA-256 == `62b1d4b4…7817`
  (disabled candidate; evidence hash == validation-report file hash)
- `case_index/case_index_manifest.json` SHA-256 == `d318827f…abe0e6` (38,513 rows)
- `metadata.json` checkpoint_sha256 == `ab704198…2077`; temperature `0.5408735256274`;
  validation accuracy/Macro-F1/balanced-accuracy equal the frozen spec values
- `final_evaluation/final_evaluation_report.json`: COMPLETED, 11,532 held-out;
  classifier accuracy `0.9952306625043358`, Macro-F1 `0.9936481449155976`; policy
  coverage `0.9980055497745404`, selective accuracy `0.9960031279867929`, 46 supported
  errors, 23 abstentions, group-aware lower bound `0.9942707648745049`;
  matched-coverage classifier accuracy `0.9962637935528716`, 43 errors — all exact
- `artifact_inventory.json` source bundle revision == training revision `2b573710…`;
  `final_evaluation/artifact_audit.json` binds evaluator commit `9fb0df1…` (CP06-R1),
  result-ZIP pin `6f252513…7702`, exact train membership, byte verification
  (11,532 images / 180,991,009 bytes)

Committed aggregate evidence: the 43 archive files under `docs/evidence/A6/CP07/`
(byte-identical copies, hash-verified). The archive contains no weights, no raw
images, no embeddings payloads, and no per-image predictions.

## 5. Notebook 04 completion

`notebooks/04_plant_neural_knowledge_base.ipynb` fully rewritten (47 cells):
§1–§23 required progression + Appendix A (historical pilots, quarantined and labelled
not-final) + Appendix B (executable evidence self-check; all anchors PASS).
Obsolete BLOCKED/NOT_RUN status removed; notebook is report-driven (stdlib + numpy +
matplotlib), opens safely, trains nothing, evaluates nothing, and contains no evaluator
invocation. Executed outputs embedded (7 plots). Notebooks 01–03 unchanged.

## 6. Metric tables and visualization inventory (Notebook 04)

Tables: dataset/split/group counts; per-class distributions; three-model full-training
validation results; tuning trials (10,859-row subset, labelled selection evidence);
model ranking (Macro-F1 → balanced accuracy → CPU latency); calibration NLL/ECE;
index facts; frozen policy + validation selection; held-out headline metrics;
lowest-F1 classes; matched-coverage comparison.
Plots (generated from committed evidence): split counts; train-per-class bars;
learning curves (validation Macro-F1 + loss, all 3 architectures); selection Macro-F1
bars with CPU latency; calibration before/after (NLL, ECE); held-out confusion-matrix
heatmap (38×38); matched-coverage accuracy bars. Genuine owner PNGs (learning curves,
confusion matrices per architecture) are also committed under
`training_evidence/<arch>/`. No Grad-CAM image is embedded (per-image diagnostics are
not committed evidence; owner-observed only — Notebook §21).

## 7. Arena-executed verification (this sandbox, synthetic/commit evidence only)

- Full backend suite: **873 passed, 29 skipped, 0 failed** (includes updated CP07
  preparation guards, 5 passed in that file)
- Frontend (fresh `npm ci`): typecheck ✓ · lint ✓ · unit **41 passed** · production build ✓
- Notebook: nbformat validation ✓ · all 47 cells compile ✓ · fresh headless
  re-execution clean (0 errors, 7 plot outputs) ✓
- Not executed in Arena (honest gaps): real-artifact API/browser suites (env-gated,
  9 skipped here), Playwright browser runs (no browser binary in sandbox),
  Windows `.bat` execution (static review only; Linux sandbox)

## 8. Owner-executed evidence (preserved distinction — not Arena results)

- Kaggle full training (Tesla T4, single-GPU protocol): 3 architectures completed;
  EfficientNet-B0 selected (owner-executed).
- Final held-out evaluation COMPLETED on owner Windows CPU under central authorization
  (owner-executed; not repeated in Arena or CP07).
- Windows acceptance: disabled-candidate API 7 passed/2 skips; reviewed-copy experimental
  API 8 passed/1 skip; Chrome browser 4 passed/1 skip + disabled PASS + disabled-browser
  1 passed + corrupted-artifact 1 passed; report integrity PASS; Python 3.11.9 CPU PASS.
  Apple Scab validation → supported (5 cases + Grad-CAM); Tomato Late Blight validation →
  uncertain (all diagnostics withheld); corrupt model/index/policy and tampered
  thresholds/evidence fail closed; disabled system prevents inference.

## 9. Protected-file verification

`git diff` vs starting commit touches only: `README.md`,
`notebooks/04_plant_neural_knowledge_base.ipynb`,
`tests/neural_knowledge/model/test_cp06_preparation.py`, plus new
`scripts/run_a6_demo.bat`, `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`, and
`docs/evidence/A6/CP07/**`. Notebooks 01–03, `models/images/`,
`data/plant_disease/manifest.json`, `results/images/split_manifest.csv`, and all
legacy artifacts are byte-unchanged (empty diff verified).

## 10. Clean-export manifest

`docs/evidence/A6/CP07/clean_export_manifest.md` + exact machine-readable
`clean_export_allowlist.txt` (732 paths) against public baseline
`f3690623d8249bcc54b274c9d113f6bc42c30019` (344 paths): 335 unchanged + 7 modified +
342 added + 48 CP07-new. Categories: application source / tests / documentation /
final notebook+aggregate evidence / staged-only artifacts (hashes listed) / disabled
policy+validation evidence / explicit must-not-publish list. Baseline `LICENSE` and
`THIRD_PARTY_NOTICES.md` are absent from Dev HEAD — flagged **central decision
required**, not silently dropped.

## 11. Windows launch and local import instructions

See `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`. Short form: stage §1 artifacts externally
(verify the four SHA-256s), `scripts\setup_web.bat` once, then
`scripts\run_a6_demo.bat` (neural OFF default) or `set ECOVISION_A6_NEURAL_MODE=true`
then the same launcher for the opt-in neural demo (disabled candidate still fails
closed at R2). Localhost-only; launcher downloads/trains/publishes nothing.

## 12. Remaining release / licensing blockers

1. Central review of this CP07 candidate; PR #7 merge remains unauthorized.
2. Repository LICENSE: baseline `LICENSE`/`THIRD_PARTY_NOTICES.md` preserved byte-for-byte (CP07-R1); any future license change is a separate owner decision.
3. PlantVillage (declared CC BY-SA 3.0) dataset-derived artifact redistribution terms
   — unresolved; case index/checkpoint are dataset-derived.
4. ImageNet-1K pretrained-weight terms (EfficientNet/MobileNet) for public
   redistribution of fine-tuned weights — unresolved (see metadata license note).
5. Production policy activation — separate central decision; candidate disabled.
6. Optional: owner rerun of real-artifact suites on the CP07 tree for completeness
   (already passed on CP06-R2 tree; code paths unchanged by CP07).

## CP07-R1 bounded release-hygiene correction (addendum)

Starting point: `30bba940521cc9882ca09dd1a7d99d783a6bf842` (CP07). Scope limited to
the five central-review hygiene items; no retraining, rerun, metric/threshold/
policy-activation changes.

1. **Launcher default OFF (hardened):** `scripts/run_a6_demo.bat` now unconditionally
   sets `ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false` and only sets it `true` when
   `ECOVISION_A6_NEURAL_MODE=true` for that launch — an inherited environment
   variable can no longer bypass the opt-in. Localhost-only binding and artifact
   checks unchanged; a neural dependency preflight (torch/torchvision import check
   with the explicit `requirements-neural.txt` install command) added.
2. **Fresh-machine setup:** README documents the optional
   `pip install -r requirements-neural.txt -c constraints.txt` path (legacy install
   remains PyTorch-free), external artifact staging, and the out-of-repo reviewed
   policy copy. Root `.gitignore` now narrowly ignores `/case_index/`,
   `/validation_outputs/`, `/policy_selection/` staging directories.
3. **Notebook wording:** tuning-subset sentence corrected (subset exclusively
   training rows; candidates scored on validation; held-out test had no role in
   training/tuning/selection/calibration/policy selection); grouped-split claims
   hedged to inferred groups without guaranteed physical-leaf independence;
   `symbolicNowledge` typo fixed. Markdown-only edits — all outputs/metrics preserved.
4. **Clean-export boundary:** baseline `LICENSE`
   (`e669121cd10e60f65cb1ca6294985020e6c9a00c`) and `THIRD_PARTY_NOTICES.md`
   (`334e85cb764a21908e421e4b2ea16428e0f51544`) restored byte-for-byte (the CP07
   §10 decision flag is resolved: preserve baseline texts, select no new license).
   Export regenerated as a **minimal dependency-complete A6 overlay: 484 paths**
   (344 baseline preserved + 140 additions); 251 Dev-only historical paths excluded
   (itemized in the manifest). Stale README "repository not created yet" corrected.
5. **Verification:** targeted launcher/config/notebook/manifest guards added and
   passing; Notebook 04 revalidated (nbformat + compile + fresh execution clean);
   frozen artifacts/scientific values/legacy models/datasets/notebooks 01–03
   unchanged (empty protected diff).

## 13. Confirmations

No unauthorized training, held-out evaluation, policy activation, branch merge,
central/main changes, or public release occurred in CP07. No owner weights, case
indexes, raw images, enabled policy, credentials, or transport files were committed.
Stop here for central review.
