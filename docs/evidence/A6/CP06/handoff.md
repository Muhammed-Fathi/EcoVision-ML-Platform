# CP06 — Real-artifact acceptance & final evaluation preparation

Status: **preparation complete for central review. Final held-out evaluation
NOT_RUN.** No owner artifact is published in Git, the production policy is
not activated, PR #7 is not merged, and central/main/public are untouched.

## Starting point and owner-reported evidence

Starting HEAD: `2b573710d341a24b160e1a4388e89b99da34b3be` (CP05B-R2).

Owner-reported genuine execution (recorded as supplied evidence, not
recomputed in this sandbox): all three full Kaggle runs completed;
EfficientNet-B0 selected by the predeclared validation Macro-F1 ranking;
validation accuracy 0.9983486671; validation Macro-F1 0.9975559410;
train-only index 38,513 cases / 13,039 leaf groups; selected validation
policy coverage 0.9995281906, accuracy 0.9985839037, group-aware lower bound
0.9964337746; policy k=5, min_agreement=3, min_score=0.65,
min_similarity=0.65; temperature 0.5408735256274; score type
temperature_scaled_softmax. Owner Windows CPU verification was reported as
passing for artifact/index loading, real validation-image prediction,
128-d embeddings, five same-class retrieved cases, policy-evidence
verification, R7–R10, authentic Grad-CAM and fail-closed handling of the
unapproved policy.

Artifact identities (SHA-256):

| Artifact | SHA-256 |
|---|---|
| Model | `ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77` |
| Index manifest | `d318827f93317da2b4e98428592971fc3f753c7c063a81925a9c70801fabe0e6` |
| Validation report | `c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9` |
| Result ZIP | `6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702` |

## Evaluator (`src/neural_knowledge/evaluation/heldout.py` + CLI)

- **Central gate.** Test rows are selectable only through
  `select_authorized_heldout_rows`, which requires a
  `HeldoutAuthorization` loaded from a central JSON record
  (`CP06_FINAL_HELDOUT_EVALUATION_ONLY`) binding model/index/validation-report/
  split hashes and the evaluator commit. Existing seals
  (`rows_for_split("test")`, training/dataset guards) are unchanged/tested.
  The CLI refuses `--evaluate-heldout` without `--authorization-file` before
  any test-row selection. There is no `--allow-unqualified` bypass.
- **Audit-only mode** verifies fail-closed model loading, pinned split +
  inventory digest/source, complete train-only index identity and every
  indexed image hash, the disabled candidate against exact validation-report
  bytes (`verify_validation_evidence`), optional expected artifact/result-ZIP
  hashes, and training source provenance — reading **no** held-out bytes.
- **Authorized evaluation** re-checks authorization bindings, selects exactly
  the fixed 11,532 held-out rows, verifies **every** held-out image size and
  SHA-256 against the approved inventory, then runs batched inference.
  Per-batch append-only JSONL records are fsynced with a binding state file;
  rerunning the identical command resumes (including adoption of fsynced
  batches after a state-write crash window and truncation of only a torn
  final append). Mismatched bindings refuse resume.
- **Frozen protocol.** No retraining, recalibration, threshold retuning,
  split change, or test-derived index rebuild. Retrieval uses the frozen
  train-only index; `measure_evidence`/`weigh_evidence` apply R7–R10 offline.
  Reports label this `frozen_threshold_policy` and never claim production
  activation.
- **Metrics.** Classifier accuracy/balanced accuracy/macro precision/recall/F1,
  weighted F1, per-class precision/recall/F1/support and 38×38 confusion
  matrix; frozen-policy coverage, selective accuracy, errors/abstentions and
  abstention rate; per-true-class supported/abstained/selective table;
  R7–R10 failure counts; classifier-only at matched coverage (score ranking,
  case_id tie-break). Group-aware bounds reuse the exact shared estimator
  extracted to `src/neural_knowledge/knowledge/uncertainty.py`
  (`cluster_robust_logit_wald`, Wilson screening fallback named), now shared
  by `select_policy.py` and CP06 with no behaviour change.

## Real-artifact acceptance harnesses (prepared, not executed here)

- Backend: `tests/neural_knowledge/service/test_cp06_real_artifacts.py` —
  env-gated (`ECOVISION_CP06_*`); disabled-by-default, candidate fail-closed,
  supported and uncertain image cases (the latter two require a centrally
  REVIEWED+enabled policy file plus owner-chosen images), and corrupt
  model/index/policy copies. Skipped in this sandbox (6 skipped).
- Browser: `frontend/e2e/cp06RealArtifacts.spec.ts` — env-gated
  (`ECOVISION_CP06_REAL_BROWSER`); truthful disabled/missing/invalid/limited/
  ready state, acceptance-image invariants, supported (5 cases + Grad-CAM
  224px) and uncertain withholding cases, and a corrupt-server case. Listed
  by Playwright (18 tests total) but **not executed** here (no browser/real
  server in sandbox).

## Notebook 04 and docs

- Notebook 04 gained a CP06 addendum (§13): owner-reported identities/metrics
  labelled as supplied evidence, policy remains disabled, final held-out
  **NOT_RUN**, and an inert conditional cell that displays NOT_RUN unless an
  authorized `final_evaluation_report.json` is present — after verifying its
  bindings/counts before showing metrics.
- `docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md` gives exact Windows CMD steps:
  clean CP06 checkout/env, result-ZIP + inventory verification, audit-only
  preflight, central authorization template, authorized CPU evaluation with
  resume, and real-artifact API/browser acceptance incl. disabled/corrupt
  server cases. The training runbook now points to it.
- `models/images_neural/README.md` now states owner artifacts exist only in a
  separate local checkout and remain unpublished/ignored.

## Verification evidence (sandbox, synthetic fixtures only)

- Targeted CP06: **12 passed, 6 skipped** (evaluator authorization/audit/
  byte-verify/resume/metrics, preparation guards; real-artifact API suite
  skipped without owner env).
- Full backend suite: **862 passed, 26 skipped, 0 failed**.
- Frontend: typecheck ✓, lint ✓, unit **41 passed**, build ✓,
  `playwright test --list` lists the 5 CP06 browser tests (not executed).
- Protected legacy files untouched by this diff (notebooks 01–03,
  `models/images/`, dataset/split manifests).

## Exact owner execution order

1. Follow runbook §1–§3 (audit-only) on a clean CP06 checkout; send
   `artifact_audit.json` to central if anything refuses.
2. Central reviews this commit and issues `central_authorization.json`
   (§4 template) binding the CP06 commit SHA.
3. Run runbook §5 exactly; on interruption rerun the identical command.
4. Run §6/§7 acceptance harnesses. Supported/uncertain-specific cases stay
   skipped until central activation of the policy and owner-chosen images.
5. Return `final_evaluation_report.json` + CSVs to central; do not commit
   predictions, artifacts, indexes or images.

## CP06-R1 bounded corrections (addendum)

Starting point: `20d4f18d29f90797812b6f9c1328f9fd286b3a9b` (CP06). Scope was
limited to the five central-review evaluator corrections; trained weights,
calibration, thresholds, datasets, split, metric definitions and legacy
behaviour are unchanged. Final held-out evaluation remains **NOT_RUN** and
no held-out bytes were accessed.

1. **Pinned-split shadowing fixed.** The audit parameter was renamed to
   `enforce_pinned_split_manifest`; `require_pinned_split_manifest` again
   denotes only the imported contract function. New regression tests drive
   the real CLI `main()` audit path (unpinned split refuses cleanly with
   exit 2 instead of crashing; pinned audit-only completes with NOT_RUN).
2. **Disabled candidate + exact membership enforced.** The audit requires
   status `CANDIDATE_PENDING_CENTRAL_REVIEW`, `enabled=false` and no review
   record, and proves exact train-index membership (indexed paths equal
   the complete train split; missing/extra cases refuse) instead of
   trusting the `complete_train_split` marker.
3. **Actual-HEAD/clean-tree gate.** Authorization (evaluation or audit-only
   with a file) binds to the actual readable `git rev-parse HEAD`;
   `--expected-evaluator-commit` may restate HEAD but never substitute for
   it, and unreadable git state (`None`) refuses exactly like a dirty tree.
4. **Resume prefix hash verified.** Stored `predictions_sha256` must equal
   the hash of exactly the first `completed_images` record lines before
   any lagging-state adoption; tampered acknowledged prefixes and
   internally inconsistent state refuse. Torn-append and interrupted-write
   (torn final batch beyond an acknowledged prefix) regression tests added.
5. **Frozen calibration + result-bundle identity bound end-to-end.**
   Validation-report `score_type`/`temperature` must equal the frozen model
   calibration; artifact-manifest bindings must equal frozen metadata; the
   optional authorization `result_zip_sha256` pin is verified against
   `--result-zip` in audit and carried through evaluation binding/state/
   report (a pin without a ZIP path refuses).

Verification (sandbox, synthetic fixtures only): targeted CP06
**23 passed, 6 skipped** (real-artifact API suite env-gated/skipped);
full backend suite **873 passed, 26 skipped, 0 failed**. Protected legacy
files are absent from this diff.

Corrected Windows audit-only instructions: runbook §1–§3 commands are
unchanged; the §3 audit now additionally proves the exact disabled
candidate, exact train membership, frozen calibration identity and
manifest bindings (§3 CP06-R1 paragraph). Central's §4 record must now
also pin `result_zip_sha256`
(`6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702`), and
§5 passes `--result-zip "%RESULT_ZIP%"` so the verified bundle identity
binds the evaluation. Do not run §5 until central authorizes the CP06-R1
evaluator commit.

## CP06-R2 bounded real-artifact acceptance correction (addendum)

Starting point: `9fb0df1a877b4e8fa9aa2f762144390ccb6c68c7` (CP06-R1). Owner
Windows real-artifact acceptance on that commit reported **3 passed,
2 skipped, 1 failed**: `test_corrupt_index_and_policy_fail_closed`
appended a trailing ASCII space to the policy JSON and expected status
`invalid`. Trailing JSON whitespace is syntactically valid, and the loader
intentionally loads an unreviewed candidate while reasoning stays
fail-closed — so the test, not the service, was wrong. Corrections in
`tests/neural_knowledge/service/test_cp06_real_artifacts.py` only (no
runtime/reasoning changes; corrupt model/index cases unchanged):

- Policy corruption now truncates the JSON mid-object (genuinely malformed)
  and asserts `invalid` plus fully withheld diagnostics.
- New threshold-integrity test: exact sibling `validation_report.json`
  copied beside a policy copy whose selected threshold was modified only
  in the copy (evidence hash still matches the untouched report) — the
  service rejects the policy as `invalid` and withholds diagnostics.
- New modified-report test: valid-JSON report bytes tampered against the
  policy's original `validation_evidence_sha256` — rejected `invalid`,
  diagnostics withheld.
- New whitespace test: trailing JSON whitespace loads the candidate
  (component `ok`) but does **not** activate it; decision remains
  `unavailable` with diagnostics withheld.

Execution distinction: the real-artifact file is env-gated and was
**skipped in Arena** (9 skipped; execution is owner-local). Synthetic
CP05B loader tests covering the same rejection paths passed here
(7 passed in targeted run). Full backend suite in Arena:
**873 passed, 29 skipped, 0 failed**.

### Owner-reported final held-out evaluation (not Arena execution)

The owner reported the authorized final held-out evaluation COMPLETED on
the owner Windows machine (11,532 test images). Arena did not execute or
repeat it, and CP06-R2 authorizes no rerun. Owner-reported numbers:

| Measure | Value |
|---|---|
| Classifier accuracy | 0.9952306625043358 |
| Classifier Macro-F1 | 0.9936481449155976 |
| Frozen policy accuracy (coverage 0.9980055497745404) | 0.9960031279867929 |
| Frozen policy abstentions | 23 |
| Frozen policy supported errors | 46 |
| Matched-coverage classifier accuracy | 0.9962637935528716 |
| Matched-coverage classifier errors | 43 |

Explicitly: at matched coverage the classifier made fewer errors (43) than
the frozen policy's supported errors (46). No claim is made that the
knowledge policy outperforms the classifier at matched coverage. The
policy remains the disabled candidate; nothing was activated.

## Remaining blockers

- Central review + authorization record (evaluator commit binding).
- Genuine final held-out evaluation — owner-reported COMPLETED (see CP06-R2
  addendum); not executed or repeated in Arena, and no rerun is authorized.
- Policy activation (separate central decision; candidate still disabled).
- Real-artifact API/browser execution on the owner machine (harnesses ready).
- Any production/public release or PR #7 merge remains unauthorized.
