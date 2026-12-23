# CP07-R2 Minimal A6 Clean-Export Manifest (allowlist)

Baseline: public repository `EcoVision-ML-Platform` commit
`f3690623d8249bcc54b274c9d113f6bc42c30019` ("Initial public release of EcoVision ML Platform",
344 tracked paths, read blobless from GitHub — read-only, no public writes).
Candidate: Dev starting commit `30bba940521cc9882ca09dd1a7d99d783a6bf842` (CP07) plus the
CP07-R1 hygiene commit `d5fa7dbf8a17215eb8680087763b890687bc86bf` and this CP07-R2
dependency closure.

**Exact export path count: 486** = 344 baseline paths (all preserved) +
142 A6 overlay additions. The machine-readable exact list is
**`clean_export_allowlist.txt`** (486 paths). A clean export must contain
*exactly* those paths — nothing more.

CP07-R2 closure (2 paths added byte-for-byte after isolated-tree dependency checks):
`notebooks/05_kaggle_neural_training.ipynb` (required by
`tests/neural_knowledge/model/test_cp05b_kaggle_bundle.py`) and
`docs/evidence/A6/CP02/source_quotes.csv` (required by
`tests/neural_knowledge/knowledge/test_knowledge_facts.py`). A static reference scan
plus a full isolated-tree run found no other committed-file dependencies.

## 1. Baseline preservation (344/344)

Every baseline path is preserved. Only these baseline files carry reviewed A6 content
changes (all other baseline content is byte-identical):

| Modified baseline path | Change |
|---|---|
| `README.md` | A6 final section, neural env vars, CP07-R1 setup/license hygiene |
| `backend/config.py` | Neural-knowledge settings (default OFF) + env wiring |
| `backend/main.py` | Neural router registration (gated) |
| `backend/services/predictions.py` | Neural prediction integration (gated, fail-closed) |
| `frontend/src/pages/PlantDiseasePage.tsx` | Neural Knowledge workspace integration |
| `frontend/src/services/apiClient.ts` | Neural API client methods |
| `frontend/e2e/cp04_acceptance.spec.ts` | CP05A strict-mode locator scoping (test-id) |
| `.gitignore` | CP07-R1: narrow root staging ignores (`/case_index/`, `/validation_outputs/`, `/policy_selection/`) |

**`LICENSE` (blob `e669121cd10e60f65cb1ca6294985020e6c9a00c`) and
`THIRD_PARTY_NOTICES.md` (blob `334e85cb764a21908e421e4b2ea16428e0f51544`) are preserved
byte-for-byte from the baseline blobs.** No new license is selected and no existing
notice is removed.

## 2. A6 overlay additions (142 paths)

Application source: `src/neural_knowledge/**`, `scripts/neural_knowledge/**`,
`scripts/neural_training/**`, `requirements-neural.txt`, `knowledge_base/plant_disease/facts.json`,
frontend neural workspace (`frontend/src/components/neural-knowledge/*`,
`frontend/src/types/neuralKnowledge.ts`, `frontend/src/utils/neuralKnowledge.ts`),
`scripts/run_a6_demo.bat`.

Tests: `tests/neural_knowledge/**`, `frontend/tests/neuralKnowledge.test.tsx`,
`frontend/e2e/neuralKnowledge.spec.ts`, `frontend/e2e/cp06RealArtifacts.spec.ts` (env-gated).

Final notebooks, documentation, verified aggregate evidence:
`notebooks/04_plant_neural_knowledge_base.ipynb` (final),
`notebooks/05_kaggle_neural_training.ipynb` (CP07-R2: required by the included
Kaggle-bundle tests; generic Kaggle paths only, no credentials/private inputs);
`docs/evidence/A6/CP02/source_quotes.csv` (CP07-R2: required by the included facts tests);
`docs/A6_NEURAL_KNOWLEDGE_CONTRACT.md`, `docs/A6_WINDOWS_CMD_TRAINING_RUNBOOK.md`,
`docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md`, `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`;
`docs/evidence/A6/CP06/handoff.md`; `docs/evidence/A6/CP07/**` (43 verified evidence files +
this manifest + allowlist + handoff); `models/images_neural/README.md` + `.gitignore`
(staging documentation — the directory holds no weights in Git).

Dependency completeness was checked programmatically against this exact tree: every
`src.neural_knowledge.*` import in the backend/scripts resolves to an included file;
frontend neural imports resolve; the service facts default and Notebook 04's evidence
directory are included. Notebook 04's Appendix A prose pointers to CP01/CP05
development evidence refer to Dev-only history (§3), not runtime dependencies.

## 3. Excluded from the minimal overlay (248 Dev-only paths)

Not exported (remain in Dev candidate history only):

- Historical development evidence: `docs/evidence/A2/**`, `A3/**`, `A4/**`, `A5/**` (182) and
  `docs/evidence/A6/CP01–CP05*` (38) — superseded by the CP06/CP07 handoffs included above
- `results/images_neural/**` (23: pilot training aggregates, simulated/real workflow
  screenshots incl. dataset-derived example thumbnails) and `results/images/pre_r2/**`,
  `results/images/r2_preparation/**` (5)

## 4. Locally staged artifacts — NOT exported (external only)

Operational copies live only in owner staging (`docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`).
Hashes from `artifact_inventory.json` (original Kaggle result bundle
`6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702`):

| Staged artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `models/images_neural/best_model.pt` | 16,983,403 | `ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77` |
| `case_index/case_embeddings.npz` | 19,718,930 | `b868a686bde0498a2ad73cc61e1ad1e6ea3344b56c0ac42b9544ac9e52adb86a` |
| `case_index/cases.jsonl` | 15,793,324 | `8d3010bbfe4de874475a763734a300a4d8e4bbcd79ad8981807136ca2d069552` |
| `validation_outputs/validation_cases.jsonl` | 1,756,383 | `6c9cf915f78d28ef7cb45c87405149faf81da138343c948feaa9241fe88c4ead` |
| `validation_outputs/validation_outputs.npz` | 2,849,370 | `a11d03ff342d093862f5283f85a5f45f6bfefb65f15af049ff8eec51cc55707e` |

## 5. Disabled policy candidate and validation evidence

Operational staged `policy_candidate.json` (SHA-256
`62b1d4b4889218846eabdb5c532f679da244ce4f297333ab9766a67418a25d77`,
`CANDIDATE_PENDING_CENTRAL_REVIEW`, `enabled=false`) + sibling `validation_report.json`
(`c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9`) stay external;
byte-identical evidence copies are allowlisted under `docs/evidence/A6/CP07/policy_selection/`.
The owner-local reviewed policy copy is never exported.

## 6. Must NOT be published (explicit exclusions)

Raw datasets/images · unreviewed checkpoints and any trained weights ·
case embeddings/index payloads · validation embeddings/logits · per-image held-out
predictions · private paths/credentials · Kaggle private inputs · the enabled reviewed
policy · unrelated Dev history beyond §2 · temporary/corrupt artifacts · attachment
transport files (TXT/ZIP, staging only, never committed).

## 7. Pretrained-weight provenance and unresolved licensing

- EfficientNet-B0/MobileNetV3-Small: torchvision ImageNet-1K weights (EfficientNet
  `IMAGENET1K_V1` SHA-256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`).
  torchvision code is BSD-3-Clause, but pretrained models may carry ImageNet-derived
  terms (non-commercial research/education). **Unresolved** for public redistribution
  of fine-tuned weights.
- Custom CNN: from scratch, but dataset-derived (PlantVillage, declared CC BY-SA 3.0;
  no LICENSE in upstream repo). Checkpoint/index redistribution terms unresolved.
- Baseline `LICENSE`/`THIRD_PARTY_NOTICES.md` are preserved byte-for-byte (§1); CP07-R2
  selects no new license. Recommendation stands: resolve dataset + ImageNet terms with
  the owner/central **before** any public export; until then ship code/docs/aggregate
  evidence only, artifacts staged locally per the import runbook.
