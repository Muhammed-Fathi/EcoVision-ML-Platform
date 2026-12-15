# A3 handoff — Plant disease image classification

## Provenance and scope

- Branch: `arena/0fe305ab-ecovision-ml-platform-dev`; base: `59796baab6d58ab2446d5c07f5fc2b4db4c29fa4`.
- Training source: `8c2651d98c7e59850c43599b61587572b72818f5`. Artifact publication revision is recorded by the commit containing these files rather than as an impossible self-reference.
- Dataset: official PlantVillage GitHub color variant, revision `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`.
- Manifest inventory SHA-256: `2ffd30e9502df7518ccf0481c6f6aa82ac8f478a538c8a27e48967abef7300ae` (as stored in the manifest). 54,305 source images, 38 classes, 14 species; 54,284 eligible after 21 duplicate exclusions. Raw images are not committed. License information and attribution: `data/plant_disease/README.md`.

## Method and observed metrics

Train fit / validation / test: 38,656 / 4,322 / 11,306; group-safe tuning subset 10,890, 3 CV folds. Groups reconstructed from the author leaf map where available, with documented filename-derived groups otherwise. Scaling and PCA occur inside fitted training pipelines. The three families are LinearSVC, RandomForestClassifier and KNeighborsClassifier. `tuning_results.csv` records all candidates; `model_comparison.csv` records validation metrics. The validation macro-F1 rule selected the random forest (200 trees, max depth 24, minimum leaf size 1); it was **not refitted** on validation. Its train-fit model was evaluated once on test.

| Metric | Validation | Held-out test |
|---|---:|---:|
| Accuracy | 0.811893 | 0.796568 |
| Macro F1 | 0.708333 | 0.704228 |
| Balanced accuracy | 0.677222 | 0.678543 |
| Weighted F1 | 0.795977 | 0.778614 |

The artifact is `models/images/best_model.joblib`, 90,926,621 bytes, SHA-256 `1f0ac6c4f2fecc5c7dae4043d7d22312bd1643125a9e2a928821d52e1d240f14`. Metadata records features, mappings, metrics and inference contract. The artifact is below GitHub's 100 MB individual-file limit, but is a large binary and may prompt GitHub's 50 MB warning.

## Verification

- `.venv/bin/python -m pytest -q`: 112 passed.
- `.venv/bin/python -m pip check`: no broken requirements.
- `.venv/bin/python scripts/check_environment.py`: 58/58 passed.
- Two image paths produced matching full predictions in a fresh Python process (`results/images/demo_examples.json`). Class probabilities come from `predict_proba`, aligned to model classes.
- Notebook cells through training, test evaluation and export were executed in the initial kernel. That process stopped during the final fresh-process inference parity step; this step was recovered in a fresh kernel after reconstructing split indices, without repeating held-out evaluation. Outputs from both executions are retained and the notebook notes the recovery. A full uninterrupted clean-kernel rerun of the final notebook remains unverified. Cleanup was added before the parity step to reduce memory pressure, but its effectiveness in an uninterrupted run has not been verified.

## Limitations and review

PlantVillage is laboratory-style imagery; performance does not establish field generalisation and is not a diagnosis or treatment recommendation. Only 78.31% of eligible images have verified or verified-alias leaf grouping; the remaining 11,776 use derived filename groups, so residual same-leaf leakage is possible. Independent review should assess grouping, data licensing, metrics, and runtime/memory requirements. No external field validation was performed.

Reacquire inputs with `python scripts/download_plant_disease.py --source github`, install pinned dependencies, then execute `notebooks/03_plant_disease_classification.ipynb` from the repository root using the local Python kernel; this is computationally expensive. Test evaluation is intended once per training run, only after validation-based selection. No raw payloads or caches are included.

FINAL_DISPOSITION=A3_PENDING_INDEPENDENT_REVIEW
