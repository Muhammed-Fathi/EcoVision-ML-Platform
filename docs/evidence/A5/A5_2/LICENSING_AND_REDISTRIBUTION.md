# EcoVision A5.2 — Licensing, Redistribution & Dependency Advisory Review

> This document records factual license metadata verified in repository manifests and dependency audits. It does **not** select a repository software license on behalf of the owner and does **not** constitute legal advice.

## 1. Raw Dataset Terms vs. Trained Model Artifact Redistribution

Raw dataset availability **does not automatically grant unrestricted redistribution rights** to raw payloads or to trained model weights derived from those datasets.

| Project | Dataset & Provenance | Authoritative License / Terms Recorded | Raw Payload in Release? | Derived Model Artifact (`models/*/best_model.joblib`) Status |
|---|---|---|---|---|
| **A1** | Beijing Multi-Site Air-Quality Data (UCI ID 501, DOI `10.24432/C5RK5G`) — S. Chen (2019); Zhang et al. (2017) | **CC BY 4.0** (confirmed centrally against official UCI page; mirror transport recorded in `data/air_quality/manifest.json`) | **NO** | `models/regression/best_model.joblib` (`50,036,225` B). Attribution required under CC BY 4.0; owner should confirm whether any mirror-specific caveats apply before external distribution. |
| **A2** | UCI Covertype (UCI ID 31, DOI `10.24432/C50K5N`) | **CC BY 4.0** (recorded in `data/forest_cover/manifest.json`) | **NO** | `models/classification/best_model.joblib` (`14,088,049` B). Attribution required under CC BY 4.0. |
| **A3** | PlantVillage (`raw/color`, `mohanty/PlantVillage`, DOI `10.3389/fpls.2016.01419`) — Mohanty, Hughes & Salathé (2016) | **CC BY-SA 3.0** declared on the Hugging Face dataset card (`README_HF.md` and `plant_village.py`); **NO `LICENSE` file exists in the author GitHub repository** (`spMohanty/PlantVillage-Dataset`, API reports `license: None`) | **NO** | **UNRESOLVED OWNER DECISION:** `models/images/best_model.joblib` (`90,406,263` B) is trained on PlantVillage images. Because ShareAlike (`CC BY-SA 3.0`) terms and missing author-repo `LICENSE` metadata create ambiguity, **do NOT assume unrestricted redistribution rights** for the trained image model weights. Owner must independently confirm redistribution/ShareAlike obligations before making `EcoVision-ML-Platform` public. |

## 2. Unresolved Owner Decisions Before Public Publication

1. **Software license selection:** No root `LICENSE` file exists in `EcoVision-ML-Platform-Dev`. The repository owner must explicitly choose the software license (and verify compatibility with all third-party libraries and any ShareAlike obligations). Arena has **not** invented or added a `LICENSE` file.
2. **PlantVillage-derived model weights (`models/images/best_model.joblib`):** Decide whether to redistribute weights publicly with appropriate attribution/ShareAlike verification, restrict the clean repository to academic/private submission, or distribute training reproduction scripts without the PlantVillage-derived binary artifact.
3. **Immutable provenance file exception (`validation_confidence_report.json`):** `docs/evidence/A5/CP02/local_qualification/validation_confidence_report.json` is cryptographically bound by SHA-256 (`3582336b...`) inside `uncertainty_policy_candidate.json` and checked at runtime by `backend/services/uncertainty.py`. It contains the owner's local Windows path inside historical metadata. Preserving it byte-for-byte is required for policy binding integrity; owner should confirm comfort before public release.

## 3. Dependency Security Advisories

- **Fresh production audit (`npm audit --omit=dev --json`, executed `2026-12-15` in `frontend/`):**
  - Total runtime advisories: **`2`** (`info: 0, low: 0, moderate: 1, high: 1, critical: 0`)
  - `react-router` (**high**): fix requires semver-major breaking upgrade to `react-router-dom@7.18.7`
  - `react-router-dom` (**moderate**): fix requires semver-major breaking upgrade to `react-router-dom@7.18.7`
- **Deployment limitation:** EcoVision uses client-side static routing only (no SSR, no React Router actions/loaders, localhost single-port binding `127.0.0.1:8000`). Do **not** expose the app to the public internet without evaluating/upgrading `react-router-dom` and auditing dev dependencies (`docs/evidence/A4/UX05/browser_and_audit.txt` records the carried-forward full dev+prod baseline of 17 advisories; full dev-tree registry query timed out at 45s in this sandbox).
- **Python dependencies:** `.venv/bin/python -m pip check` passed cleanly (`No broken requirements found.`). Dependency resolution is pinned via `requirements.txt` and `constraints.txt`.
