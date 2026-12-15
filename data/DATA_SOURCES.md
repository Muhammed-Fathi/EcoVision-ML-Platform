# EcoVision — Dataset Sources (A0 Foundation Record)

This document records the **approved dataset candidates** for the EcoVision ML Platform.
It is a foundation-level source record, not a completed data-acquisition or verification report.

> **Status:** A0 foundation documentation. No dataset payloads are committed in this session.
> Actual file counts, schema checks, license confirmation, checksums/hashes, and redistribution
> decisions must be verified by the corresponding implementation session (A1/A2/A3) before
> training acceptance or any redistribution.

## Governance Rules

- Use only the approved dataset candidates below unless central approval explicitly authorizes a substitution.
- Do not commit raw dataset payloads, downloaded archives, extracted caches, or temporary files to Git.
- Each implementation session must provide:
  - a dataset acquisition script (project-owned),
  - a provenance and checksum manifest,
  - a before/after data quality report,
  - training/validation/test split counts,
  - and evidence that the acquired data matches the approved source.
- Verify redistribution rights/license terms independently before publishing any dataset-derived artifact.
- Preserve verified datasets for academic submission using the documented local/external storage strategy.

## A1 — Air Pollution Forecasting (Regression)

| Field | Value |
|---|---|
| Project | A1 — Air Pollution Forecasting |
| Task | Structured regression (supervised) |
| Approved dataset | Beijing Multi-Site Air Quality Dataset |
| Official source | UCI Machine Learning Repository |
| Official URL | https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data |
| Expected raw records | 420,768 (as stated in the approved project brief; must be verified on acquisition) |
| Expected raw layout | Multi-site hourly air-quality observations (12 sites, 2013-2017) with meteorological variables; verify exact files/columns during A1 |
| Target / framing | Regression target to be finalized and documented in A1 (e.g., PM2.5 forecasting) based on verified schema |
| Local workspace path | `data/air_quality/` (payloads gitignored; keep manifest/README only) |
| Acquisition owner | A1 implementation session |
| Verification status | **PENDING** (not acquired/verified in A0) |

**A1 required verification (deferred):** download source archive, record archive/file hashes (SHA-256), confirm record count, confirm columns/units/time range, confirm missing-value profile, document license/terms, and record acquisition command/log.

## A2 — Forest Cover Classification (Structured Classification)

| Field | Value |
|---|---|
| Project | A2 — Forest Cover Classification |
| Task | Structured multiclass classification (supervised) |
| Approved dataset | Covertype Dataset |
| Official source | UCI Machine Learning Repository |
| Official URL | https://archive.ics.uci.edu/dataset/31/covertype |
| Expected raw records | 581,012 (as stated in the approved project brief; must be verified on acquisition) |
| Expected raw layout | 54 cartographic attributes + `Cover_Type` target (7 classes); verify exact schema during A2 |
| Target / framing | `Cover_Type` multiclass classification (7 forest cover types) — confirm against acquired data |
| Local workspace path | `data/forest_cover/` (payloads gitignored; keep manifest/README only) |
| Acquisition owner | A2 implementation session |
| Verification status | **PENDING** (not acquired/verified in A0) |

**A2 required verification (deferred):** download source data, record hashes (SHA-256), confirm record count (581,012), confirm 54 features + target, confirm class distribution, document license/terms, and record acquisition command/log.

## A3 — Plant Disease Image Classification (Image Classification)

| Field | Value |
|---|---|
| Project | A3 — Plant Disease Image Classification |
| Task | Unstructured image multiclass classification (supervised) |
| Approved dataset | PlantVillage Dataset |
| Official source | Hugging Face dataset mirror (`mohanty/PlantVillage`) — original PlantVillage project is the underlying source; document both in A3 |
| Official URL (approved) | https://huggingface.co/datasets/mohanty/PlantVillage |
| Expected original color images | Approximately 54,306 (as stated in the approved project brief; must be verified on acquisition) |
| Expected classes | 38 (as stated in the approved project brief; must be verified on acquisition) |
| Expected layout | Color plant leaf images organized by crop/disease class; verify exact split/class names during A3 |
| Local workspace path | `data/plant_disease/` (payloads gitignored; keep manifest/README only) |
| Acquisition owner | A3 implementation session |
| Verification status | **PENDING** (not acquired/verified in A0) |

**A3 required verification (deferred):** acquire via documented script (Hugging Face `datasets` or verified manual download), record source revision/snapshot, record hashes, confirm image count and class count, confirm class names/label mapping, inspect corrupted/unreadable images, document license/terms and redistribution constraints, and record acquisition command/log.

## Cross-Project Data Handling Notes

- **No substitution:** Do not substitute datasets without central approval.
- **No fake data:** Do not create synthetic "stand-in" datasets presented as the approved sources.
- **Reproducibility:** Every acquisition script must write a machine-readable manifest (source URL, access date, revision/etag where available, SHA-256 hashes, file sizes, observed counts).
- **Storage:** Large/raw files stay local or in approved external storage; Git tracks only lightweight docs/manifests/keepers.
- **Academic submission:** Verified datasets must be preserved for academic submission per instructor/course rules.

## A0 Evidence

A0 does not download or verify dataset payloads. A0 only records the approved candidates and the
verification contract that A1/A2/A3 must satisfy. See `docs/evidence/A0/` for foundation evidence.
