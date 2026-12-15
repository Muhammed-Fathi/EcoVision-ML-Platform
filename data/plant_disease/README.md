# A3 — Plant Disease Image Classification dataset workspace

Project 3 (A3) uses the **PlantVillage** dataset (original **RGB color** variant only):
38 plant-disease classes across 14 crop species, leaf photographs originally collected by
Mohanty, Hughes & Salathé (2016).

> **Committed artifacts:** only this README and `manifest.json` (provenance + full file
> inventory with SHA-256 digests). The image payloads stay local and are gitignored.

## Approved sources

| Field | Value |
|---|---|
| Approved primary source | https://huggingface.co/datasets/mohanty/PlantVillage |
| Official author repository | https://github.com/spMohanty/PlantVillage-Dataset |
| Paper | https://doi.org/10.3389/fpls.2016.01419 |
| Variant used | `raw/color` (original RGB) |

`huggingface.co` is **blocked** by the execution-sandbox network allowlist (confirmed by A0
and re-confirmed in CP01). The **pinned official GitHub repository** is therefore used as the
approved alternative acquisition route for the same PlantVillage dataset.

## Pinned revision

| Field | Value |
|---|---|
| Upstream repository | `https://github.com/spMohanty/PlantVillage-Dataset.git` |
| Pinned commit SHA | `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` |
| Acquisition route | `github_sparse_partial_clone` (shallow + blob-filtered + sparse checkout) |
| Transfer size | ~850 MB of color JPEGs + ~10 MB metadata (no grayscale/segmented copies) |
| Observed color images | **54,305** |
| Observed classes | **38** |
| Observed species | **14** |
| Expected brief count | ~54,306 (the pinned revision contains 54,305 color images) |

> The author repository README/HF card state ~54,306 images; the pinned commit actually
> contains 54,305 files under `raw/color`. The manifest records the observed count.

## How to acquire (reproducible)

```bash
# Auto route: probes Hugging Face, falls back to the pinned GitHub repository
python scripts/download_plant_disease.py

# Explicit pinned GitHub acquisition (sparse partial clone of raw/color + grouping metadata)
python scripts/download_plant_disease.py --source github \
    --work-dir data/plant_disease/plantvillage \
    --manifest-path data/plant_disease/manifest.json

# Owner-supplied local directory or archive (zip/tar/tar.gz/tar.bz2/tar.xz; safe extraction)
python scripts/download_plant_disease.py --source local --local-path /path/to/PlantVillage-Dataset

# Re-verify the existing manifest against the files on disk (no download)
python scripts/download_plant_disease.py --verify-only
```

The script is **idempotent**: an existing verified checkout/manifest is reused and
re-verified instead of being downloaded again.

### What is acquired (and what is not)

* Acquired: `raw/color/` (original RGB images), `leaf_grouping/leaf-map.json` and the
  author leaf-grouping sheets, `data_distribution_for_SVM/{test,train}_mapping.txt`
  (official split assignments), `README.md`, `README_HF.md`, `CITATION.cff`,
  `plant_village.py` (read only, for documenting the official `leaf_id` logic;
  **upstream code is never executed**).
* **Not** acquired: `raw/grayscale`, `raw/segmented` (derived copies of the same physical
  leaves — never independent observations), the re-encoded `data_distribution_for_SVM`
  image copies, paper figures and Slurm logs. Each exclusion and its reason is recorded in
  `manifest.json["excluded_from_acquisition"]`.

## Integrity

`manifest.json` records, for the pinned revision:

* the acquisition route, source URL and exact source revision,
* counts (images / classes / species / total bytes) and the per-class distribution,
* a **complete inventory** of every image: `relative_path`, `size_bytes`, `sha256`,
* an `inventory_digest_sha256` computed deterministically over the sorted inventory,
* grouping-metadata provenance (leaf-map and split-mapping paths, sizes, SHA-256),
* license/attribution notes and the list of excluded content.

Re-run `python scripts/download_plant_disease.py --verify-only` to recompute the digest and
compare it with the manifest. The manifest is byte-stable for unchanged content.

## License & attribution

* The dataset card (`README_HF.md`, `plant_village.py`) declares **CC BY-SA 3.0**.
* The author repository itself has **no LICENSE file** (GitHub API reports `license: None`).
* Public accessibility does **not** grant unrestricted redistribution rights. EcoVision does
  **not** redistribute the images: payloads remain local and gitignored, and only this
  README/manifest plus derived aggregate evidence are committed. Verify the upstream terms
  independently before any redistribution.

If you use this dataset, cite:

> Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based
> plant disease detection. *Frontiers in Plant Science*, 7, 1419.
> DOI: 10.3389/fpls.2016.01419

## Grouping / split metadata (summary)

The author repository provides:

* `leaf_grouping/leaf-map.json` — maps a normalized image filename key to the physical-leaf
  identifier(s) `"<ClassPrefix>:::<leaf-number>"` recorded by the authors;
* `data_distribution_for_SVM/test_mapping.txt` — the authors' held-out test assignment
  (10,547 source paths in the color dataset);
* `data_distribution_for_SVM/train_mapping.txt` — a 20% *sample* of the authors' train side
  used for their SVM experiment (`generate_data_for_SVM.py`), not the full train split.

The detailed grouping coverage audit and the leaf-group-aware split construction are
performed in `notebooks/03_plant_disease_classification.ipynb` (section 8) and recorded in
`results/images/split_summary.json`.

## R1 grouping correction and qualification

Central R1 review identified explicit `GHLB` / `GHLB_PS Leaf N[.photo] Day D`
filenames in Tomato late blight that were split across evaluation boundaries.
The R1 split conservatively groups the same series and integer leaf number
across days and decimal photo suffixes. It does not combine different series.
These are **filename-derived**, not author-verified physical-leaf identifiers;
no distinct-filename assumption establishes physical independence. The policy
was chosen from the filenames and similarity evidence, not model scores.

The corrected assignment digest is
`fdae0a093938dcc6c0436a7cc20a45a6aeb0e78587aa315c601040308d4670e3`.
The existing 21 exact-duplicate exclusions remain, leaving 54,284 images.
Detailed per-class and per-partition coverage, boundary checks, dHash/MAE
limitations, and the earlier-split investigation are in
`results/images/grouping_audit_r1.json`,
`results/images/grouping_audit_r1_baseline.json`, and
`results/images/group_sequence_audit_r1.json`. The 31 author filtered maps were
checked against the pinned aggregate; see `results/images/upstream_map_audit_r1.json`.
These audits do not rule out remaining same-leaf photographs among unverified
filename groups. The previously reported RF test result used the earlier split;
that prior exposure is not independent validation.

A subsequent R1 audit found further plausible sequences in `GH_HL`, `GHLB2`,
and `GHLB2ES` filenames that are **not** covered by the correction above. It
identified 235 sequence keys crossing a partition or CV boundary, including
97 keys crossing test versus another partition. These are inferred from names,
not verified physical-leaf identities. Their review and any justified fixed
policy remain open; the current R1 scores must be treated as provisional, not
as proof of leakage-free evaluation. See
`results/images/additional_leaf_sequence_audit_r1.json`.
