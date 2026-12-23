# Neural model artifacts (CP01/CP06)

**Status: no model is published in Git.** The owner has genuine Kaggle-trained
artifacts in a separate local Dev checkout (see
`docs/evidence/A6/CP06/handoff.md`), but this directory remains git-ignored
until central review authorises publication. The CP06 final held-out
evaluation is NOT_RUN pending central authorization.

A qualified run of `scripts/neural_training/select_model.py` writes:

| File | Content |
|---|---|
| `best_model.pt` | tensor-only `state_dict` (loaded with `weights_only=True`) |
| `metadata.json` | architecture, class map, preprocessing, score type, validation evidence, weight provenance, environment |
| `artifact_manifest.json` | SHA-256 binding of checkpoint, metadata, class map, preprocessing, split manifest and dataset revision |

These files are git-ignored until central review authorises publication.
