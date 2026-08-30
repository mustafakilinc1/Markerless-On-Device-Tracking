# Dataset catalog

Datasets live outside individual training iterations. A run records the dataset ID
and the SHA-256 of its `manifest.json`; it never copies images or labels into `runs/`.

## Active datasets

| ID | Purpose | Path | Holdout access |
|---|---|---|---|
| `synthetic-v001` | Synthetic training and validation | `datasets/synthetic/v001/` | Not applicable |
| `real-v001` | Real fine-tuning, validation, and frozen holdout | `datasets/real/v001/` | `scripts/evaluate.py` only |

Large image, label, background, and QA directories are intentionally ignored by Git.
Commit manifests, split definitions, and documentation. Never change the contents of a
published version in place; create `v002`, update its manifest, and point a later run at it.

`scripts/build_dataset_manifest.py` refreshes counts and content hashes after a dataset
is created or transferred. A run should not be submitted while its manifest status is
`needs_refresh`.
