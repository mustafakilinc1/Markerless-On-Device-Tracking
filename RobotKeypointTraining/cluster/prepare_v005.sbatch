#!/bin/bash
#SBATCH --job-name=prepare_v005
#SBATCH --output=datasets/synthetic/v005/prepare_stdout_%j.log
#SBATCH --error=datasets/synthetic/v005/prepare_stderr_%j.log
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00

# CPU-only dataset-prep job for v005: flatten the part_NNNN shards into the
# flat images/labels/masks layout dataset.py expects, then build+hash the
# dataset manifest. Per CLUSTER_TRAINING_GUIDE.md, this kind of bulk
# file-count-bound work (2.9M files) does not belong on a login node.

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "$PROJECT_ROOT"

module purge
module load python/3.11.11
# No venv activation: flatten_sharded_dataset.py and build_dataset_manifest.py
# are stdlib-only (hashlib/json/pathlib), and .venv is currently being rebuilt
# from scratch in a separate job (cluster/build_env.sbatch) after the /scratch
# purge wiped its library files. Don't take a dependency on it here.

DATASET_ROOT="$PROJECT_ROOT/datasets/synthetic/v005"

echo "[prepare_v005] flattening part_NNNN shards..."
python scripts/flatten_sharded_dataset.py "$DATASET_ROOT"

if [[ ! -f "$DATASET_ROOT/manifest.json" ]]; then
  echo "[prepare_v005] writing seed manifest.json..."
  python - "$DATASET_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
(root / "manifest.json").write_text(json.dumps({
    "schema_version": 1,
    "dataset_id": "synthetic-v005",
    "kind": "synthetic",
    "version": "v005",
    "status": "pending",
    "notes": ("Unity-generated raw synthetic lineage (part_NNNN-sharded package, "
              "flattened by scripts/flatten_sharded_dataset.py). See "
              "generation_manifest.json for Unity generation parameters. Run "
              "scripts/build_dataset_manifest.py to fill in hashes."),
}, indent=2) + "\n", encoding="utf-8")
PY
fi

echo "[prepare_v005] building + hashing dataset manifest (this reads all file content)..."
python scripts/build_dataset_manifest.py "$DATASET_ROOT"

echo "[prepare_v005] done."
