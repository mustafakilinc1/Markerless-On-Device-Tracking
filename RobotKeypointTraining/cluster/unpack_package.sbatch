#!/bin/bash
#SBATCH --job-name=unpack_pkg
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=unpack_pkg_%j.log
#SBATCH --error=unpack_pkg_%j.log

# Make a Unity-generated packages/<id>/ bundle (part_NNNN-sharded tar volumes) ready for
# training, without changing its content:
#   1. verify every volume against <id>.volumes.sha256 and write a ready manifest
#      fingerprinted by the package (nothing is extracted if any volume is bad);
#   2. in parallel:
#      a. extract to datasets/synthetic/<id>/ already flattened (images/part_NNNN_<stem>.png),
#         the shared-storage fallback copy — same names stage_datasets.sh produces;
#      b. stage the package onto node-local disk exactly as training does and build the
#         train/val split cache (.split_groups.json) there;
#      c. copy the package to durable /projects storage and verify it;
#   3. check file counts against the package index and install the split cache.
# Usage (from the repo root): sbatch cluster/unpack_package.sbatch v007

set -euo pipefail
export PYTHONUNBUFFERED=1
ID=${1:?usage: sbatch cluster/unpack_package.sbatch <package-id>}
ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "$ROOT"
module purge
module load python/3.11.11
source .venv/bin/activate
export RKT_REPO_ROOT="$ROOT"

PKG="packages/$ID"
DS="datasets/synthetic/$ID"
ARCHIVE="${RKT_ARCHIVE_ROOT:-/projects/<group>/anonuser/RobotKeypointTraining/packages}/$ID"
INDEX="$PKG/$ID.volumes.json"
SUMS="$PKG/$ID.volumes.sha256"
[[ -f "$INDEX" && -f "$SUMS" ]] || { echo "missing $INDEX or $SUMS" >&2; exit 1; }
FRAMES=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["frames"])' "$INDEX")
if [[ -e "$DS/manifest.json" ]] || compgen -G "$DS/images/*" >/dev/null; then
  echo "$DS already populated; refusing to overwrite an existing dataset version." >&2
  exit 1
fi
mkdir -p "$DS/images" "$DS/labels" "$DS/masks"
echo "[unpack] $ID: $FRAMES frames, $(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["volumes"]))' "$INDEX") volumes  ($(date +%T))"

# ---- 1. verify + fingerprint -------------------------------------------------------------
python - "$DS" "$ID" "$INDEX" <<'PY'
import json, sys
from pathlib import Path
ds, pid, index = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
(ds / "manifest.json").write_text(json.dumps({
    "schema_version": 1, "dataset_id": f"synthetic-{pid}", "kind": "synthetic",
    "version": pid, "status": "pending",
    "notes": (f"Unity-generated synthetic set (see generation_manifest.json). Fingerprinted by "
              f"its tar package (packages/{pid}, durable copy under /projects/.../anonuser/"
              f"RobotKeypointTraining/packages/{pid}). Training jobs stage from the package onto "
              f"/scratch.local; this flattened copy is the shared-storage fallback."),
}, indent=2) + "\n")
PY
python scripts/build_dataset_manifest.py "$DS" --from-package "$PKG"
echo "[unpack] volumes verified, manifest ready ($(date +%T))"

# ---- 2a. flattened extraction onto shared storage ---------------------------------------
extract_shared() {
  printf '%s\n' "$PKG"/*.vol-*.tar |
    xargs -P 4 -I{} tar -xf {} -C "$DS" \
      --transform="s,^$ID/\\(part_[0-9]*\\)/\\(images\\|labels\\|masks\\)/,\\2/\\1_," \
      --transform="s,^$ID/,,"
  echo "[unpack] shared extraction done ($(date +%T))"
}

# ---- 2b. node-local staging + split cache ------------------------------------------------
build_split_cache() {  # $1 = dataset dir to read; writes $1/.split_groups.json
  python - "$1" <<'PY'
import sys
sys.path.insert(0, "scripts")
from dataset import KeypointHeatmapDataset
root = sys.argv[1]
tr = KeypointHeatmapDataset(root, split="train")
va = KeypointHeatmapDataset(root, split="val")
s = tr.split_stats
print(f"[unpack] split: {s['n_groups']} groups over {s['n_frames']} frames -> "
      f"{len(tr)} train / {len(va)} val (largest group {s['max_group_size']})")
PY
}

stage_and_split() {
  source cluster/stage_datasets.sh
  rkt_stage_dataset LOCAL_DS "$ROOT/$DS" synthetic
  if [[ "$LOCAL_DS" == "$ROOT/$DS" ]]; then
    echo "[unpack] node-local disk too small; split cache will be built on the shared copy"
    echo shared > "$TMPDIR_SPLIT/where"
    return 0
  fi
  build_split_cache "$LOCAL_DS"
  cp "$LOCAL_DS/.split_groups.json" "$TMPDIR_SPLIT/.split_groups.json"
  echo local > "$TMPDIR_SPLIT/where"
  rkt_cleanup_local
  echo "[unpack] staged + split cache built on node-local disk ($(date +%T))"
}

# ---- 2c. durable copy --------------------------------------------------------------------
archive() {
  mkdir -p "$ARCHIVE"
  rsync -a "$PKG/" "$ARCHIVE/"
  (cd "$ARCHIVE" && sha256sum -c --quiet "$ID.volumes.sha256")
  echo "[unpack] durable copy verified at $ARCHIVE ($(date +%T))"
}

TMPDIR_SPLIT=$(mktemp -d)
extract_shared & P_EXTRACT=$!
stage_and_split & P_STAGE=$!
archive & P_ARCHIVE=$!
FAIL=0
wait $P_EXTRACT || { echo "[unpack] FAILED: shared extraction" >&2; FAIL=1; }
wait $P_STAGE   || { echo "[unpack] FAILED: node-local staging / split cache" >&2; FAIL=1; }
wait $P_ARCHIVE || { echo "[unpack] FAILED: durable copy" >&2; FAIL=1; }
(( FAIL == 0 )) || exit 1

# ---- 3. counts + split cache ---------------------------------------------------------------
for c in images labels masks; do
  n=$(find "$DS/$c" -type f | wc -l)
  echo "[unpack] $c: $n"
  (( n == FRAMES )) || { echo "[unpack] FATAL: $c has $n files, index says $FRAMES" >&2; exit 1; }
done
if [[ "$(cat "$TMPDIR_SPLIT/where")" == local ]]; then
  cp "$TMPDIR_SPLIT/.split_groups.json" "$DS/.split_groups.json"
else
  build_split_cache "$DS"
fi
python - "$DS/.split_groups.json" "$FRAMES" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
assert c["valid_for"]["n_frames"] == int(sys.argv[2]), c["valid_for"]
print(f"[unpack] split cache installed: valid for {c['valid_for']['n_frames']} frames, "
      f"{len(set(c['keys'].values()))} groups")
PY
rm -rf "$TMPDIR_SPLIT"
echo "[unpack] $ID ready for training ($(date +%T))"
