#!/bin/bash
# Source this from a compute-node job. It is intentionally never run on a login node.

# Print the tar-package directory backing a dataset (manifest.json "package.path"),
# or nothing if the dataset is not package-backed.
rkt_package_dir() {
  local source_dir=$1
  [[ -f "$source_dir/manifest.json" ]] || return 0
  local rel
  rel=$(python -c 'import json,sys; m=json.load(open(sys.argv[1])); print((m.get("package") or {}).get("path",""))' \
        "$source_dir/manifest.json" 2>/dev/null) || return 0
  [[ -n "$rel" ]] || return 0
  [[ "$rel" = /* ]] || rel="${RKT_REPO_ROOT:-$PWD}/$rel"
  if compgen -G "$rel/*.vol-*.tar" >/dev/null; then
    printf '%s\n' "$rel"
  fi
  return 0
}

rkt_stage_dataset() {
  local env_name=${1:?environment variable name required}
  local source_dir=${2:?source dataset directory required}
  local label=${3:?dataset label required}

  if [[ "${RKT_STAGE_LOCAL:-1}" != "1" ]]; then
    printf -v "$env_name" '%s' "$source_dir"
    export "$env_name"
    return 0
  fi

  local local_base="/scratch.local/${USER}/rkt_${SLURM_JOB_ID}"
  local target_dir="$local_base/$label"
  mkdir -p "$target_dir"
  local available_kb
  available_kb=$(df -Pk /scratch.local | awk 'NR==2 {print $4}')
  local gpu
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || gpu=none
  echo "[stage] node=$(hostname) gpu=${gpu%%$'\n'*} /scratch.local free=$((available_kb / 1048576))GiB"

  # Package-backed dataset: stream the tar volumes (a few large files — fast on the
  # shared filesystem) onto node-local disk and flatten there, instead of copying
  # millions of small files off shared storage, which is metadata-bound and slow.
  local package_dir
  package_dir=$(rkt_package_dir "$source_dir")
  if [[ -n "$package_dir" ]]; then
    local package_kb
    package_kb=$(du -skc "$package_dir"/*.vol-*.tar | awk 'END {print $1}')
    if (( package_kb + 1048576 > available_kb )); then
      echo "Insufficient /scratch.local space for $label package; using shared storage." >&2
      printf -v "$env_name" '%s' "$source_dir"
      export "$env_name"
      return 0
    fi
    local t0=$SECONDS vol
    echo "Staging $label from package $package_dir to $target_dir ($package_kb KiB)..."
    # masks/ are skipped: nothing in training/eval reads them, and they are a third of
    # the files. Space check above stays at full package size as a conservative bound.
    # Volumes extract 4 at a time: they hold disjoint files, and parallel streams read
    # the shared filesystem faster than one. Adjacent volumes write into the same
    # part_NNNN/ folders, and concurrent tars race creating them ("Cannot open: No such
    # file or directory", synth_014 chunk 0) — so create every folder first, from the
    # package index. If a parallel pass still fails, redo it sequentially.
    python - "$package_dir" "$target_dir" <<'PY'
import json, re, sys
from pathlib import Path
pkg, tgt = Path(sys.argv[1]), Path(sys.argv[2])
index = json.loads(next(pkg.glob("*.volumes.json")).read_text())
parts = set()
for v in index.get("volumes", []):
    a, b = (int(re.match(r"part_(\d+)", v[k]).group(1)) for k in ("first", "last"))
    parts.update(range(a, b + 1))
for p in parts:
    for c in ("images", "labels"):
        (tgt / f"part_{p:04d}" / c).mkdir(parents=True, exist_ok=True)
print(f"[stage] pre-created {len(parts)} part folders")
PY
    local vol
    if ! printf '%s\n' "$package_dir"/*.vol-*.tar |
         xargs -P "${RKT_STAGE_PARALLEL:-4}" -I{} \
           tar -xf {} -C "$target_dir" --strip-components=1 --wildcards --exclude='*/masks/*'; then
      echo "[stage] parallel extraction failed; redoing sequentially" >&2
      for vol in "$package_dir"/*.vol-*.tar; do
        tar -xf "$vol" -C "$target_dir" --strip-components=1 --wildcards --exclude='*/masks/*'
      done
    fi
    local flatten="${RUN_DIR:-}/code/scripts/flatten_sharded_dataset.py"
    [[ -f "$flatten" ]] || flatten="${RKT_REPO_ROOT:-$PWD}/scripts/flatten_sharded_dataset.py"
    python "$flatten" "$target_dir"
    cp "$source_dir/manifest.json" "$target_dir/manifest.json"
    # A partial extraction would otherwise train silently on fewer frames.
    local expected got
    expected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("images", 0))' "$source_dir/manifest.json")
    got=$(find "$target_dir/images" -type f | wc -l)
    if (( expected > 0 && got != expected )); then
      echo "[stage] FATAL: staged $got images, manifest says $expected" >&2
      return 1
    fi
    # dataset.py caches the train/val group split next to the labels; without this copy
    # every chunk re-reads all labels to rebuild it (~3.4 min for v005). The cache is
    # validated against the frame count, and the staged copy has the same stems.
    if [[ -f "$source_dir/.split_groups.json" ]]; then
      cp "$source_dir/.split_groups.json" "$target_dir/.split_groups.json"
    fi
    echo "[stage] $label staged from package in $((SECONDS - t0))s"
    printf -v "$env_name" '%s' "$target_dir"
    export "$env_name"
    return 0
  fi

  local required_kb
  required_kb=$(du -sk "$source_dir" | awk '{print $1}')
  if (( required_kb + 1048576 > available_kb )); then
    echo "Insufficient /scratch.local space for $label; using shared storage." >&2
    printf -v "$env_name" '%s' "$source_dir"
    export "$env_name"
    return 0
  fi

  local t0=$SECONDS
  echo "Staging $label to $target_dir ($required_kb KiB)..."
  tar -C "$source_dir" -cf - . | tar -C "$target_dir" -xf -
  echo "[stage] $label staged in $((SECONDS - t0))s"
  printf -v "$env_name" '%s' "$target_dir"
  export "$env_name"
}

rkt_cleanup_local() {
  local target="/scratch.local/${USER}/rkt_${SLURM_JOB_ID}"
  if [[ -n "${SLURM_JOB_ID:-}" && -d "$target" ]]; then
    rm -rf -- "$target"
  fi
}
