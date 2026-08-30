#!/bin/bash
# Source this from a compute-node job. It is intentionally never run on a login node.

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

  local required_kb available_kb
  required_kb=$(du -sk "$source_dir" | awk '{print $1}')
  available_kb=$(df -Pk /scratch.local | awk 'NR==2 {print $4}')
  if (( required_kb + 1048576 > available_kb )); then
    echo "Insufficient /scratch.local space for $label; using shared storage." >&2
    printf -v "$env_name" '%s' "$source_dir"
    export "$env_name"
    return 0
  fi

  echo "Staging $label to $target_dir ($required_kb KiB)..."
  tar -C "$source_dir" -cf - . | tar -C "$target_dir" -xf -
  printf -v "$env_name" '%s' "$target_dir"
  export "$env_name"
}

rkt_cleanup_local() {
  local target="/scratch.local/${USER}/rkt_${SLURM_JOB_ID}"
  if [[ -n "${SLURM_JOB_ID:-}" && -d "$target" ]]; then
    rm -rf -- "$target"
  fi
}
