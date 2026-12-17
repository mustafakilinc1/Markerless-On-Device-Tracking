#!/bin/bash
#SBATCH --job-name=gen_synth
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=H100|h100|A100|A40|A30|RTXA6000|V100|T4
#SBATCH --exclude=<node>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=gen_logs/gen_%A_%a.log
#SBATCH --error=gen_logs/gen_%A_%a.err

# Synthetic dataset generation with the Python/gsplat generator (venv from build_gsplat.sbatch).
# Array task i renders parts [i*PARTS_PER_TASK, (i+1)*PARTS_PER_TASK), each 10,000 frame slots.
# Frame k depends only on (seed, k), so any part can be re-rendered on its own.
#
#   mkdir -p gen_logs
#   OUT=/scratch/anonuser/RobotKeypointTraining/packages/py001 PARTS_PER_TASK=10 \
#     sbatch --array=0-10 cluster/generate.sbatch            # parts 0..109 = 1.1M slots, ~1.05M images
#
# Each part is rendered to node-local disk (Lustre manages ~950 small files/s, node-local
# ~36k/s), packed into $OUT/<name>.part_NNNN.tar (layout <name>/part_NNNN/{images,labels,masks},
# like the v007 volumes) and only then moved into place. Parts whose tar already exists are
# skipped, so a preempted/requeued or failed task can simply be resubmitted.
# Smoke test: COUNT=2000 renders only the first COUNT slots of the task's first part.
#
# GPUs: any type is accepted so tasks start on whatever frees up first. The prebuilt gsplat
# pt24cu124 build carries sm_70/75/80/86/90 kernels (checked in the local Windows wheel; the Linux
# wheel is assumed to match): V100, T4, A100/A30, A40/A6000, H100. Output does not depend on the GPU.
# 8 CPUs / 48G fit the smallest GPU nodes (RTXA6000 node: 16 CPUs for 2 GPUs). Pin a type with
# e.g. `sbatch --constraint=T4 ...`. Check feature names with `sinfo -p secondary -o "%N %G %f"`.
# On a 16 GB T4 use PROCS=4-6 (each process needs ~1.5-2.5 GB).
#
# Sizing: the GPU's rate comes from build_gsplat.sbatch's benchmark. A task should finish in
# ~3 h of the 4 h limit: PARTS_PER_TASK <= rate * 10800 / 10000 (e.g. 30 images/s -> 3 parts,
# 100/s -> 10). secondary allows 40 running jobs, but queue waits were 0-6 h per task (report).

set -euo pipefail
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
GEN_VENV="${GEN_VENV:-/projects/<group>/anonuser/gsplat_gen/venv}"

module purge
module load python/3.10.16
source "$GEN_VENV/bin/activate"
python -c "import torch, gsplat; assert torch.cuda.is_available(); torch.ones(1, device='cuda'); print('preflight OK', torch.cuda.get_device_name(0), gsplat.__version__)"

OUT="${OUT:?set OUT to the package directory, e.g. .../packages/py001}"
NAME="$(basename "$OUT")"
SEED="${SEED:-20261204}"
PROCS="${PROCS:-6}"
PARTS_PER_TASK="${PARTS_PER_TASK:-1}"
TASK="${SLURM_ARRAY_TASK_ID:?submit as an array job}"
LOCAL=/scratch.local/$USER/gen_${SLURM_JOB_ID}
mkdir -p "$OUT/manifests" "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT

for ((part = TASK * PARTS_PER_TASK; part < (TASK + 1) * PARTS_PER_TASK; part++)); do
  P=$(printf "part_%04d" "$part")
  if [[ -f "$OUT/$NAME.$P.tar" ]]; then echo "[gen] $P already packed, skipping"; continue; fi
  rm -rf "$LOCAL/$NAME"
  ARGS=(--out "$LOCAL/$NAME" --seed "$SEED" --procs "$PROCS" --writers 2 --log-every 2000)
  if [[ -n "${CONFIG:-}" ]]; then ARGS+=(--config "$CONFIG"); fi
  if [[ -n "${COUNT:-}" ]]; then ARGS+=(--start $((part * 10000)) --count "$COUNT"); else ARGS+=(--part "$part"); fi
  python -m generator.generate "${ARGS[@]}"
  cp "$LOCAL/$NAME"/manifests/*.json "$OUT/manifests/"
  tar -C "$LOCAL" -cf "$OUT/$NAME.$P.tar.partial" "$NAME/$P"
  mv "$OUT/$NAME.$P.tar.partial" "$OUT/$NAME.$P.tar"
  echo "[gen] packed $OUT/$NAME.$P.tar"
  if [[ -n "${COUNT:-}" ]]; then break; fi
done
