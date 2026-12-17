#!/bin/bash
#SBATCH --job-name=build_gsplat
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=H100|h100|A100|A40|A30|RTXA6000|V100|T4
#SBATCH --exclude=<node>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=gen_logs/build_gsplat_%j.log
#SBATCH --error=gen_logs/build_gsplat_%j.err

# One-time: build the generator's own venv, then benchmark the generator on this GPU.
#
#   mkdir -p gen_logs && sbatch cluster/build_gsplat.sbatch
#
# The venv mirrors the environment the generator was validated in locally, so no CUDA code is
# compiled: python 3.10, torch 2.4.1+cu124, prebuilt gsplat 1.5.3+pt24cu124 wheel (the gsplat
# wheel index has cp310/torch<=2.4 only; see CLUSTER_PROBE_REPORT_2026-12-04.md section 4).
# The training .venv (python 3.11 / torch 2.6) is left alone.
# The venv lives on /projects because /scratch purges files that sit unaccessed for 30 days.
#
# The benchmark at the end prints images/s for several PROCS values. Use the best one to size
# generate.sbatch.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
GEN_VENV="${GEN_VENV:-/projects/<group>/anonuser/gsplat_gen/venv}"

module purge
module load python/3.10.16
if [[ ! -x "$GEN_VENV/bin/python" ]]; then
  python -m venv "$GEN_VENV"
fi
source "$GEN_VENV/bin/activate"
export PIP_CACHE_DIR=/scratch.local/$USER/pip_$SLURM_JOB_ID      # keep caches off /home's file quota
trap 'rm -rf "$PIP_CACHE_DIR" "/scratch.local/$USER/gen_bench_$SLURM_JOB_ID"' EXIT

python -m pip install --upgrade pip
python -m pip install torch==2.4.1+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install "numpy==1.26.4" opencv-python-headless pillow jaxtyping rich typing_extensions
if ! python -m pip install "gsplat==1.5.3+pt24cu124" --find-links https://docs.gsplat.studio/whl/gsplat/; then
  # Fallback (report option B): compile against the cuda/12.4 module. The modules do not set
  # CUDA_HOME, and /usr/local/cuda is 12.9 on the login node, so set it explicitly.
  echo "prebuilt wheel failed; building gsplat 1.5.3 from source"
  module load cuda/12.4
  export CUDA_HOME=/sw/apps/cuda/12.4 TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
  python -m pip install ninja
  python -m pip install --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat@v1.5.3"
fi

python - <<'EOF'
import sys, torch, gsplat
from gsplat.cuda._wrapper import rasterize_to_pixels  # loads the CUDA extension
assert torch.cuda.is_available()
print("python", sys.version.split()[0], "torch", torch.__version__, "gsplat", gsplat.__version__,
      "gpu", torch.cuda.get_device_name(0), "cpus", len(__import__("os").sched_getaffinity(0)))
EOF

# Benchmark: 2,000 frame slots per setting, written to node-local disk and discarded.
BENCH=/scratch.local/$USER/gen_bench_$SLURM_JOB_ID
for p in ${BENCH_PROCS:-1 4 6 8}; do
  echo "=== PROCS=$p ==="
  python -m generator.generate --out "$BENCH/p$p" --count 2000 --procs "$p" --writers 2 --log-every 1000 \
    || echo "PROCS=$p FAILED"
  rm -rf "$BENCH/p$p"
done
echo "BUILD OK"
