"""Validate the repository contract without importing ML dependencies."""

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-baseline", action="store_true",
                        help="Fail when the legacy baseline checkpoint is unavailable.")
    args = parser.parse_args()
    errors = []
    warnings = []

    required_paths = (
        "datasets/synthetic/v001/manifest.json",
        "datasets/real/v001/manifest.json",
        "configs/synth_base.json",
        "configs/finetune_base.json",
        "configs/evaluation_gate.json",
        "cluster/train.sbatch",
        "cluster/finetune.sbatch",
        "cluster/evaluate.sbatch",
        "cluster/stage_datasets.sh",
        "runs/EVALUATIONS.md",
        "runs/jobs.tsv",
        "runs/baseline_000/run_manifest.json",
        "releases/README.md",
    )
    for relative in required_paths:
        require((REPO_ROOT / relative).exists(), f"missing required path: {relative}", errors)

    synth = json.loads((REPO_ROOT / required_paths[0]).read_text(encoding="utf-8"))
    real = json.loads((REPO_ROOT / required_paths[1]).read_text(encoding="utf-8"))
    gate = json.loads((REPO_ROOT / "configs/evaluation_gate.json").read_text(encoding="utf-8"))
    require(synth.get("status") == "ready", "synthetic manifest is not ready", errors)
    require(real.get("status") == "ready", "real manifest is not ready", errors)
    require(bool(synth.get("content_sha256")), "synthetic content hash is missing", errors)
    require(bool(real.get("content_sha256")), "real content hash is missing", errors)
    require(real.get("holdout_seed") == gate.get("holdout_seed") == 1337,
            "real manifest and gate must preserve holdout seed 1337", errors)

    boilerplate = (
        "set -euo pipefail",
        "export PYTHONUNBUFFERED=1",
        "#SBATCH --partition=<GPU_PARTITION>",
        "#SBATCH --account=<SLURM_ACCOUNT>",
        "module load python/3.11.11",
    )
    for name in ("train.sbatch", "finetune.sbatch", "evaluate.sbatch"):
        text = (REPO_ROOT / "cluster" / name).read_text(encoding="utf-8")
        for required in boilerplate:
            require(required in text, f"{name} missing: {required}", errors)

    legacy_best = REPO_ROOT / "checkpoints" / "best.pth"
    if not legacy_best.exists():
        message = "legacy checkpoints/best.pth is unavailable; baseline_000 cannot be evaluated"
        (errors if args.strict_baseline else warnings).append(message)

    for legacy_dir in (REPO_ROOT / "data", REPO_ROOT / "real_captures"):
        if legacy_dir.exists() and any(legacy_dir.iterdir()):
            warnings.append(f"legacy dataset directory is still populated: {legacy_dir.name}")

    if errors:
        for message in errors:
            print(f"ERROR: {message}")
        raise SystemExit(1)
    for message in warnings:
        print(f"WARNING: {message}")
    print("Structure validation passed.")


if __name__ == "__main__":
    main()
