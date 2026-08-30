"""
Run configuration for train.py / fine_tune.py / evaluate.py.

Every hyperparameter used to be a module-level constant, which meant a sweep had to
rewrite the source between runs. This module lets a run be parameterised instead:

    RKT_CONFIG='{"epochs": 40, "learning_rate": 2e-3}' python scripts/train.py
    RKT_CONFIG=runs/synth_003/config.json              python scripts/train.py

RKT_CONFIG is either inline JSON or a path to a JSON file. Anything not named in it
keeps the value the script has always used, so an unset RKT_CONFIG reproduces the
old behaviour exactly.

The run directory works the same way: RKT_RUN_DIR (or "run_dir" in the config)
redirects checkpoints, curves, sample grids and metrics somewhere other than
checkpoints/. Unset, it stays checkpoints/. Structured runs create checkpoints/, plots/,
artifacts/, job/, and code/ beneath the iteration root.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(
    os.environ.get("RKT_REPO_ROOT", Path(__file__).resolve().parent.parent)
).resolve()

# Seed for the frozen real-capture test split. Changing this invalidates every
# holdout number ever recorded — the split is meant to outlive individual runs.
HOLDOUT_SEED = 1337


def load_config() -> dict:
    """Parse RKT_CONFIG. Returns {} when unset."""
    raw = os.environ.get("RKT_CONFIG", "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        return json.loads(raw)
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path) as f:
        return json.load(f)


def resolve_repo_path(value) -> Path:
    """Resolve a config path consistently, including from snapshotted scripts."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def dataset_root(cfg: dict) -> Path:
    """Synthetic dataset root, with the legacy data/ path as a fallback."""
    configured = os.environ.get("RKT_DATA_ROOT") or cfg.get("data_root")
    if configured:
        return resolve_repo_path(configured)
    versioned = REPO_ROOT / "datasets" / "synthetic" / "v001"
    return versioned if versioned.exists() else REPO_ROOT / "data"


def real_dataset_root(cfg: dict) -> Path:
    """Real-capture dataset root used by scaffolded fine-tune/evaluation jobs."""
    configured = os.environ.get("RKT_REAL_DATA_ROOT") or cfg.get("real_data_root")
    if configured:
        return resolve_repo_path(configured)
    versioned = REPO_ROOT / "datasets" / "real" / "v001"
    if versioned.exists():
        return versioned
    legacy = REPO_ROOT / "real_captures_new"
    return legacy if legacy.exists() else REPO_ROOT / "real_captures"


@dataclass(frozen=True)
class RunPaths:
    """Filesystem contract for one training iteration."""

    root: Path
    checkpoints: Path
    plots: Path
    artifacts: Path
    job: Path
    code: Path
    structured: bool


def run_paths(cfg: dict) -> RunPaths:
    """Return output paths, preserving the historical flat layout by default.

    Scaffolded iterations set ``structured_run`` to true. Legacy invocations with
    no config still write every artifact directly under checkpoints/.
    """
    root = run_dir(cfg)
    raw_flag = os.environ.get("RKT_STRUCTURED_RUN")
    structured = (
        raw_flag.lower() in {"1", "true", "yes", "on"}
        if raw_flag is not None
        else bool(cfg.get("structured_run", False))
    )
    paths = RunPaths(
        root=root,
        checkpoints=root / "checkpoints" if structured else root,
        plots=root / "plots" if structured else root,
        artifacts=root / "artifacts" if structured else root,
        job=root / "job" if structured else root,
        code=root / "code" if structured else root,
        structured=structured,
    )
    for path in (paths.root, paths.checkpoints, paths.plots, paths.artifacts, paths.job, paths.code):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def metadata_dir_for_checkpoint(weights: Path) -> Path:
    """Locate run-level metadata for either flat or structured checkpoints."""
    parent = Path(weights).resolve().parent
    structured_root = parent.parent
    if parent.name == "checkpoints" and (structured_root / "run_manifest.json").exists():
        return structured_root
    return parent


def run_dir(cfg: dict) -> Path:
    """Where this run writes. RKT_RUN_DIR > cfg['run_dir'] > checkpoints/."""
    d = os.environ.get("RKT_RUN_DIR") or cfg.get("run_dir") or "checkpoints"
    path = resolve_repo_path(d)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resume_from(cfg: dict) -> Path:
    """Which checkpoint fine_tune.py resumes from.

    Defaults to checkpoints/best.pth so the old invocation still works, but a loop
    iteration points this at the synthetic run it is building on.
    """
    p = os.environ.get("RKT_RESUME_FROM") or cfg.get("resume_from") or "checkpoints/best.pth"
    return resolve_repo_path(p)


def snapshot(cfg: dict, out_dir: Path, extra: dict = None) -> None:
    """Record the config a run actually ran with, next to its outputs.

    Without this a sweep's run directories are indistinguishable after the fact —
    you can see that iteration 4 scored better than 3 but not what differed.
    """
    payload = {"config": cfg}
    if extra:
        payload.update(extra)
    with open(out_dir / "config_used.json", "w") as f:
        json.dump(payload, f, indent=2)
