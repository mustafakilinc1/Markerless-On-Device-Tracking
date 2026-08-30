"""Create an immutable, self-contained training iteration directory."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_RE = re.compile(r"^(synth|ft)_(\d{3})$")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, text=True,
                            capture_output=True, check=False)
    return result.stdout.strip()


def parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def next_run_id(mode: str) -> str:
    numbers = []
    for path in (REPO_ROOT / "runs").glob(f"{mode}_???"):
        match = RUN_RE.match(path.name)
        if match:
            numbers.append(int(match.group(2)))
    return f"{mode}_{max(numbers, default=0) + 1:03d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("synth", "ft"))
    parser.add_argument("--id", dest="run_id", help="Explicit run ID; default is next available.")
    parser.add_argument("--hypothesis", required=True,
                        help="Falsifiable reason for this iteration.")
    parser.add_argument("--expected-change", required=True,
                        help="Expected metric direction and approximate magnitude.")
    parser.add_argument("--parent", default=None,
                        help="Parent checkpoint, required for fine-tuning.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                        help="Override one config value; repeat as needed.")
    parser.add_argument("--allow-unverified-dataset", action="store_true",
                        help="Permit a manifest that is not content-hashed and ready.")
    args = parser.parse_args()

    run_id = args.run_id or next_run_id(args.mode)
    if not RUN_RE.match(run_id) or not run_id.startswith(args.mode + "_"):
        raise SystemExit(f"invalid run ID for mode {args.mode}: {run_id}")
    if args.mode == "ft" and not args.parent:
        raise SystemExit("--parent is required for a fine-tune iteration")
    if args.parent:
        parent_path = Path(args.parent)
        if not parent_path.is_absolute():
            parent_path = REPO_ROOT / parent_path
        if parent_path.suffix != ".pth" or not parent_path.is_file():
            raise SystemExit(f"parent checkpoint does not exist or is not .pth: {parent_path}")

    base_name = "synth_base.json" if args.mode == "synth" else "finetune_base.json"
    base_path = REPO_ROOT / "configs" / base_name
    resolved = read_json(base_path)
    requested = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=JSON, got: {item}")
        key, raw = item.split("=", 1)
        requested[key] = parse_value(raw)
    resolved.update(requested)
    resolved["run_dir"] = f"runs/{run_id}"
    resolved["structured_run"] = True
    if args.parent:
        resolved["resume_from"] = args.parent

    dataset_manifests = {}
    configured_roots = [resolved.get("data_root", "datasets/synthetic/v001")]
    if args.mode == "ft":
        configured_roots.append(resolved.get("real_data_root", "datasets/real/v001"))
    for configured_root in configured_roots:
        dataset_root = Path(configured_root)
        if dataset_root.is_absolute():
            raise SystemExit(f"structured dataset paths must be repo-relative: {configured_root}")
        manifest_path = REPO_ROOT / dataset_root / "manifest.json"
        if not manifest_path.exists():
            raise SystemExit(f"dataset manifest not found: {manifest_path}")
        data = read_json(manifest_path)
        dataset_manifests[data["dataset_id"]] = {
            "path": str(manifest_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "manifest_sha256": sha256(manifest_path),
            "status": data.get("status"),
            "content_sha256": data.get("content_sha256"),
        }
    unverified = [dataset_id for dataset_id, data in dataset_manifests.items()
                  if data.get("status") != "ready"]
    if unverified and not args.allow_unverified_dataset:
        raise SystemExit(
            "dataset manifest is not ready: " + ", ".join(unverified) +
            ". Run build_dataset_manifest.py without --quick, or explicitly allow it."
        )

    gate_path = REPO_ROOT / Path(resolved.get("gate_config", "configs/evaluation_gate.json"))
    if not gate_path.is_file():
        raise SystemExit(f"evaluation gate config not found: {gate_path}")
    evaluation_protocol = read_json(gate_path).get("protocol_version", gate_path.stem)

    run_dir = REPO_ROOT / "runs" / run_id
    if run_dir.exists():
        raise SystemExit(f"run already exists and will not be overwritten: {run_dir}")
    for child in ("checkpoints", "plots", "artifacts", "job", "code/scripts"):
        (run_dir / child).mkdir(parents=True, exist_ok=False)

    write_json(run_dir / "config.json", requested)
    write_json(run_dir / "config.resolved.json", resolved)
    write_json(run_dir / "decision.json", {
        "verdict": "PENDING",
        "diagnosis": "",
        "next_action": "Evaluate this iteration, then record a decision.",
    })

    script_hashes = {}
    for source in sorted((REPO_ROOT / "scripts").glob("*.py")):
        target = run_dir / "code" / "scripts" / source.name
        shutil.copy2(source, target)
        script_hashes[f"scripts/{source.name}"] = sha256(target)

    dirty_patch = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--", "scripts", "cluster", "configs"],
        cwd=REPO_ROOT, text=True, capture_output=True, check=False,
    ).stdout
    dirty_patch_sha = None
    if dirty_patch:
        patch_path = run_dir / "code" / "git.patch"
        patch_path.write_text(dirty_patch, encoding="utf-8")
        dirty_patch_sha = sha256(patch_path)

    shutil.copy2(REPO_ROOT / "cluster" / "stage_datasets.sh",
                 run_dir / "job" / "stage_datasets.sh")

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "mode": args.mode,
        "status": "PLANNED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": args.parent,
        "hypothesis": args.hypothesis,
        "expected_change": args.expected_change,
        "single_change": requested,
        "git": {
            "commit": git_output("rev-parse", "HEAD"),
            "dirty": bool(git_output("status", "--porcelain")),
            "dirty_patch_sha256": dirty_patch_sha,
        },
        "datasets": dataset_manifests,
        "evaluation_protocol": evaluation_protocol,
        "scripts": script_hashes,
        "slurm": {"job_id": None, "state": "NOT_SUBMITTED"},
    }
    write_json(run_dir / "run_manifest.json", manifest)

    plan = (
        f"# Plan: {run_id}\n\n"
        f"- Mode: `{args.mode}`\n"
        f"- Parent: `{args.parent or 'none'}`\n"
        f"- Hypothesis: {args.hypothesis}\n"
        f"- Expected change: {args.expected_change}\n"
        f"- Config changes: `{json.dumps(requested, sort_keys=True)}`\n"
    )
    (run_dir / "PLAN.md").write_text(plan, encoding="utf-8")

    template_name = "train.sbatch" if args.mode == "synth" else "finetune.sbatch"
    data_root = str(resolved.get("data_root", "datasets/synthetic/v001")).replace("\\", "/")
    real_data_root = str(resolved.get("real_data_root", "datasets/real/v001")).replace("\\", "/")
    gate_config = str(resolved.get("gate_config", "configs/evaluation_gate.json")).replace("\\", "/")
    replacements = {
        "__RUN_ID__": run_id,
        "__RUN_DIR__": f"runs/{run_id}",
        "__WEIGHTS__": "best.pth" if args.mode == "synth" else "fine_tuned.pth",
        "__GATE_CONFIG__": gate_config,
        "__DATA_ROOT__": data_root,
        "__REAL_DATA_ROOT__": real_data_root,
        "__REAL_STAGE__": (
            "# Synthetic-only evaluation must not read the frozen real holdout."
            if args.mode == "synth" else
            f'rkt_stage_dataset RKT_REAL_DATA_ROOT "$PROJECT_ROOT/{real_data_root}" real'
        ),
        "__REAL_EVAL_SETUP__": (
            "# No real-data arguments in synthetic-only mode."
            if args.mode == "synth" else
            'EVAL_ARGS+=(--real-dir "$RKT_REAL_DATA_ROOT")'
        ),
    }
    for source_name, target_name in ((template_name, "submit.sbatch"),
                                     ("evaluate.sbatch", "evaluate.sbatch")):
        text = (REPO_ROOT / "cluster" / source_name).read_text(encoding="utf-8")
        for old, new in replacements.items():
            text = text.replace(old, new)
        (run_dir / "job" / target_name).write_text(text, encoding="utf-8")

    print(f"Created {run_dir}")
    print(f"Review {run_dir / 'PLAN.md'} and config.resolved.json before sbatch.")


if __name__ == "__main__":
    main()
