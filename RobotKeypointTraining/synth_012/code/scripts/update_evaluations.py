"""Generate per-iteration and master Markdown reports from canonical JSON."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(
    os.environ.get("RKT_REPO_ROOT", Path(__file__).resolve().parent.parent)
).resolve()
RUNS_ROOT = REPO_ROOT / "runs"


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_text(path: Path, value: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value.rstrip() + "\n", encoding="utf-8")
    temp.replace(path)


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def number(value):
    return "—" if value is None else f"{value:.3f}"


def safe(value) -> str:
    return str(value or "—").replace("|", "\\|").replace("\n", " ")


def primary_metrics(metrics):
    if not metrics:
        return None
    return metrics.get("real_holdout") or metrics.get("synthetic_val")


def render_iteration(run_dir: Path, manifest: dict, metrics: dict, decision: dict) -> str:
    run_id = manifest.get("run_id", run_dir.name)
    lines = [f"# Evaluation: {run_id}", ""]
    lines.extend([
        f"- Mode: `{manifest.get('mode', 'unknown')}`",
        f"- Parent: `{manifest.get('parent') or 'none'}`",
        f"- Hypothesis: {manifest.get('hypothesis') or 'Not recorded.'}",
        f"- Expected change: {manifest.get('expected_change') or 'Not recorded.'}",
        f"- Evaluation protocol: `{(metrics or {}).get('evaluation_protocol', manifest.get('evaluation_protocol', 'unknown'))}`",
        f"- Verdict: **{decision.get('verdict', 'PENDING')}**",
        "",
    ])
    if not metrics:
        lines.extend(["No `metrics.json` exists yet.", ""])
    else:
        lines.extend([
            "## Gates", "",
            "| Gate | Value | Requirement | Status |",
            "|---|---:|---:|---|",
        ])
        for gate in metrics.get("gates", []):
            value = gate.get("value")
            requirement = (f"{gate.get('op')} {gate.get('threshold'):.4f}"
                           if gate.get("threshold") is not None else "—")
            lines.append(f"| {safe(gate.get('name'))} | {number(value)} | {requirement} | {gate.get('status', '—')} |")

        lines.extend(["", "## Metrics", "",
                      "| Split | PCK@5 | Peak (minimum keypoint mean) | p90 px |",
                      "|---|---:|---:|---:|"])
        for split in ("synthetic_val", "real_val", "real_holdout"):
            values = metrics.get(split)
            if values:
                lines.append(
                    f"| {split} | {pct(values.get('pck5'))} | "
                    f"{number(values.get('min_mean_peak_per_kp'))} | "
                    f"{number(values.get('p90_px_error'))} |"
                )

        primary = primary_metrics(metrics)
        if primary and primary.get("per_keypoint"):
            lines.extend(["", "## Per-keypoint", "",
                          "| Keypoint | PCK@5 | Mean error px | Mean peak |",
                          "|---|---:|---:|---:|"])
            for kp in primary["per_keypoint"]:
                lines.append(
                    f"| K{kp.get('kp')} | {pct(kp.get('pck5'))} | "
                    f"{number(kp.get('mean_px_error'))} | {number(kp.get('mean_peak'))} |"
                )

    lines.extend([
        "", "## Decision", "",
        f"Diagnosis: {decision.get('diagnosis') or 'Pending.'}", "",
        f"Next action: {decision.get('next_action') or 'Pending.'}", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Update one per-run report; master always includes all runs.")
    args = parser.parse_args()

    run_dirs = sorted(
        path for path in RUNS_ROOT.iterdir()
        if path.is_dir() and (path / "run_manifest.json").exists()
    )
    rows = []
    checkpoint_hashes = {}
    for run_dir in run_dirs:
        manifest = read_json(run_dir / "run_manifest.json", {})
        metrics = read_json(run_dir / "metrics.json")
        decision = read_json(run_dir / "decision.json", {"verdict": "PENDING"})
        if metrics and metrics.get("sha256"):
            checkpoint_hashes.setdefault(metrics["sha256"], []).append(run_dir.name)
        if args.run is None or args.run == run_dir.name:
            atomic_text(run_dir / "evaluation.md",
                        render_iteration(run_dir, manifest, metrics, decision))

        primary = primary_metrics(metrics)
        dataset_ids = list((manifest.get("datasets") or {}).keys()) or manifest.get("dataset_ids", [])
        rows.append(
            f"| [{run_dir.name}]({run_dir.name}/evaluation.md) | "
            f"{safe(manifest.get('parent'))} | {safe(manifest.get('hypothesis'))} | "
            f"{safe(', '.join(dataset_ids))} | {pct(primary.get('pck5') if primary else None)} | "
            f"{number(primary.get('min_mean_peak_per_kp') if primary else None)} | "
            f"{number(primary.get('p90_px_error') if primary else None)} | "
            f"{safe(decision.get('verdict', 'PENDING'))} |"
        )

    generated = datetime.now(timezone.utc).isoformat()
    duplicate_warnings = [
        f"- Duplicate evaluated checkpoint `{digest[:12]}`: {', '.join(run_ids)}"
        for digest, run_ids in sorted(checkpoint_hashes.items()) if len(run_ids) > 1
    ]
    master = [
        "# Master evaluation", "",
        "Generated from canonical run JSON. Edit `decision.json`, not this table.", "",
        f"Last regenerated: `{generated}`", "",
    ]
    if duplicate_warnings:
        master.extend([
            "## Integrity warnings", "", *duplicate_warnings, "",
            "Runs sharing a checkpoint hash are not independent training results.", "",
        ])
    master.extend([
        "| Run | Parent | Hypothesis / change | Dataset | Holdout or synth PCK@5 | Peak | p90 px | Verdict |",
        "|---|---|---|---|---:|---:|---:|---|",
        *rows,
    ])
    atomic_text(RUNS_ROOT / "EVALUATIONS.md", "\n".join(master))
    print(f"Updated {RUNS_ROOT / 'EVALUATIONS.md'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
