"""ft_015 vs ft_016 comparison table + mechanical decision.json for ft_016.

Inputs (any may be missing; missing values print as n/a):
  runs/ft_0{15,16}/metrics.json            frozen holdout (evaluate.py, seed 1337)
  runs/ft_0{15,16}/crop_robustness.json    val+test, gate recorded,full,tracked1.5
  runs/ft_0{15,16}/crop_robustness_test.json  test only (informational)
  analysis/ft016_prep/post_summary.json    weights hash, ONNX heads, fidelity, chain states
Outputs: runs/ft_016/comparison_ft015_ft016.{md,json}, runs/ft_016/decision.json
Verdict: PASS (frozen gates + crop gate) / BUDGET (single run, gate failed) / BLOCKED (check missing).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("recorded", "full", "arc", "tracked1.5")


def load(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, spec=".2f"):
    return "n/a" if v is None else format(v, spec)


def variant_verdict(crop, name):
    if not crop or name not in crop.get("variants", {}):
        return None, []
    g = crop["gate"]
    v = crop["variants"][name]
    fails = [f"{b} {x['bias']:+.1f} (n={x['n']})" for b, x in v["by_20deg"].items()
             if x["n"] >= g["min_bin_n"] and abs(x["bias"]) > g["max_abs_bin_bias_deg"]]
    if v["retained_gain"] < g["min_retained_gain"]:
        fails.append(f"gain {v['retained_gain']:.3f} < {g['min_retained_gain']}")
    return (not fails), fails


models = {"ft_015 (ep1)": "ft_015", "ft_016": "ft_016"}
data = {}
for label, run in models.items():
    data[label] = {"metrics": load(f"runs/{run}/metrics.json"),
                   "crop": load(f"runs/{run}/crop_robustness.json"),
                   "crop_test": load(f"runs/{run}/crop_robustness_test.json")}
post = load("analysis/ft016_prep/post_summary.json") or {}

L = ["# ft_015 vs ft_016 (runtime-matched crops, PR #3 a7248b5)", "",
     f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by analysis/ft016_prep/build_report.py.",
     "ft_015 = its epoch-1 checkpoint (selected; run stopped at ep9/20 when the venv was purged).", "",
     "## Frozen real holdout (evaluate.py, v004_full test, seed 1337)", "",
     "| model | weights | holdout PCK@5 | holdout angle MAE | angle bias | synth PCK@5 | min peak | frozen gates |",
     "|---|---|---:|---:|---:|---:|---:|---|"]
for label, d in data.items():
    m = d["metrics"]
    if not m:
        L.append(f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | not evaluated |")
        continue
    rh, sv = m.get("real_holdout", {}), m.get("synthetic_val", {})
    gates = ", ".join(f"{g['name']} {g['status']}" for g in m.get("gates", []))
    L.append(f"| {label} | {m.get('sha256', '')[:12]} | {fmt(rh.get('pck5'), '.4f')} | {fmt(rh.get('angle_mae_deg'))} | "
             f"{fmt(rh.get('angle_bias_deg'), '+.2f')} | {fmt(sv.get('pck5'), '.4f')} | "
             f"{fmt(rh.get('min_mean_peak_per_kp'), '.3f')} | {'PASS' if m.get('passed') else 'FAIL'} ({gates}) |")

L += ["", "## Crop robustness (val+test, n=580; gate |bias| <= 4 deg per 20-deg bin with n >= 20, gain >= 0.90)", "",
      "Gated variants: recorded, full, tracked1.5. `arc` is reported with the same rule but is not gated.", ""]
bins = None
for d in data.values():
    if d["crop"]:
        bins = list(d["crop"]["variants"]["recorded"]["by_20deg"].keys())
        break
bins = bins or []
L += ["| variant | model | PCK@5 | MAE | bias | gain | " + " | ".join(bins) + " | verdict |",
      "|---|---|---:|---:|---:|---:|" + "---:|" * len(bins) + "---|"]
verdicts = {}
for v in VARIANTS:
    for label, d in data.items():
        c = d["crop"]
        if not c:
            L.append(f"| {v} | {label} | n/a |" + " |" * (len(bins) + 3) + " n/a |")
            continue
        x = c["variants"][v]
        ok, fails = variant_verdict(c, v)
        verdicts[(label, v)] = (ok, fails)
        cells = " | ".join(f"{x['by_20deg'][b]['bias']:+.1f}" for b in bins)
        tag = ("PASS" if ok else "FAIL: " + "; ".join(fails)) + ("" if v != "arc" else " (not gated)")
        L.append(f"| {v} | {label} | {x['pck5']:.3f} | {x['mae_deg']:.2f} | {x['bias_deg']:+.2f} | "
                 f"{x['retained_gain']:.3f} | {cells} | {tag} |")
L += ["", "Bin sizes (n): " + ", ".join(
    f"{b} {next(iter(d['crop']['variants']['recorded']['by_20deg'][b]['n'] for d in data.values() if d['crop']))}"
    for b in bins)] if bins else []

L += ["", "## Test split only (informational; spec reference ft_015 ep1 recorded/full = 5.68 / 7.50 deg)", "",
      "| model | recorded MAE | full MAE | arc MAE | tracked1.5 MAE |", "|---|---:|---:|---:|---:|"]
for label, d in data.items():
    c = d["crop_test"]
    L.append(f"| {label} | " + " | ".join(fmt(c["variants"][v]["mae_deg"]) if c else "n/a" for v in VARIANTS) + " |")

crop16 = data["ft_016"]["crop"]
m16 = data["ft_016"]["metrics"]
L += ["", "## ft_016 checks", "",
      f"- weights sha256 `{post.get('weights_sha256', 'n/a')}`; differs from ft_015: {post.get('weights_differs_from_ft015')}, "
      f"from parent: {post.get('weights_differs_from_parent')}",
      f"- best epoch {post.get('best_epoch')} of {post.get('epochs')} (select real_angle_mae_crop_robust = {fmt(post.get('best_value'), '.4f')})",
      f"- ONNX inputs {post.get('onnx_inputs')}, outputs {post.get('onnx_outputs')}; missing {post.get('onnx_missing_heads')}; "
      f"re-exported: {post.get('reexported')}",
      f"- export fidelity (ORT vs torch): {'PASS' if (post.get('fidelity') or {}).get('passed') else 'FAIL/n/a'} "
      f"{(post.get('fidelity') or {}).get('max_abs_diff_vs_torch')}",
      f"- chunks: " + "; ".join(f"{c['job']} {c['sacct']}" for c in post.get("chunks", [])),
      "", "Per-epoch real-val (fine_tune.py):", "",
      "| epoch | synth PCK@5 | real PCK@5 | real MAE recorded | real MAE full |", "|---:|---:|---:|---:|---:|"]
for h in post.get("history_real_val", []):
    L.append(f"| {h['epoch']} | {fmt(h['syn_pck5'], '.3f')} | {fmt(h['real_pck5'], '.3f')} | "
             f"{fmt(h['real_angle_mae'])} | {fmt(h['real_full_angle_mae'])} |")

# --- decision ---
problems = []
if not m16:
    problems.append("frozen evaluation metrics.json missing")
if not crop16:
    problems.append("crop_robustness.json missing")
if post.get("onnx_missing_heads") and not post.get("reexported"):
    problems.append(f"ONNX missing heads {post.get('onnx_missing_heads')}")
if post and not post.get("weights_differs_from_ft015", True):
    problems.append("weights identical to ft_015")
if not post:
    problems.append("post checks did not run")
crop_fail = [f"{v}: " + "; ".join(verdicts[('ft_016', v)][1]) for v in ("recorded", "full", "tracked1.5")
             if ("ft_016", v) in verdicts and not verdicts[("ft_016", v)][0]]
frozen_fail = [f"{g['name']} {g['value']:.4f} < {g['threshold']}" for g in (m16 or {}).get("gates", [])
               if g["status"] != "PASS"]
if problems:
    verdict = "BLOCKED"
    diagnosis = "Post-training checks incomplete: " + "; ".join(problems)
elif not crop_fail and not frozen_fail:
    verdict = "PASS"
    diagnosis = "All frozen-holdout gates and the recorded/full/tracked1.5 crop gate pass. Not deployed (single run per user)."
else:
    verdict = "BUDGET"
    diagnosis = ("Single run (user-set budget of one iteration). Gate failures - frozen: "
                 + ("; ".join(frozen_fail) or "none") + " | crop: " + (" || ".join(crop_fail) or "none"))
t15 = verdicts.get(("ft_015 (ep1)", "tracked1.5"), (None, []))[1]
t16 = verdicts.get(("ft_016", "tracked1.5"), (None, []))[1]
diagnosis += f" | tracked1.5 failing bins ft_015 -> ft_016: {t15 or 'none'} -> {t16 or 'none'}."
decision = {"verdict": verdict, "diagnosis": diagnosis,
            "next_action": "Report to the user; no deploy and no further iteration (single run).",
            "generated_by": "analysis/ft016_prep/build_report.py (mechanical; review before acting)"}
L += ["", f"## Decision: **{verdict}**", "", diagnosis]

(ROOT / "runs/ft_016/comparison_ft015_ft016.md").write_text("\n".join(L) + "\n")
(ROOT / "runs/ft_016/comparison_ft015_ft016.json").write_text(json.dumps(
    {"verdicts": {f"{k[0]}|{k[1]}": {"pass": v[0], "fails": v[1]} for k, v in verdicts.items()},
     "decision": decision, "post": post}, indent=2))
(ROOT / "runs/ft_016/decision.json").write_text(json.dumps(decision, indent=2) + "\n")
print("\n".join(L))
