"""Blind manual audit of real-capture labels: how far are the FK labels from where a
human sees the keypoints?

    # annotate (same --seed for every annotator => identical frame set)
    python scripts/audit_labels.py annotate --dataset datasets/real/v004 --n 200 --annotator mk
    # report one or more annotation files (2+ files => inter-annotator agreement too)
    python scripts/audit_labels.py report datasets/real/v004/qa/audit_mk.json [datasets/real/v004/qa/audit_xy.json]

Why: real labels are forward kinematics from the anchor pose plus the BLE angle, never
from the image. Their error has never been measured directly - every accuracy number in
this project is "model vs. labels", so a label error floor is needed to interpret them,
and a paper reviewer will ask for it.

Annotation UI (OpenCV):
  * The label is HIDDEN while you click (no anchoring). Click the forearm TIP, then the
    ELBOW (hinge centre). Mid is not audited: its label is the projected 3D midpoint,
    which perspective moves away from the 2D midpoint of two clicks.
  * o = current keypoint not visible (occluded / out of frame), r = redo this frame,
    Enter/Space = accept and show the label for a second, b = back, q/Esc = save and quit.
  * A 4x magnifier follows the cursor (top-left).
  * Progress is saved after every frame; re-running resumes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

CLICK_ORDER = ("forearm_tip", "elbow_hinge")
COLORS = {"forearm_tip": (80, 255, 0), "elbow_hinge": (60, 60, 255), "forearm_mid": (255, 200, 0)}
HAND_NEAR_M = 0.06


# ── sampling ────────────────────────────────────────────────────────────────

def load_index(dataset: Path) -> list[dict]:
    rows = []
    for lp in sorted((dataset / "labels").glob("*.json")):
        lab = json.loads(lp.read_text(encoding="utf-8"))
        kps = {k["name"]: k for k in lab.get("keypoints", [])}
        if not all(n in kps for n in ("forearm_tip", "forearm_mid", "elbow_hinge")):
            continue
        hand = lab.get("min_hand_dist_forearm_m", -1.0)
        rows.append({
            "stem": lp.stem,
            "image": lab.get("image_file") or f"{lp.stem}.jpg",
            "angle": float(lab.get("hinge_angle_degrees", 0.0)),
            "hand_near": bool(hand is not None and 0.0 <= hand < HAND_NEAR_M),
            "session": lab.get("capture_session", ""),
            "label": {n: (kps[n]["x"], kps[n]["y"], bool(kps[n].get("visible", True)))
                      for n in ("forearm_tip", "forearm_mid", "elbow_hinge")},
        })
    return rows


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Even coverage over 20-degree angle bins x hand-near, deterministic for a seed."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for r in rows:
        strata[(int(math.floor(r["angle"] / 20.0)), r["hand_near"])].append(r)
    for v in strata.values():
        rng.shuffle(v)
    keys = sorted(strata)
    out, i = [], 0
    while len(out) < n and any(strata[k] for k in keys):
        k = keys[i % len(keys)]
        if strata[k]:
            out.append(strata[k].pop())
        i += 1
    out.sort(key=lambda r: r["stem"])
    return out


# ── annotation UI ───────────────────────────────────────────────────────────

def annotate(args) -> None:
    import cv2
    import numpy as np

    rows = load_index(args.dataset)
    if not rows:
        raise SystemExit(f"no complete labels under {args.dataset / 'labels'}")
    sample = stratified_sample(rows, args.n, args.seed)
    out_path = args.out or (args.dataset / "qa" / f"audit_{args.annotator}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    state = {"meta": {}, "frames": {}}
    if out_path.exists():
        state = json.loads(out_path.read_text(encoding="utf-8"))
    state["meta"] = {"dataset": str(args.dataset), "annotator": args.annotator, "seed": args.seed,
                     "n": len(sample), "updated_utc": datetime.now(timezone.utc).isoformat(),
                     "protocol": "blind click tip then elbow; mid not audited (projected 3D midpoint)"}

    def save():
        out_path.write_text(json.dumps(state, indent=1), encoding="utf-8")

    win = "audit  click TIP then ELBOW | o=not visible r=redo Enter=accept b=back q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    mouse = {"x": 0, "y": 0, "clicks": []}

    def on_mouse(event, x, y, flags, param):
        mouse["x"], mouse["y"] = x, y
        if event == cv2.EVENT_LBUTTONDOWN and len(mouse["clicks"]) < len(CLICK_ORDER):
            mouse["clicks"].append((x / scale, y / scale))

    cv2.setMouseCallback(win, on_mouse)
    idx = next((i for i, r in enumerate(sample) if r["stem"] not in state["frames"]), len(sample))
    scale = 1.0
    while 0 <= idx < len(sample):
        r = sample[idx]
        img = cv2.imread(str(args.dataset / "images" / r["image"]))
        if img is None:
            print(f"missing image {r['image']}, skipping")
            idx += 1
            continue
        scale = min(1.0, args.max_width / img.shape[1])
        base = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
        mouse["clicks"] = []
        revealed = False
        while True:
            view = base.copy()
            for name, c in zip(CLICK_ORDER, mouse["clicks"]):
                if c is not None:
                    cv2.circle(view, (int(c[0] * scale), int(c[1] * scale)), 7, COLORS[name], 2)
            nxt = CLICK_ORDER[len(mouse["clicks"])] if len(mouse["clicks"]) < len(CLICK_ORDER) else "done - Enter"
            cv2.putText(view, f"{idx + 1}/{len(sample)}  click: {nxt}", (10, view.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if revealed:
                for name, (x, y, vis) in r["label"].items():
                    cv2.drawMarker(view, (int(x * scale), int(y * scale)), COLORS[name],
                                   cv2.MARKER_CROSS if vis else cv2.MARKER_TILTED_CROSS, 18, 2)
            # 4x magnifier around the cursor
            mx, my, half = mouse["x"], mouse["y"], 30
            y0, y1 = max(0, my - half), min(base.shape[0], my + half)
            x0, x1 = max(0, mx - half), min(base.shape[1], mx + half)
            if y1 > y0 and x1 > x0:
                patch = cv2.resize(base[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                ph, pw = patch.shape[:2]
                cv2.line(patch, (pw // 2, 0), (pw // 2, ph), (255, 255, 255), 1)
                cv2.line(patch, (0, ph // 2), (pw, ph // 2), (255, 255, 255), 1)
                view[0:ph, 0:pw] = patch
            cv2.imshow(win, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                save()
                cv2.destroyAllWindows()
                print(f"saved {len(state['frames'])} frames to {out_path}")
                return
            if key == ord("r"):
                mouse["clicks"] = []
                revealed = False
            elif key == ord("o") and len(mouse["clicks"]) < len(CLICK_ORDER):
                mouse["clicks"].append(None)
            elif key == ord("b"):
                idx = max(0, idx - 1)
                break
            elif key in (13, 32) and len(mouse["clicks"]) == len(CLICK_ORDER):
                if not revealed:
                    state["frames"][r["stem"]] = {
                        "manual": {n: (list(c) if c is not None else None) for n, c in zip(CLICK_ORDER, mouse["clicks"])},
                        "label": {n: list(v) for n, v in r["label"].items()},
                        "angle": r["angle"], "hand_near": r["hand_near"], "session": r["session"],
                    }
                    save()
                    revealed = True          # show the label briefly, then next Enter advances
                else:
                    idx += 1
                    break
    save()
    cv2.destroyAllWindows()
    print(f"done: {len(state['frames'])} frames in {out_path}")


# ── report ──────────────────────────────────────────────────────────────────

def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else float("nan")


def summarize(errs: list[float]) -> str:
    if not errs:
        return "n/a"
    return f"mean {sum(errs) / len(errs):6.2f}  med {pct(errs, .5):6.2f}  p95 {pct(errs, .95):6.2f}  (n={len(errs)})"


def report(args) -> None:
    files = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files]
    for path, data in zip(args.files, files):
        print(f"\n=== {path}  (annotator {data['meta'].get('annotator')}, {len(data['frames'])} frames)")
        by = defaultdict(list)
        for stem, fr in data["frames"].items():
            lab, man = fr["label"], fr["manual"]
            L = math.dist(lab["forearm_tip"][:2], lab["elbow_hinge"][:2]) or float("nan")
            # forearm_mid is NOT audited: the label is the projected 3D midpoint, which under
            # perspective sits tens of px from the 2D midpoint of the clicks (that offset is
            # the depth cue the network's mid channel carries), so clicks cannot check it.
            for name, m in (("forearm_tip", man.get("forearm_tip")), ("elbow_hinge", man.get("elbow_hinge"))):
                if m is None:
                    by[("occluded", name)].append(1)
                    continue
                e = math.dist(m, lab[name][:2])
                for key in (("all", name), (f"angle {int(math.floor(fr['angle'] / 20.0) * 20)}", name),
                            ("hand near" if fr["hand_near"] else "no hand", name)):
                    by[key].append(e)
                by[("all/L", name)].append(e / L if L == L else float("nan"))
        print("label vs manual, full-frame px  (all/L = fraction of projected forearm length)")
        for key in sorted(by):
            if key[0] == "occluded":
                print(f"  {key[1]:12s} marked not visible: {len(by[key])}")
            elif key[0] == "all/L":
                print(f"  {key[0]:12s} {key[1]:12s} {summarize(by[key]).replace('mean', 'mean frac')}")
            else:
                print(f"  {key[0]:12s} {key[1]:12s} {summarize(by[key])}")

    if len(files) >= 2:
        a, b = files[0]["frames"], files[1]["frames"]
        common = sorted(set(a) & set(b))
        print(f"\n=== inter-annotator agreement ({len(common)} shared frames)")
        for name in CLICK_ORDER:
            d = [math.dist(a[s]["manual"][name], b[s]["manual"][name]) for s in common
                 if a[s]["manual"].get(name) is not None and b[s]["manual"].get(name) is not None]
            print(f"  {name:12s} {summarize(d)}")
        print("  (label error is only meaningful where it exceeds this human disagreement)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("annotate")
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--seed", type=int, default=20261014)
    a.add_argument("--annotator", required=True)
    a.add_argument("--out", type=Path)
    a.add_argument("--max-width", type=int, default=1280)
    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    args = ap.parse_args()
    annotate(args) if args.cmd == "annotate" else report(args)


if __name__ == "__main__":
    main()
