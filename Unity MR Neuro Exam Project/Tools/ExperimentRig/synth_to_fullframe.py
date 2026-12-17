"""Turn a synthetic crop sample (192x192 model crops + labels with crop_rect/intrinsics) into
full camera frames the frame player can show like real captures.

Each crop is scaled back to its crop_rect inside a black intrinsics-sized canvas (1280x960),
so the arm appears at camera scale and position; keypoints are mapped to full-frame pixels.
Pixels outside the crop are unknown and stay black.

  python synth_to_fullframe.py --src ../../rkt_samples/v007_sample1000 \
      --out ../../ExperimentRuns/_datasets/v007_sample1000_full
Then: make_playlist.py --root <out> --all --n 1000 ...
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def convert(src, out):
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    for lp in sorted((src / "labels").glob("*.json")):
        d = json.loads(lp.read_text(encoding="utf-8"))
        img = cv2.imread(str(src / "images" / f"{lp.stem}.png"), cv2.IMREAD_COLOR)
        cr, intr = d.get("crop_rect"), d.get("intrinsics") or {}
        W, H = int(intr.get("width") or 0), int(intr.get("height") or 0)
        if img is None or not cr or not W or not H or d.get("crop_was_fallback"):
            skipped += 1
            continue
        cx, cy, cw, ch = (int(cr[k]) for k in ("x", "y", "width", "height"))
        sw, sh = cw / d["image_width"], ch / d["image_height"]
        canvas = np.zeros((H, W, 3), np.uint8)
        up = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_CUBIC)
        x0, y0, x1, y1 = max(cx, 0), max(cy, 0), min(cx + cw, W), min(cy + ch, H)
        canvas[y0:y1, x0:x1] = up[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
        for k in d["keypoints"]:
            k["x"], k["y"] = cx + k["x"] * sw, cy + k["y"] * sh
            if not (0 <= k["x"] < W and 0 <= k["y"] < H):
                k["visible"] = False
        d.update(image_width=W, image_height=H, image_file=f"{lp.stem}.png",
                 fullframe_from={"crop_rect": cr, "source_dir": str(src)})
        d.pop("keypoints_full", None)
        cv2.imwrite(str(out / "images" / f"{lp.stem}.png"), canvas)
        (out / "labels" / lp.name).write_text(json.dumps(d, indent=1), encoding="utf-8")
        n += 1
    print(f"wrote {n} frames to {out} (skipped {skipped})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    convert(Path(a.src), Path(a.out))
