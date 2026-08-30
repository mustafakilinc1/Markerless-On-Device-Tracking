"""
Labeling tool for real-device forearm crops captured by ForearmKeypointDetector.

Usage:
    cd D:/Unity/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/label_tool.py path/to/real_captures/

Workflow:
    - Click: tip -> mid -> hinge (in that order)
    - Keys:
        s       = save this frame's labels and advance
        n       = skip (no visible arm) - saves empty labels
        r       = reset all clicks for current frame
        q / Esc = quit
        right   = next image (without saving)
        left    = previous image (without saving)
    - Progress is auto-saved to labels.json in the capture dir (so you can resume).

Output:
    Creates labels/ subdirectory with one JSON per image, plus labels.json progress file.
    JSON format matches synthetic labels: {"keypoints": [{"x": N, "y": N, "visible": true}, ...]}
"""

import json
import sys
from pathlib import Path

try:
    import cv2
except ImportError:
    print("ERROR: opencv-python not installed.")
    print("  Run: .venv/Scripts/pip.exe install opencv-python")
    sys.exit(1)

# Keypoint order: matches synthetic dataset (tip, mid, hinge)
KEYPOINT_NAMES = ["tip", "mid", "hinge"]
KEYPOINT_COLORS = [(0, 255, 80), (255, 255, 0), (80, 200, 255)]  # BGR: green, yellow, blue
WINDOW_NAME = "Label Tool - Click: tip -> mid -> hinge | s=save n=skip r=reset q=quit"


class LabelTool:
    def __init__(self, capture_dir: Path):
        self.capture_dir = Path(capture_dir).resolve()
        self.labels_dir = self.capture_dir / "labels"
        self.labels_dir.mkdir(exist_ok=True)

        self.images = sorted(self.capture_dir.glob("real_*.png"))
        if not self.images:
            print(f"ERROR: No real_*.png files found in {self.capture_dir}")
            sys.exit(1)
        print(f"Found {len(self.images)} images in {self.capture_dir}")
        print(f"Labels will be saved to {self.labels_dir}")

        self.progress_file = self.labels_dir / "labels.json"
        self.labeled = set()
        if self.progress_file.exists():
            with open(self.progress_file, "r") as f:
                self.labeled = set(json.load(f).get("labeled", []))
            print(f"Resuming: {len(self.labeled)} already labeled")

        self.current_idx = 0
        self.clicks = []
        self.img = None
        self.display = None

        for i, img_path in enumerate(self.images):
            if img_path.name not in self.labeled:
                self.current_idx = i
                break

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self._on_click)

    def _load_current(self):
        path = self.images[self.current_idx]
        self.img = cv2.imread(str(path))
        if self.img is None:
            print(f"WARNING: Could not read {path}")
            return False
        self.clicks = []
        return True

    def _draw_overlay(self):
        self.display = self.img.copy()
        h, w = self.display.shape[:2]
        stem = self.images[self.current_idx].name
        status = f"[{self.current_idx + 1}/{len(self.images)}] {stem}  "
        if stem in self.labeled:
            status += "LABELED | "
        status += f"clicked {len(self.clicks)}/3"
        cv2.putText(self.display, status, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        if len(self.clicks) < 3:
            prompt = f"Click: {KEYPOINT_NAMES[len(self.clicks)]}"
            cv2.putText(self.display, prompt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        for i, (cx, cy) in enumerate(self.clicks):
            color = KEYPOINT_COLORS[i]
            cv2.circle(self.display, (int(cx), int(cy)), 5, color, -1)
            cv2.circle(self.display, (int(cx), int(cy)), 7, (255, 255, 255), 1)
            cv2.putText(self.display, KEYPOINT_NAMES[i], (int(cx) + 10, int(cy) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        if len(self.clicks) >= 2:
            for i in range(len(self.clicks) - 1):
                p1 = (int(self.clicks[i][0]), int(self.clicks[i][1]))
                p2 = (int(self.clicks[i + 1][0]), int(self.clicks[i + 1][1]))
                cv2.line(self.display, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)

    def _on_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.clicks) < 3:
            self.clicks.append((x, y))
            self._draw_overlay()
            cv2.imshow(WINDOW_NAME, self.display)

    def _save_current(self, visible=True):
        stem = self.images[self.current_idx].name
        label_path = self.labels_dir / f"{Path(stem).stem}.json"
        if visible and len(self.clicks) == 3:
            keypoints = [
                {"x": float(self.clicks[i][0]), "y": float(self.clicks[i][1]), "visible": True}
                for i in range(3)
            ]
        else:
            keypoints = [{"x": 0.0, "y": 0.0, "visible": False} for _ in range(3)]

        h, w = self.img.shape[:2]
        label_data = {"image_width": w, "image_height": h, "keypoints": keypoints}
        with open(label_path, "w") as f:
            json.dump(label_data, f, indent=2)

        self.labeled.add(stem)
        with open(self.progress_file, "w") as f:
            json.dump({"labeled": sorted(list(self.labeled))}, f, indent=2)
        print(f"  Saved: {label_path.name} ({'visible' if visible else 'skipped'})")

    def run(self):
        if not self._load_current():
            return
        self._draw_overlay()
        cv2.imshow(WINDOW_NAME, self.display)

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q') or key == 27:
                print(f"\nQuit. Labeled: {len(self.labeled)}/{len(self.images)}")
                break
            elif key == ord('s'):
                if len(self.clicks) == 3:
                    self._save_current(visible=True)
                else:
                    print(f"  Need 3 clicks (have {len(self.clicks)}). Click tip -> mid -> hinge.")
                    continue
                self.current_idx += 1
                if self.current_idx >= len(self.images):
                    print("All images done!")
                    break
                self._load_current()
                self._draw_overlay()
                cv2.imshow(WINDOW_NAME, self.display)
            elif key == ord('n'):
                self._save_current(visible=False)
                self.current_idx += 1
                if self.current_idx >= len(self.images):
                    print("All images done!")
                    break
                self._load_current()
                self._draw_overlay()
                cv2.imshow(WINDOW_NAME, self.display)
            elif key == ord('r'):
                self.clicks = []
                self._draw_overlay()
                cv2.imshow(WINDOW_NAME, self.display)
            elif key == 81 and self.current_idx > 0:
                self.current_idx -= 1
                self._load_current()
                self._draw_overlay()
                cv2.imshow(WINDOW_NAME, self.display)
            elif key == 83 and self.current_idx < len(self.images) - 1:
                self.current_idx += 1
                self._load_current()
                self._draw_overlay()
                cv2.imshow(WINDOW_NAME, self.display)

        cv2.destroyAllWindows()
        print(f"\nDone. Labeled: {len(self.labeled)}/{len(self.images)} images.")
        print(f"Labels saved to: {self.labels_dir}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/label_tool.py path/to/real_captures/")
        print("  The captures directory should contain real_*.png files from the device.")
        sys.exit(1)
    tool = LabelTool(Path(sys.argv[1]))
    tool.run()


if __name__ == "__main__":
    main()
