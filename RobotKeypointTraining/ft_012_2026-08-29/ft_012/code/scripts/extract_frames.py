"""
Extract frames from a recorded passthrough-perspective video into
background images for the synthetic data generator.

Usage:
    cd D:/Unity/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/extract_frames.py path/to/video.mp4 --stride 10

Arguments:
    video_path    Path to the recorded video file.
    --stride N    Extract every Nth frame (default: 10).
    --max N       Maximum number of frames to extract (default: 500).
    --out DIR     Output directory (default: datasets/synthetic/v001/backgrounds_real/).
"""

import argparse
import sys
from pathlib import Path

try:
    import cv2
except ImportError:
    print("ERROR: opencv-python not installed.")
    print("  Run: .venv/Scripts/pip.exe install opencv-python")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Extract frames from video for backgrounds.")
    parser.add_argument("video", type=Path, help="Path to the video file.")
    parser.add_argument("--stride", type=int, default=10, help="Extract every Nth frame (default: 10).")
    parser.add_argument("--max", type=int, default=500, dest="max_frames",
                        help="Maximum number of frames to extract (default: 500).")
    parser.add_argument(
        "--out", type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "synthetic" / "v001" / "backgrounds_real",
        help="Output directory (default: datasets/synthetic/v001/backgrounds_real/).",
    )
    args = parser.parse_args()

    video_path = args.video
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}")
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {total_frames} frames, {fps:.1f} FPS")
    print(f"Stride: {args.stride}, max frames: {args.max_frames}")
    print(f"Output: {out_dir}")

    saved = 0
    frame_idx = 0
    while saved < args.max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % args.stride == 0:
            out_path = out_dir / f"bg_{saved:05d}.png"
            cv2.imwrite(str(out_path), frame)
            saved += 1
            if saved % 50 == 0:
                print(f"  ... {saved} frames saved")

        frame_idx += 1

    cap.release()
    print(f"Done! Extracted {saved} frames from {frame_idx} total -> {out_dir}")


if __name__ == "__main__":
    main()
