"""
Phase 0 — Validate that the synthetic-trained model is truly flat on
real device preprocess crops (not a runtime input bug).

Usage:
    cd D:/Unity/RobotKeypointTraining
    .venv/Scripts/python.exe scripts/check_device_crop.py path/to/forearm_preprocess_debug_00.png ...
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import KeypointHeatmapNet
import rkt_config

# --- Config ---
RUN_DIR = rkt_config.resolve_repo_path(os.environ.get("RKT_RUN_DIR", "checkpoints"))
CHECKPOINT_DIR = RUN_DIR / "checkpoints" if (RUN_DIR / "checkpoints").is_dir() else RUN_DIR
ARTIFACT_DIR = RUN_DIR / "artifacts" if CHECKPOINT_DIR != RUN_DIR else RUN_DIR
MODEL_PATH = rkt_config.resolve_repo_path(
    os.environ.get("RKT_WEIGHTS", str(CHECKPOINT_DIR / "best.pth"))
)
ONNX_PATH = rkt_config.resolve_repo_path(
    os.environ.get("RKT_ONNX", str(ARTIFACT_DIR / "model.onnx"))
)

MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD = np.array([0.22, 0.22, 0.22], dtype=np.float32)
INPUT_SIZE = 192
HEATMAP_SIZE = 48

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


def load_image(path):
    """Load a device PNG (already de-normalized), convert to tensor."""
    img = Image.open(path).convert("RGB")
    # Resize to 192x192 (device PNGs should already be 192x192, but be safe)
    img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0  # [0,1]
    # Normalize (same as runtime shader + training pipeline)
    arr_norm = (arr - MEAN) / STD
    # HWC -> CHW
    tensor = torch.from_numpy(arr_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    return arr, tensor  # return numpy array (0-1) and tensor


def peak_info(heatmap, channel_idx, label):
    """Return the peak value and (x, y) location from a single-channel heatmap."""
    hm = heatmap.cpu().numpy()
    max_val = hm.max()
    max_idx = np.argmax(hm)
    max_y, max_x = divmod(max_idx, HEATMAP_SIZE)
    # Also compute mean/std for context
    mean_val = hm.mean()
    return {
        "channel": channel_idx,
        "label": label,
        "peak": float(max_val),
        "peak_x": int(max_x),
        "peak_y": int(max_y),
        "mean": float(mean_val),
        "std": float(hm.std()),
    }


def run_pytorch(model, tensor):
    """Run PyTorch model on a normalized input tensor."""
    model.eval()
    with torch.no_grad():
        pred = model(tensor)  # (1, K, 48, 48)
    return pred[0]  # (K, 48, 48)


def run_onnx(tensor):
    """Run ONNX model (onnxruntime). Returns None if onnxruntime not available."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("  onnxruntime not installed; skipping ONNX check.")
        return None

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    np_input = tensor.cpu().numpy().astype(np.float32)
    outputs = session.run(None, {input_name: np_input})
    # outputs[0] shape: (1, K, 48, 48)
    return torch.from_numpy(outputs[0])[0]  # (K, 48, 48)


def main():
    # Expand glob patterns ourselves: PowerShell/cmd pass wildcards through
    # literally (unlike bash), so "real_arm_only\real_*.png" arrives unexpanded.
    import glob as _glob
    paths = []
    for arg in sys.argv[1:]:
        if any(ch in arg for ch in "*?["):
            matches = sorted(_glob.glob(arg))
            if not matches:
                print(f"WARNING: pattern matched no files: {arg}")
            paths.extend(matches)
        else:
            paths.append(arg)
    if not paths:
        print("ERROR: Provide at least one device PNG path.")
        print("Usage: python scripts/check_device_crop.py crop_00.png crop_01.png ...")
        sys.exit(1)

    # Load model
    print(f"\nLoading PyTorch model: {MODEL_PATH}")
    info_path = RUN_DIR / "run_info.json"
    if not info_path.exists():
        info_path = rkt_config.metadata_dir_for_checkpoint(MODEL_PATH) / "run_info.json"
    with open(info_path) as f:
        info = json.load(f)
    num_keypoints = info["num_keypoints"]

    model = KeypointHeatmapNet(num_keypoints=num_keypoints).to(DEVICE)
    model.load_state_dict(torch.load(str(MODEL_PATH), map_location=DEVICE, weights_only=True))
    print(f"  num_keypoints={num_keypoints}, params={sum(p.numel() for p in model.parameters()):,}")

    names = ["tip", "mid", "hinge"]  # channel order

    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            print(f"\nERROR: File not found: {path}")
            continue

        print(f"\n{'='*60}")
        print(f"File: {path.name}")
        print(f"{'='*60}")

        arr, tensor = load_image(path)
        print(f"  Image stats (de-normalized): min={arr.min():.3f} max={arr.max():.3f} mean={arr.mean():.3f}")
        print(f"  Input tensor stats: min={tensor.min().item():.3f} max={tensor.max().item():.3f} mean={tensor.mean().item():.3f}")

        # PyTorch
        pt_hm = run_pytorch(model, tensor)
        print(f"\n  ---- PyTorch peaks ----")
        for k in range(num_keypoints):
            name = names[k] if k < len(names) else f"ch{k}"
            info_k = peak_info(pt_hm[k], k, name)
            status = "STRONG" if info_k["peak"] > 0.15 else ("WEAK" if info_k["peak"] > 0.05 else "FLAT")
            print(f"    {name:>6s}: peak={info_k['peak']:.4f} @ ({info_k['peak_x']:2d},{info_k['peak_y']:2d}) "
                  f"mean={info_k['mean']:.4f}  [{status}]")

        # ONNX
        onnx_hm = run_onnx(tensor)
        if onnx_hm is not None:
            print(f"\n  ---- ONNX peaks ----")
            for k in range(num_keypoints):
                name = names[k] if k < len(names) else f"ch{k}"
                info_k = peak_info(onnx_hm[k], k, name)
                diff = abs(info_k["peak"] - pt_hm[k].cpu().numpy().max())
                status = "STRONG" if info_k["peak"] > 0.15 else ("WEAK" if info_k["peak"] > 0.05 else "FLAT")
                print(f"    {name:>6s}: peak={info_k['peak']:.4f} @ ({info_k['peak_x']:2d},{info_k['peak_y']:2d}) "
                      f"mean={info_k['mean']:.4f}  [{status}]  diff_vs_pt={diff:.5f}")

        # Verdict
        pt_max = max(pt_hm[k].max().item() for k in range(num_keypoints))
        if pt_max > 0.15:
            print(f"\n  >> VERDICT: MODEL WORKS — peaks > 0.15 in PyTorch. "
                  f"Runtime input/color-space bug suspected.")
        elif pt_max > 0.05:
            print(f"\n  >> VERDICT: WEAK SIGNAL — peaks {pt_max:.4f} are below 0.15 but above noise. "
                  f"Domain gap may be bridgeable with threshold tuning + fine-tuning.")
        else:
            print(f"\n  >> VERDICT: DOMAIN GAP CONFIRMED — max peak {pt_max:.4f} is essentially flat. "
                  f"Model does not activate on real passthrough. Proceed to Phases 1-2.")


if __name__ == "__main__":
    main()
