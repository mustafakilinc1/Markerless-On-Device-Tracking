"""
Model provenance — records which weights went into model.onnx so a device
session can always be traced back to the exact checkpoint that produced it.

Written next to model.onnx as model_provenance.json by export_onnx.py and
fine_tune.py. Copy it alongside model.onnx into the Unity project
(Assets/Training/checkpoints/) — ForearmKeypointDetector logs it at model
load when the TextAsset is wired in the scene.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def _sha256(path: Path, prefix_len: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:prefix_len]


def write_provenance(source_weights: Path, onnx_path: Path, extra: dict = None) -> Path:
    """Write model_provenance.json next to onnx_path. Returns the json path."""
    source_weights = Path(source_weights)
    onnx_path = Path(onnx_path)
    prov = {
        "source_weights": source_weights.name,
        "source_weights_sha256": _sha256(source_weights),
        "onnx_sha256": _sha256(onnx_path),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        prov.update(extra)
    out = onnx_path.parent / "model_provenance.json"
    with open(out, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"Provenance: {out.name} <- {prov['source_weights']} "
          f"(weights {prov['source_weights_sha256']}, onnx {prov['onnx_sha256']})")
    return out
