"""Validate the standalone Quest FP32 parity package without touching ADB."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ("heatmaps", "angle_degrees", "keypoints_norm", "presence", "angle_sigma_degrees")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_tensor(path, elements):
    values = np.fromfile(path, dtype="<f4")
    require(path.stat().st_size == elements * 4 and np.isfinite(values).all(),
            f"{path}: expected {elements} finite FP32 values")


def expected_shaders():
    for source in (ROOT / "engine" / "shaders").glob("*.comp"):
        variants = re.search(r"^//\s*@variants:\s*(.+)$",
                             source.read_text(encoding="utf-8"), flags=re.MULTILINE)
        if variants:
            for entry in variants[1].split("|"):
                suffix = entry.split(":", 1)[0].strip()
                yield f"{source.stem}__{suffix}.spv"
        else:
            yield f"{source.stem}.spv"


def main():
    build = ROOT / "build" / "android"
    executable = (build / "qinfer").read_bytes()
    require(executable.startswith(b"\x7fELF\x02\x01") and
            struct.unpack_from("<HH", executable, 16) == (3, 183),
            "qinfer is not a little-endian AArch64 ELF PIE")

    shaders = list(expected_shaders())
    require(shaders, "no shader sources found")
    for name in shaders:
        shader = (build / "shaders" / name).read_bytes()
        require(len(shader) >= 20 and len(shader) % 4 == 0 and shader[:4] == b"\x03\x02\x23\x07",
                f"{name}: invalid SPIR-V header or size")

    data = ROOT / "data"
    weights = json.loads((data / "weights.json").read_text(encoding="utf-8"))
    require(weights["total_bytes"] > 0 and weights["total_bytes"] % 4 == 0,
            "invalid weight byte count")
    check_tensor(data / "weights.bin", weights["total_bytes"] // 4)

    tests = data / "tests"
    manifest = json.loads((tests / "manifest.json").read_text(encoding="utf-8"))
    model = ROOT / manifest["model"].replace("\\", "/")
    hash_prefix = manifest["model_sha256"]
    if model.is_file():
        require(sha256(model.read_bytes()).hexdigest().startswith(hash_prefix),
                f"{model.name} does not match the reference manifest")
    cases = {case["case"] for case in manifest["cases"]}
    require(len(cases) == len(manifest["cases"]) == 37, "expected 37 distinct parity cases")
    require({"zeros", "rand_0", "rand_1", "rand_2", "rand_3"} <= cases,
            "missing zero or seeded-random stress cases")
    require(cases == {path.name for path in (tests / "inputs").iterdir() if path.is_dir()},
            "input directories differ from the parity manifest")
    for case in sorted(cases):
        inputs = tests / "inputs" / case
        check_tensor(inputs / "image.bin", 3 * 192 * 192)
        check_tensor(inputs / "view.bin", 8)
        for name in OUTPUTS:
            elements = math.prod(manifest["tensors"][name]["shape"])
            check_tensor(tests / "ref" / case / (name + ".bin"), elements)

    print(f"Quest package: AArch64 ELF PIE, {len(shaders)} SPIR-V shaders, "
          f"{len(cases)} input pairs and five finite FP32 references per case")
    print(f"Reference model SHA-256 prefix: {hash_prefix}")
    print(f"qinfer SHA-256: {sha256(executable).hexdigest()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, struct.error) as error:
        raise SystemExit(f"Quest package preflight: {error}") from None
