"""Count batch-1 MACs and parameters of an exported ONNX graph (not of the PyTorch module).

MACs: Conv / ConvTranspose / Gemm / MatMul only (the elementwise ops, reductions and the
soft-argmax are negligible next to them and the handover spec counts the same way).
Params: elements of Conv / ConvTranspose / Gemm weight+bias initializers ("layer params")
and of every float initializer ("all initializers", which also counts kp_grid etc.).

    python scripts/onnx_macs.py handover/quest3-student-training/teacher.onnx runs/ft_017/artifacts/model.onnx
    -> teacher: 1962.0 MMAC, matching handover/quest3-student-training/model_spec.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


def _fix_batch(model: onnx.ModelProto) -> onnx.ModelProto:
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for v in list(m.graph.input) + list(m.graph.output):
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param:
                d.ClearField("dim_param")
                d.dim_value = 1
    return shape_inference.infer_shapes(m)


def count(path: Path) -> dict:
    model = onnx.load(str(path))
    m = _fix_batch(model)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    shapes = {}
    for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in v.type.tensor_type.shape.dim]
        shapes[v.name] = dims
    for k, a in inits.items():
        shapes[k] = list(a.shape)
    rows, total, layer_params = [], 0, 0
    for n in m.graph.node:
        macs = 0
        if n.op_type in ("Conv", "ConvTranspose"):
            w = inits[n.input[1]]
            group = next((a.i for a in n.attribute if a.name == "group"), 1)
            if n.op_type == "Conv":
                out = shapes[n.output[0]]
                macs = int(np.prod(out[2:])) * w.shape[0] * int(np.prod(w.shape[1:]))
            else:   # weight [Cin, Cout/g, kh, kw]; every input pixel scatters into kh*kw outputs
                inp = shapes[n.input[0]]
                macs = int(np.prod(inp[2:])) * w.shape[0] * int(np.prod(w.shape[1:]))
            macs //= max(group, 1) if n.op_type == "Conv" else 1
            params = w.size + (inits[n.input[2]].size if len(n.input) > 2 and n.input[2] in inits else 0)
            layer_params += params
            rows.append({"op": n.op_type, "name": n.name, "weight": list(w.shape),
                         "out": shapes.get(n.output[0]), "mmac": macs / 1e6, "params": int(params)})
        elif n.op_type == "Gemm":
            w = inits.get(n.input[1])
            if w is not None:
                macs = int(w.size)   # batch 1
                params = w.size + (inits[n.input[2]].size if len(n.input) > 2 and n.input[2] in inits else 0)
                layer_params += params
                rows.append({"op": "Gemm", "name": n.name, "weight": list(w.shape),
                             "mmac": macs / 1e6, "params": int(params)})
        elif n.op_type == "MatMul":
            a, b = shapes.get(n.input[0]), shapes.get(n.input[1])
            if a and b:
                macs = int(np.prod(a)) * b[-1]
                rows.append({"op": "MatMul", "name": n.name, "a": a, "b": b, "mmac": macs / 1e6})
        total += macs
    all_params = int(sum(a.size for a in inits.values() if a.dtype.kind == "f"))
    conv_macs = sum(r["mmac"] for r in rows if r["op"] in ("Conv", "ConvTranspose"))
    return {"path": str(path), "gmac_total": total / 1e9, "gmac_conv": conv_macs / 1e3,
            "layer_params": int(layer_params), "all_float_initializer_elems": all_params,
            "opset": [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")],
            "ops": sorted({n.op_type for n in model.graph.node}), "layers": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--layers", action="store_true")
    args = ap.parse_args()
    res = [count(p) for p in args.onnx]
    for r in res:
        print(f"{r['path']}: {r['gmac_total']:.4f} GMAC (conv+convT {r['gmac_conv']:.4f}), "
              f"layer params {r['layer_params']:,}, all float initializers {r['all_float_initializer_elems']:,}")
        if args.layers:
            for row in r["layers"]:
                print(f"   {row['op']:<13} {str(row.get('weight', '')):<22} {row['mmac']:8.2f} MMAC")
    if args.json:
        args.json.write_text(json.dumps(res if len(res) > 1 else res[0], indent=2) + "\n")


if __name__ == "__main__":
    main()
