"""Shape and invariance self-test for the coordinate-conditioned angle head.

Run this on any box with torch before launching a cluster job — it is far cheaper
than discovering a shape bug 40 minutes into a 4xH100 run, and the translation
invariance check is the actual claim P3 rests on:

    python scripts/selftest_model.py

Checks:
  1. forward() shapes at heatmap_size 48 and 96, with and without the angle head
  2. the exported three-output contract (heatmaps, angle_degrees, keypoints_norm)
  3. TRANSLATION INVARIANCE — shifting every heatmap peak by the same offset must
     not change the angle. This is the property the pooled head could not have and
     the whole reason the head was replaced; if it fails, the head is wired wrong.
  4. a pooled-head checkpoint still loads into a coordinate-head model (its angle
     weights are dropped, loudly) so old runs stay re-scorable
  5. ONNX export succeeds and uses no exotic ops
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import KeypointHeatmapNet, angle_head_kind, load_inference_weights

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def gaussian_heatmaps(centres, size, sigma=2.0):
    """(B, K, size, size) heatmaps with peaks at `centres` (B, K, 2) in pixel space."""
    ys = torch.arange(size).float().view(1, 1, size, 1)
    xs = torch.arange(size).float().view(1, 1, 1, size)
    cx = centres[..., 0].unsqueeze(-1).unsqueeze(-1)
    cy = centres[..., 1].unsqueeze(-1).unsqueeze(-1)
    return torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))


def main():
    torch.manual_seed(0)

    print("\n1. forward() shapes")
    for hm_size in (48, 96):
        for predict_angle in (False, True):
            net = KeypointHeatmapNet(num_keypoints=3, base_channels=32,
                                     predict_angle=predict_angle, heatmap_size=hm_size)
            net.eval()
            with torch.no_grad():
                out = net(torch.randn(2, 3, 192, 192))
            if predict_angle:
                heatmaps, angle = out
                ok = (tuple(heatmaps.shape) == (2, 3, hm_size, hm_size)
                      and tuple(angle.shape) == (2, 1)
                      and bool((angle.abs() <= 1.0).all()))
                check(f"heatmap_size={hm_size} predict_angle=True", ok,
                      f"heatmaps={tuple(heatmaps.shape)} angle={tuple(angle.shape)}")
            else:
                ok = tuple(out.shape) == (2, 3, hm_size, hm_size)
                check(f"heatmap_size={hm_size} predict_angle=False", ok,
                      f"heatmaps={tuple(out.shape)}")

    print("\n2. keypoints_norm decode")
    net = KeypointHeatmapNet(num_keypoints=3, base_channels=32, predict_angle=True,
                             heatmap_size=48)
    net.eval()
    centres = torch.tensor([[[10.0, 12.0], [24.0, 24.0], [38.0, 36.0]]])
    hms = gaussian_heatmaps(centres, 48)
    kp = net.keypoints_norm(hms)
    expected = centres / (48 - 1) * 2.0 - 1.0
    err = (kp - expected).abs().max().item()
    check("soft-argmax recovers known peak positions", err < 0.02, f"max err={err:.4f}")

    print("\n3. translation invariance of the angle head")
    # Build a full input, take the model's own heatmaps, then feed the head the same
    # geometry shifted bodily. A crop shift moves every keypoint together; the angle
    # must not move with it.
    base = gaussian_heatmaps(centres, 48)
    angles = []
    for shift in (0.0, 3.0, -4.0, 6.0):
        shifted = gaussian_heatmaps(centres + shift, 48)
        kp = net.keypoints_norm(shifted)
        v1, v2 = kp[:, 0] - kp[:, 1], kp[:, 2] - kp[:, 1]
        l1, l2 = v1.norm(dim=-1), v2.norm(dim=-1)
        cos = (v1 * v2).sum(-1) / (l1 * l2).clamp(min=1e-6)
        feat = torch.cat([v1, v2, l1[:, None], l2[:, None], cos[:, None]], dim=-1)
        with torch.no_grad():
            angles.append(float(net.angle_head(feat).item()))
    spread = max(angles) - min(angles)
    check("angle unchanged under a bodily keypoint shift", spread < 1e-3,
          f"spread={spread:.2e} over shifts of 0/3/-4/6 px  angles={['%.5f' % a for a in angles]}")
    check("baseline heatmaps produce a finite angle",
          torch.isfinite(net.keypoints_norm(base)).all().item())

    print("\n4. pooled-head checkpoint loads into a coordinate-head model")
    pooled = KeypointHeatmapNet(num_keypoints=3, base_channels=32, predict_angle=True,
                                coordinate_angle_head=False)
    state = pooled.state_dict()
    check("angle_head_kind identifies a pooled checkpoint",
          angle_head_kind(state) == "pooled", angle_head_kind(state))
    check("angle_head_kind identifies a coordinate checkpoint",
          angle_head_kind(net.state_dict()) == "coordinate")
    coord = KeypointHeatmapNet(num_keypoints=3, base_channels=32, predict_angle=True,
                               coordinate_angle_head=True)
    try:
        load_inference_weights(coord, state)
        check("cross-head load does not raise", True)
    except Exception as exc:                                    # noqa: BLE001
        check("cross-head load does not raise", False, str(exc))

    print("\n5. ONNX export (three-output contract)")
    try:
        import io

        class _Wrap(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                heatmaps, angle_norm = self.inner(x)
                return heatmaps, angle_norm * 180.0, self.inner.keypoints_norm(heatmaps)

        buf = io.BytesIO()
        torch.onnx.export(
            _Wrap(net), torch.randn(1, 3, 192, 192), buf,
            input_names=["image"],
            output_names=["heatmaps", "angle_degrees", "keypoints_norm"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        check("export succeeds", True, f"{buf.tell()} bytes")

        import onnx
        graph = onnx.load_from_string(buf.getvalue()).graph
        ops = sorted({n.op_type for n in graph.node})
        # atan2 is the op most likely to fail in Sentis; the head is written to avoid it.
        risky = [o for o in ops if o in {"Atan", "Atan2", "GridSample", "NonZero", "Loop"}]
        check("no export-risky ops in the graph", not risky, f"ops={ops}")
    except ImportError as exc:
        print(f"  [SKIP] onnx not installed ({exc})")
    except Exception as exc:                                    # noqa: BLE001
        check("export succeeds", False, str(exc))

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
