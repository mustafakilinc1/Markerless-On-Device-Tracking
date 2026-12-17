# Python synthetic dataset generator (gsplat)

A headless re-implementation of the Unity generator: the scene
`MR Trainer 3DGS RobotDataset Generation 1.unity` driven by `SyntheticKeypointDataGenerator`.
It renders the same Gaussian-splat robot arm, examiner hands and backgrounds, and it writes
the same labels. It uses no previous dataset as input: every camera pose is drawn from the scene's
random prior. Its output is read unchanged by `scripts/dataset.py`.

Python + gsplat (CUDA) was chosen because gsplat is the mature headless 3D Gaussian Splat
rasteriser that runs on the cluster GPUs. Java has no equivalent, and a Rust/wgpu renderer would
need Vulkan on the compute nodes. Training is already PyTorch, too.

## Inputs (all small, all in this repo except the backgrounds)

| file | what | made by |
|---|---|---|
| `assets/arm_splats.npz` (25 MB) | the two splat assets the scene renders (68,591 upper arm + 52,762 forearm), decoded from Unity's `.bytes` | `python -m generator.splat_asset --unity-project <Unity6 project>` |
| `assets/hands.npz` | XR Hands `RightHand`/`LeftHand` rigs exactly as Unity imported them | `unity/ExportHandRigs.cs` (run with `unity command eval_file` in the open Editor) → `python -m generator.hands --convert <dir>` |
| `assets/skybox_sh.npz` | L2 SH of the scene skybox (hand environment lighting) | `python -m generator.environment --unity-project <...>` |
| `datasets/synthetic/backgrounds/` | the 58 passthrough-room frames the scene uses | already in the repo |

## Run

```
python -m generator.generate --out datasets/synthetic/py001 --start 0 --count 10000
python -m generator.generate --out ... --part 7          # frames 70000..79999
python -m generator.generate --out ... --count 2000 --flat --config my_overrides.json
```

Frame `k` depends only on `(seed, k)`, so shards are independent and re-runnable. Frames with no
visible keypoint are dropped and leave gaps in the numbering, as in Unity. The layout is
`part_NNNN/{images,labels,masks}` (merge with `scripts/merge_dataset_parts.py`), or flat with
`--flat`. Each run writes `manifests/frames_<start>_<end>.json` (config, git commit, versions,
counts). Cluster: `cluster/build_gsplat.sbatch` once, then `cluster/generate.sbatch` as an array.

Environment: Python 3.10+, torch with CUDA, gsplat 1.5.3, numpy<2, opencv, plyfile. Locally:
`D:\data\tools\gsplat-env`. Speed is about 10 frames/s on an RTX 4060 laptop GPU.

## What is reproduced, and how it was checked

Read from the scene YAML, the C# and the shaders, and checked against Unity's own output
(`v007_sample1000`), which is used only as a test oracle:

- **Geometry.** Hierarchy and the X mirror on the visuals; hinge Rx(clamp(θ, −140, 0)); tip/mid/hinge
  keypoints; Unity projection; arc crop (banker's rounding, integer division); crop jitter; the
  label conventions. `tests/check_unity_labels.py` re-derives all 1,000 v007 labels from their own
  pose fields: keypoints within 0.005 px, crop-local within 0.001 px, view_features within 6e-8.
- **Splat render.** Unity's own 2D covariance, with its quirks: a single focal length for both axes,
  the frustum clamp taken from tanFovX, +0.3 low-pass, opacity ×2, SH in the object frame, and the
  quad extent. Rasterised by gsplat's tile rasteriser.
- **Colour path.** Linear colour space with 8-bit sRGB targets. The splat composite is
  `SRGBToLinear(C)`, and the crop composite `rt.rgb * rt.a + bg * (1 - rt.a)` is applied in linear
  light, so alpha is applied twice on soft edges, as in Unity. The mask is the sRGB encoding of
  alpha. `tests/check_unity_render.py` re-renders 60 hand-free v007 frames: mean error 0.35 grey
  levels (arm 1.05, background 0.04), mask IoU 0.98, and the alpha-test visibility flags match
  180 of 180. The textbook sRGB composite scores 2.5× worse on the arm and 8× worse on the mask.
- **Photometric.** The 250-frame brightness sessions, the 3-tap blur and Unity's truncating byte
  casts, in float32 order.
- **Hands.** The placement/pose randomisation of `SyntheticHandOccluders.cs`; 2-bone skinning
  (quality level "Performant"); 4x MSAA; per-sample depth test against the splats' weighted
  depth; URP Lit with the key light and emission fill; front-face ray test for `hand_occluded`.

- **Dataset statistics.** `tests/check_distributions.py` compares 1,916 of our frames with v007's
  377 random-prior frames. Results:
  - **Match:** crop side (median 944 vs 939, full-frame share 43% vs 39%), hands present (46% vs
    44%), a hand over a keypoint (12% vs 10%), camera distance (median 0.53 m vs 0.54 m), drop rate
    4.2%.
  - **Expected difference:** the mid keypoint is visible more often (92% vs 83%). v007 placed the
    arm off-axis with a 4:3 tangent on a square-FOV camera, which pushed it up to 47% past the
    frame edge horizontally. The intrinsics fix removed that.

## Deviations from the Unity scene (deliberate)

1. **No pose-bank replay.** The scene replayed 60% of camera poses from `datasets/real/v002`
   labels. Here 100% of poses come from the random prior, so there is no camera roll except the
   off-axis framing. `camera.roll_jitter_deg` (default 0) can add roll.
2. **Hinge label = rendered angle.** Unity labels the unclamped sample in [−145, 5] while it renders
   clamp(·, −140, 0), mislabelling ~6.7% of frames by up to 5°. Set `label.hinge_label_clamped:
   false` for Unity behaviour.
3. **Intrinsics:** the current scene's isotropic fx = fy = 865.69. v005/v007 used the older
   anisotropic fy = 649.2.
4. **Hand environment lighting is fitted.** The scene has no Lighting Data Asset, so the Editor lit
   the hands with its built-in default environment, not the scene skybox. The skybox's SH gradient
   is used with brightness ×1.15 and saturation 0.1, fitted to the hand pixels of v007
   (`tests/check_hand_colours.py`). Mean hand colours match within ~5–14 grey levels. Our hands have
   more contrast: the 90th-percentile luminance is 20–50 levels brighter.
5. **Not bit-identical randomness.** UnityEngine.Random's stream is not reproduced. Every
   distribution is the scene's, with one independent stream per frame.

## Known small differences

- gsplat caps per-splat alpha at 0.999 and does not truncate footprints at Unity's 2σ quad box.
  The arm interior is ~0.6 levels less opaque in the mask.
- Unity accumulates splats in fp16 YCoCg with checkerboarded chroma. That is not modelled and
  probably causes most of the ~1-level arm colour error.
