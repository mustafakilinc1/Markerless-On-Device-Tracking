# Handoff: Python (gsplat) port of the Unity synthetic dataset generator

**Goal.** Re-implement the Unity arm dataset generator (`SyntheticKeypointDataGenerator`, scene
`MR Trainer 3DGS RobotDataset Generation 1.unity`) in Python so it runs headless on the institutional HPC
Cluster H100s. Only small inputs get uploaded (splat data, 58 backgrounds, a pose bank, a config). The
output must be a dataset the existing training code (`scripts/dataset.py`) reads unchanged, and it must
match Unity's label conventions exactly.

Status as of 2026-12-04: **spec done, environment done, no generator code written yet.**

## Read first
1. `docs/python_generator_spec.md`: the full spec. Every constant, distribution, formula and label
   field, with `GEN:<line>` references into
   `D:\data\Unity MR Neuro Exam Project\Assets\Scripts\Training\SyntheticKeypointDataGenerator.cs`.
   Sections 1.7 (coordinate conventions), 2.5, 2.7, 5, 8 and 11 matter most.
2. Spec section 10 is a verified label example (v007 `part_0000_01480`). Use it as the first unit test.
3. The format reference is `v007_sample1000/v007_sample1000/` in this repo: 1,000 Unity frames with images,
   labels, masks and `generation_manifest.json`. Copy the label key order from it.

## Verified so far
- **Local renderer.** `D:\data\tools\gsplat-env\Scripts\python.exe` runs Python 3.10.20, torch 2.4.1+cu124
  and gsplat 1.5.3 (prebuilt Windows wheel, cp310 only). Other packages: numpy<2, plyfile, opencv, scipy.
  The wheel needs `packaging` and `setuptools` but doesn't declare them. Smoke test:
  `D:\data\tools\scripts\gsplat_smoke.py` renders the 150k arm PLY at 1280x960 in about 7 ms on an
  RTX 4060 (133 MB). Keep scripts out of the `D:\data\tools` root.
- **Generator summary** (from the spec, not yet re-verified in code):
  - Camera: 1280x960 pinhole, isotropic fx = fy = 865.69, principal point (640, 480).
  - Hinge: about local +X at the origin.
  - Keypoints (unscaled base-local): tip (0.06, -1.66, 0.45), mid (derived), hinge (0, 0, 0). Base scale 0.2.
  - Mirroring: -1 X mirror on the splat VISUAL transforms only, plus +7° Y rotation and a small offset.
  - Splat rendering: opacityScale 2, SH degree 3, EWA filter 0.3.
  - Labels: top-down, `y = H - y_bu`.
  - Crop: arm-relative arc crop (11 hinge samples, pad 2x, minimum 211, cap 960, ±10% jitter), then
    bilinear resample to 192 with no prefilter.
  - Visibility: in bounds, then a 5x5 alpha probe > 0.05, then inside the crop. Frames with no visible
    keypoint are dropped.
  - Output: `part_NNNN/{images,labels,masks}`.
- **Training reads only:** keypoints, image size, `hinge_angle_degrees`, group key, mask, view-vector
  fields (spec section 9). The view vector must stay byte-identical to `scripts/view_features.py`.

## Decisions
Proposed by the previous session; **confirm with the user before relying on them**:
- **Hinge label (spec 2.5, Q1).** Unity labels the unclamped sample from [-145, 5] while the geometry
  renders clamped to [-140, 0]. That puts 6.7% of frames off by up to 5°. Recommendation: label the
  clamped, rendered angle. Make it a config flag (`reproduce_unity_q1`) so a strict-parity mode exists.
- **Intrinsics.** Follow the current scene (isotropic). v007 used the old anisotropic fy = 649.2, so
  new data is not geometrically comparable to v007.
- **Pose bank.** The scene replays 60% of camera poses from `datasets/real/v002/labels`, and v002's labels
  are known corrupt (memory: real-dataset-v003). Check whether v002's camera poses are usable, or switch to
  v003/v004. Ask the user.
- **Splat source.** The cleaned PLYs aren't on disk. Load the cleaned splats from the Unity asset `.bytes`
  in `Unity6/Assets/GaussianAssets/final_robot_clean/robot_arm_150k_{forearm,upperarm?}_clean_{pos,oth,col,shs}.bytes`
  (52,762 + 68,591 splats). The spec documents their layout. Better: write a one-time exporter
  `.bytes -> .ply/.npz` so the cluster only needs a small npz.
- **Hands** (p = 0.45, XR Hands fbx meshes, URP Lit). Pixels can't be matched exactly. Implement with
  nvdiffrast or pyrender plus a simple lit shader, depth-tested against the splat depth. Hands set only
  `hand_occluded`, never `visible`. Lower priority than the arm and crops.

## Open problems
- **Colour/alpha path (spec 8.5, 8.7, 11.1).** Probably linear-light blending with splat colour times
  alpha applied twice, and sRGB-encoded mask bytes. Unverified. Settle it empirically: re-render a
  v007_sample1000 frame from its own `camera_to_world_m` / `base_pose` / hinge, then diff the RGB and
  mask against Unity's.
- **No Unity RNG parity.** Aim for statistical equivalence: distributions of hinge, distance, crop size,
  visible fraction and off-axis placement vs v007_sample1000 labels.
- **Cluster facts unknown.** The user has a prompt to ask the cluster-side Claude for partitions, modules,
  nvcc, internet on compute nodes, inode quota and node-local scratch. Wait for that report before writing
  sbatch scripts. Known so far: Python must be `module load python/3.11.11`; use
  `--partition=<gpu-partition> --account=<account>` (`<short-partition>` for smoke tests); the existing
  env is torch 2.6.0+cu124. gsplat on the cluster needs a cp311/pt26cu124 wheel or a JIT build with
  nvcc and `TORCH_CUDA_ARCH_LIST=9.0`. Pin gsplat 1.5.3 on both sides. If the inode quota is tight,
  write tar/zip shards and teach `dataset.py` to read them, or untar to node-local scratch.

## Next steps (in order)
1. Branch `feat/python-generator` off `main` here. **Don't touch the pre-existing modified `.gitignore`.**
   Create the package `generator/` (or `scripts/gen/`).
2. Write a `.bytes -> npz` splat exporter and check its splat counts against the spec.
3. Port scene geometry, camera, projection and the label writer. Pass spec section 10 and recompute
   `keypoints_full`, `crop_rect` and crop-local keypoints for all 1,000 v007_sample1000 labels from their
   own pose fields. Target error < 0.01 px.
4. Write the gsplat render with mirror, opacity scaling and SH direction (spec 2.7, 8). Pixel-diff it
   against v007_sample1000 images and masks to settle the colour/alpha path.
5. Add the randomisation (pose prior plus empirical replay, hinge, backgrounds, photometric, jitter),
   visibility, frame dropping and the manifest. Compare statistics against v007_sample1000.
6. Sharded CLI (`--part`, `--seed`, `--count`, `--out`) plus a Slurm array script once the cluster report
   is in. Run a 1k-frame smoke test on <short-partition>, then a full run.
7. Train a short sanity run on Python data vs Unity data, comparing loss curves and PCK on the real
   holdout, before switching production to Python data.

## Gotchas
- The `python` on PATH is a Store stub. Use `C:\Users\anonuser\AppData\Local\Python\bin\python.exe` (3.14,
  CPU torch) or the venvs above.
- Unity is left-handed y-up and gsplat expects OpenCV. Flip Y for the camera. The mirror goes into the
  means and covariances. gsplat caps alpha at 0.999.
- Commits: no Co-Authored-By trailers (user rule). Commit or push only when the user asks.
- The Unity repo has another session's uncommitted work on `dev`. Treat it read-only for this task.
- Run long jobs in the background. Shell commands die after 10 minutes in the foreground.
