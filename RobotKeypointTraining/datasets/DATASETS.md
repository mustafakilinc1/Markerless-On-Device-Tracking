# Datasets

Versioned datasets are **immutable**: once a version has a `ready` manifest, never modify,
add to or delete from it in place. Any change (re-render, relabel, transform) is a new
version directory, and the old one stays as it was so runs that used it remain
reproducible. `manifest.json` in each version is the fingerprint runs record
(`run_manifest.json.datasets`); package-backed versions are fingerprinted by their
`packages/<id>/` tar volumes (`build_dataset_manifest.py --from-package`).

(This file was created 2026-10-14 when v006 was added; earlier versions are listed only
where their provenance is recorded elsewhere — see each version's `manifest.json`.)

## Synthetic

| Version | Frames | Description | Package | Used by |
|---|---:|---|---|---|
| v004-raw | 495,596 | Unity raw synthetic, wider camera/hinge augmentation, no photometric calibration (old arm). | — | synth_011, synth_012 |
| v005 | 971,685 | New arm design. Unity raw-photometric synthetic (seed 20261010), every frame posed from one of ~3.2k real captured arm poses; group split = 3,201 pose groups. No real captures of this arm exist. | `packages/v005` (16 volumes; durable copy under `/projects/.../anonuser/RobotKeypointTraining/packages/v005`) | synth_013, synth_014 |
| v006 | 971,685 | v005/synth_014 source, mirrored left-right to match the real arm's handedness. The 3DGS arm splat behind the renders is a mirror image of the real arm (the Unity splat importer reads right-handed PLY into left-handed Unity with no axis conversion), so every image and mask is flipped (`FLIP_LEFT_RIGHT`, lossless) and keypoint `x' = clamp(192 - x, 0, 191)`; y/visibility/hinge angle unchanged, no keypoint renames. Split fields are untouched, so v006's train/val split is stem-for-stem identical to v005's. `camera_*`/`crop_rect` still describe the unmirrored render (`synthetic_augmentation.horizontal_flip: true`). Built by `scripts/mirror_synthetic_dataset.py`; checks in `qa/verify_report.json`, provenance in `mirror_manifest.json`. | `packages/v006` | synth_015 |
| v007 | 941,598 | New arm. Unity raw synthetic generated 2026-10-15; **not mirrored** (user: v007 needs no mirroring). Versus v005: wider camera variation (azimuth ±28°, elevation ±22°, distance scale 0.6–1.6, distance clamp 0.28–0.75 m), hinge −145…+5°, `empirical_pose_probability` 0.6 (40% random poses, each its own split group `random:<frame>`; captured-pose replays grouped by `ref:real_NNNNN`), `empirical_base_convention: Auto`, 3,200 flipped empirical samples; synthetic hand occluders (per-keypoint `hand_occluded`, still `visible: true`); sub-pixel float keypoints; new label fields (`hands`, `keypoints_full`, `stereo`, `view_features`, …). Split: 360,200 groups → 847,438 train / 94,160 val (cached in `.split_groups.json`). Unpacked by `cluster/unpack_package.sbatch` (job 11472505): volumes verified, flattened copy counts match the index. | `packages/v007` (16 volumes; durable copy under `/projects/.../anonuser/RobotKeypointTraining/packages/v007`) | synth_016 |

## Real

| Version | Frames | Description | Package | Used by |
|---|---:|---|---|---|
| v004 | 1,805 | New arm (`final_robot`). Built 2026-10-19 by `scripts/ingest_real_sessions.py --expect-arm final_robot --max-motion-error-deg 4` from the two 2026-10-18 headset sessions (3,134 frames; BLE-labelled, alignment confirmed, images upright: `capture.readback_rows` probed). **4° instead of the 2° default**: the sweeps were fast and camera lag is ~90 ms, so at 2° only 840 frames survived, mostly at the end stops (179 between −20° and −100°); 4° keeps 1,805 with every 10° bin populated. Rejected: 1,078 motion-blurred labels, 145 near-duplicates, 80 fallback crops, 26 keypoints outside the crop. All 61 QA overlays reviewed (markers on the arm, upright). `images_right/` (stereo) is kept next to the dataset but not in the manifest. Split: 47 × 10 s windows → 1,225 train / 290 val / 290 frozen test (same session). Content sha256 `237e7c5e…` (3,671 files). | — (shared as `real_v004.zip`) | ft request 2026-10-19 (synth_017 parent) |
| v004_full | 1,805 | Cluster rebuild of v004 (`dataset_id` `real-v004_full`), made 2026-10-21 by `build_v004_full.sbatch` (scripts/logs in `/scratch/anonuser/rkt_jobs_2026-10-21/`): unzipped the raw captures `uploads/v004_real/real_captures_full_2026-10-18.zip` (sha `24a429b9…`) and re-ran `ingest_real_sessions.py`. Same 1,805 labels and images as v004 (all media match v004's per-file sha256 list; parsed label JSON identical). The only difference is line endings: v004_full labels use LF, v004's use CRLF. So v004_full's own content sha256 is `aa3e348d…`, and converting its labels to CRLF reproduces v004's `237e7c5e…`/`8192305a…` exactly (`build_dataset_manifest.py --verify` against v004's manifest fields therefore reports FAILED; the data is fine). Grouped split is identical to v004's (seed 1337, `test_frac` 0.15, `train_ratio` 0.8): sha256 of `'\n'.join(samples)` = train 1,225 `8782b0fa…`, val 290 `872c4020…`, **test 290 `13a8c156…`**; no overlap between splits. Also holds `images_right/` (1,798), `session.json`, `sessions/`, `ingest_report.json`, which the split never reads. Verified 2026-10-30. | — (cluster only) | ft_014 (test split never read; verified held out) |
