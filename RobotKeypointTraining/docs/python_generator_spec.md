# Python (gsplat) re-implementation spec: Unity synthetic keypoint dataset generator

Source of truth, read 2026-12-04 (Unity 6000.3.16f1). File:line refs are to
`D:\data\Unity MR Neuro Exam Project` (UNITY) unless marked RKT (`D:\data\RobotKeypointTraining`).
`GEN` = `Assets/Scripts/Training/SyntheticKeypointDataGenerator.cs`.

Rule used throughout: where the scene YAML serializes a value, the SERIALIZED value is what ran / will run
(`Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity`, generator block lines 578-687). The C# defaults and the two
`Apply*Preset()` methods are NOT what the scene holds. Where the last real dataset (v007) differs from the current scene,
both are listed.

Conventions: "Unity frame" = left-handed, +X right, +Y up, +Z forward (camera looks along +Z). A rotation formula
(quaternion, `AngleAxis`, `Euler`) acts on component vectors exactly like the standard right-handed matrix formulas, so a
Python port can use ordinary rotation matrices on Unity component coordinates. Handedness only matters when you convert to an
OpenCV/gsplat camera (section 8).

---------------------------------------------------------------------------------------------------------------------

## 0. One-paragraph summary

For each frame: sample a hinge angle uniformly in [-145, 5] deg; pick a camera pose either by replaying and perturbing a real
camera pose from the v002 real-label bank (60% of frames) or by a bounded random prior around the forearm midpoint (40%);
render two 3DGS parts (static upper arm, hinge-rotated forearm) with a 58.0142 deg vertical-FOV pinhole camera to 1280x960
RGBA; optionally put 0-2 rigged examiner hand meshes on the forearm (depth-tested against the splats); compute the arm-relative
arc crop (square, 2x padded bbox of the keypoint sweep over the whole hinge range), jitter it +/-10%, composite splats over a
random background and bilinearly resample the crop to 192x192; apply a per-250-frame brightness gain, a 3-tap blur
(sigma 0.39), write PNG + a mask PNG + a rich JSON label with 3 keypoints (tip, mid, hinge) in top-down 192 px crop coords,
also full-frame keypoints, intrinsics, camera_to_world, crop_rect and the 8-dim view vector inputs. Frames with no visible
keypoint after cropping are dropped (about 5.8% in v007).

---------------------------------------------------------------------------------------------------------------------

## 1. Output layout

### 1.1 Folders (GEN:435-453, 1550-1640)
```
<outputRoot>/generation_manifest.json            (written at start "running", then "complete"/"stopped"/"failed")
<outputRoot>/part_0000/{images,labels,masks}/    framesPerPart = 10000 serialized (v007 manifest says frames_per_part=100000)
<outputRoot>/part_0001/...
```
`framesPerPart = 0` writes one flat `images/ labels/ masks/` (and `qa/` if `exportQaOverlay`, off). Part number =
`frameIndex / framesPerPart` where frameIndex includes `frameIndexOffset` (0). Scene `outputRoot` =
`E:\RobotKeypointTraining\datasets\synthetic\v007`. `requireEmptyOutput=1` refuses a non-empty images/labels dir.

Training wants a FLAT dataset: `scripts/merge_dataset_parts.py` (RKT) merges parts; names must be globally unique
(`frameIndexOffset` exists for that). `dataset.py` takes every `images/*.png` that has `labels/<stem>.json`
(RKT scripts/dataset.py:~268), so a Python generator may write flat directly. Training also writes `<dataset>/.split_groups.json`
itself (cache, ignore).

### 1.2 File naming
`{frameIndex:D5}.png` / `.json` / mask `.png` (GEN:2714-2731), e.g. `01480.png`. D5 is a minimum width, indices above 99999
print longer (v005 has `968493.png`). Merged v007 sample uses stems like `part_0000_01480` but the label inside still says
`"image_file": "01480.png"` (merge renames files, not content); training only uses the file stem, never `image_file`.
Image, mask and label share the stem. `frame_index` = saveIndex + frameIndexOffset. Dropped frames (zero visible keypoints)
leave GAPS in numbering (v007: 941,598 written of 1,000,000 slots, GEN:1791-1796, 1902-1906).

### 1.3 Images
* `images/*.png`: 192x192, RGBA 8-bit PNG (alpha = 255), non-interlaced (verified with `file` on v005 and v007 samples).
  Training converts to RGB. Upright (row 0 = top). Pixel bytes are sRGB-encoded display values.
* `masks/*.png`: 192x192 RGBA 8-bit, R=G=B = splat coverage alpha (A=255). Same crop/orientation as the image. Used only by
  `dataset.py` for forearm motion blur augmentation (`foreground_mask_file`, needs `mask.size == img.size`). Hands also write
  alpha 1 into the same render target, so mask includes hand pixels. See 8.7 for the probable sRGB encoding of mask values.
* No full-frame image is saved. The 1280x960 render exists only in-memory; its geometry is recorded in the label.

### 1.4 `generation_manifest.json` (GEN:372-426, 487-553)
Schema `"synthetic-generation@1"`, JsonUtility pretty JSON. Not read by training. Full real example (v007, RKT
`v007_sample1000/v007_sample1000/generation_manifest.json`): fields `schema,state,written_at_utc,unity_version,seed,
requested_frames,processed_frame_slots,image_count,label_count,render_resolution{x,y},crop_resolution{x,y},quest_projection,
quest_vertical_fov_deg,quest_projection_aspect,empirical_label_folder,empirical_pose_probability,empirical_sample_limit,
frames_per_part,frame_index_offset,empirical_base_convention("Auto"),empirical_flipped_samples(3200),
replayed_empirical_forearm_offset,empirical_camera_augmentation,empirical_azimuth_delta_deg{x,y},
empirical_elevation_delta_deg,empirical_distance_scale_range,empirical_distance_clamp_meters,randomized_empirical_hinge,
hinge_angle_range,paired_empirical_background,reference_relighting_*,background_folder,background_probability,
real_background_folder,real_background_probability,foreground_masks,foreground_mask_count,vertical_flip,
alpha_demoted_keypoints,zero_visible_drops,blur_sigma,saturation_multiplier,gamma_range,brightness_range,contrast_range,
tint_r_range,tint_b_range,max_pending_png_writes`. A Python generator should emit the same (training/provenance tools may
grep it); v007 values: seed 20261010, 1,000,000 requested, 941,598 images, zero_visible_drops 58,402, unity_version
6000.3.16f1, quest_vertical_fov_deg 72.9557 / aspect 1.0 (pre 2026-10-19 intrinsics, see 3.1).

### 1.5 Label JSON: complete field list
JsonUtility (`GEN:2832`, schema FrameLabel.cs:100-252). Float fields are printed as float32 widened to double (e.g.
`0.98443532...`). Vector3 = `{x,y,z}`, Quaternion = `{x,y,z,w}`. Real v007 label, verbatim:
`RKT/v007_sample1000/v007_sample1000/labels/part_0000_01480.json` (copy its key order). Fields the GENERATOR fills:

| field | type | meaning |
|---|---|---|
| frame_index | int | saveIndex + frameIndexOffset |
| hinge_angle_degrees | float | SAMPLED angle in [-145, 5], UNCLAMPED (see 2.5, quirk Q1) |
| camera_position | Vector3 | world, Unity frame, metres |
| camera_rotation | Quaternion | camera-to-world rotation (x,y,z,w) |
| keypoints | list[3] | crop-local, TOP-DOWN px, order tip, mid, hinge |
| image_width/height | int | 192/192 |
| image_file | str | `{frameIndex:D5}.png` |
| foreground_mask_file | str | same name |
| background_file | str | file name of the background, "" for solid colour |
| source | str | `"synthetic"` or `"synthetic_empirical:<real_stem>"` |
| synthetic_augmentation.empirical_reference_stem | str | real label stem or "" |
| synthetic_augmentation.session_id | str | `"ref:<stem>"` or `"random:<frameIndex>"`, TRAINING GROUP KEY |
| ...empirical_azimuth_delta_degrees, empirical_elevation_delta_degrees, empirical_distance_scale, empirical_reference_distance_meters, empirical_output_distance_meters | float | 0 / 0 / 1 / 0 / 0 for random-prior frames |
| ...applied_gamma, applied_brightness, applied_contrast, applied_tint_r, applied_tint_b | float | photometric params used |
| ...hands | str | e.g. `"right:grip:glove:t=0.48"`, "" if none |
| camera_lag_ms | float | -1 |
| intrinsics | {fx,fy,cx,cy,width,height} | FULL 1280x960 frame, see 3.1 |
| camera_to_world_m | float[16] | row-major 4x4 `Matrix4x4.TRS(pos, rot, 1)`, Unity frame |
| crop_rect | {x,y,width,height} int | FULL-frame TOP-DOWN px (GEN:2809-2815) |
| base_pose | {position, rotation} | base transform world pose (identity in this scene) |
| base_scale | Vector3 | `baseTransform.lossyScale` = (0.2,0.2,0.2) |
| view_features | float[8] | `[]` if mirror/flip enabled or degenerate |
| keypoints_full | list[3] | full-render keypoints, top-down px, UNCLAMPED |

Fields written with their DEFAULT / zero values (JsonUtility always emits every public field; keep them for byte-level parity;
none are read for synthetic): `trust_flags:0, schema_version:0, capture_session:"", timestamp:0.0, hinge_source:"",
hinge_angle_raw:0.0, hinge_age_seconds:0.0, alignment_confirmed:false, crop_was_fallback:false, priors_valid:false,
hinge_pivot_local:{0,0,0}, hinge_axis_local:{0,0,0}, forearm_rotation_offset:{0,0,0},
forearm_rotation_offset_delta:{0,0,0,0}, kp_local:[], hands:[], min_hand_dist_tip_px:-1.0, min_hand_dist_mid_px:-1.0,
min_hand_dist_hinge_px:-1.0, min_hand_dist_forearm_m:-1.0, hands_timing:"", stereo:{valid:false,camera:"",image_file:"",
camera_to_world_m:[],primary_to_secondary_m:[],extrinsic_samples:0,baseline_m:0.0,intrinsics:{0...},timestamp_offset_ms:0.0}`.
NOTE `schema_version` stays 0 for synthetic, `kp_local` is EMPTY (not `[...]`), `hinge_pivot_local/axis_local` are zero. The
older v005 labels (2026-10-14) lack `intrinsics/camera_to_world_m/base_pose/view_features/keypoints_full` entirely, so
`view_features.from_label` returns None for them (zero view vector).

### 1.6 Keypoint entries
`{name, x, y, confidence, visible, hand_occluded}`. Names/order are fixed: `forearm_tip` (ch0), `forearm_mid` (ch1),
`elbow_hinge` (ch2). `confidence` is 1.0 for visible, 0.0 otherwise.

### 1.7 Coordinate conventions (the important part)
* All label pixel coords are CONTINUOUS, top-down, pixel EDGES (pixel i covers [i, i+1)); the image centre is (W/2, H/2).
  Never `h-1-y`. Since 2026-10-14 the flip is `y_td = H - y_bu` (GEN:2733-2751, 2759).
* Crop-local label: from render-res bottom-up coords `(x_bu, y_bu)` and a bottom-up crop `(cx0, cy0, side)`:
  `x_out = (x_bu - cx0) * 192/side`, `y_out = 192 - (y_bu - cy0) * 192/side` (GEN:1829-1845, 2747).
  Equivalently with top-down numbers: `y_out = (H - y_bu - crop_td_y) * 192/side` where `crop_td_y = H - cy0 - side`.
* `keypoints_full`: `x = x_bu`, `y = 960 - y_bu` (GEN:2757-2760).
* `crop_rect` is top-down: `y = 960 - cy0 - side` (GEN:2811-2812), `x = cx0`.
* Projection (this is what `view_features.py` assumes): `u = X/Z*fx + cx`, `v = H - (Y/Z*fy + cy)` with camera-frame
  X right, Y up, Z forward (Unity). Equivalent to OpenCV `u = fx*Xc/Zc + cx`, `v_td = fy*Yc_cv/Zc + cy_td` with
  `Yc_cv = -Y`, `cy_td = H - cy = 480`, `Xc_cv = X`.
* Out-of-bounds keypoints keep their true unclamped position (hidden keypoints are NOT clamped to the frame/crop), and
  `visible=false` (GEN:2538-2545, 1833). Training clamps `kp_norm` to +/-4.

---------------------------------------------------------------------------------------------------------------------

## 2. Scene geometry

### 2.1 Hierarchy (scene YAML)
```
GaussianSplatArm              (root, id 1398306306)  pos 0, rot identity, localScale (0.2,0.2,0.2)   [SplatArmOffsetController: all offsets 0]
 |- GaussianSplatArm Visuals  (static upper arm)  localPos (-0.015, 0, -0.123), localRot quat (0, 0.06104851, 0, 0.99813485) = +7.0 deg about Y,
 |                            localScale (-1, 1, 1)   GaussianSplatRenderer: asset robot_arm_150k_upperarm_clean (guid 379d29f8...), RenderOrder 1
 |- Forearm                   (hinge, id 812235884)  localPos 0, localRot identity (animated), localScale 1  [TelemetrySplatAvatarController]
     |- Forearm Visuals       localPos (-0.014, 0, -0.114), localRot quat (0, 0.06104851, 0, 0.99813485) (+7 deg Y), localScale (-1,1,1)
                              GaussianSplatRenderer: asset robot_arm_150k_forearm_clean (guid d259b09a...), RenderOrder 3
```
(lines 122-216, 481-560, 703-766, 839-888.) `baseRenderer` in the generator is NULL (line 590), only `forearmRenderer` is
assigned; this disables the base-AABB self-occlusion test (see 6.1). The generator's `baseTransform` = GaussianSplatArm,
`forearmTransform` = Forearm.
World transform of a splat centre `p_ply` (PLY frame):
`p_world = S0.2 * Hinge(theta) * ( T_vis + R_y(7deg) * diag(-1,1,1) * p_ply )` for forearm splats, same without `Hinge` for
upper-arm splats. The unit is metres only after the 0.2 scale (PLY units are COLMAP-arbitrary, hinge_info.json "units").
`T_vis = (-0.015,0,-0.123)` (upper) / `(-0.014,0,-0.114)` (forearm); these translations are in base-local (pre-0.2) units.
Order of operations in Unity TRS: scale first (X mirror), then rotation, then translation.
Covariance transform: `Sigma_world = L Sigma L^T` with `L = 0.2 * Hinge * R_y(7) * diag(-1,1,1)` (mirror included, it is legal for a covariance).

### 2.2 Hinge
* Axis: local +X of `Forearm` (`splatHingeAxis = 0` = PositiveX, TelemetrySplatAvatarController.cs:578: `Quaternion.Euler(angle,0,0)`).
  `Quaternion.Euler(a,0,0)` = rotation matrix `Rx(a)`: `y' = y cos a - z sin a`, `z' = y sin a + z cos a`.
* Pivot: `Forearm.localPosition = 0` (and `hingeLocalPivot = (0,0,0)` in SparsePoseSolver, `hingeLocalAxis = (1,0,0)`).
* Applied rotation = `Euler(_initialLocalRot + rotationOffset) * Euler(angle,0,0)` = `Rx(angle)` because `_initialLocalRot = 0`
  and `rotationOffset = (0,0,0)`; `ForearmRotationOffsetDelta` = identity.
* Angle sign: rotating the scan forearm (tip at (0.06,-1.66,0.45) base-local, i.e. pointing -Y and slightly +Z) by NEGATIVE
  angle about +X bends it toward +Z: at theta = -90 the tip is at (0.06, 0.45, 1.66)*0.2. theta = 0 means the tip hangs along -Y
  (arm "straight"), flexion is negative (hinge_info.json: "rotate the forearm about the X axis ... by a NEGATIVE angle").
* Limits actually applied to the geometry: `minAngleLimit=-140, maxAngleLimit=0` (controller, serialized lines 204-205).
  `Update()` clamps `simulatedAngle` to [-140, 0]. The generator samples [-145, 5]. See Q1.
* `angleOffset=14, angleMultiplier=-1` exist on the controller but are NOT used on the simulated path (comment at
  controller L458-463: "simulatedAngle is already model space").
* Smoothing is bypassed: `SetHingeAngle` sets `smoothingFactor=0`, `simulateInEditor=true`, `simulatedAngle=angle`, then
  `SendMessage("Update")` (GEN:1975-1995). Result: `CurrentAngle = clamp(angle, -140, 0)` exactly.

### 2.3 Keypoints in base-local coordinates (SparsePoseSolver block, YAML 921-933)
| name | local position (UNSCALED, base-local) | group |
|---|---|---|
| elbow_pivot (exported as `elbow_hinge`) | (0, 0, 0) | 0 Base |
| forearm_tip | (0.06, -1.66, 0.45) | 1 Forearm |
| forearm_mid | derived, not in the solver | - |
Base-local to world: `world = baseTransform.TransformPoint(local)` = `0.2*local` (base rot identity, pos 0). The generator
deliberately uses the raw localPosition and the transform hierarchy scale (GEN:2506-2523, comment at 2445-2449) so the keypoints land
on the RENDERED splat. Tip distance from elbow = |(0.06,-1.66,0.45)|*0.2 = 0.344 m (the scene scale is 0.2, not the 0.474 m "physical" scale, see memory
`forearm-geometry-too-short.md`; this is the v003-era geometry the labels encode).
Forward kinematics, with `R = AngleAxis(theta_clamped, (1,0,0))`, pivot P=0:
```
tip_local  = P + R (tip - P)         (ApplyForearmCalibration = identity here)
tip_world  = 0.2 * tip_local
hinge_world= 0.2 * (0,0,0) = origin
mid_local  = (pivotLocal + tip_local)/2       ; mid_world = 0.2 * mid_local        (GEN:2588-2604)
```
`theta_clamped` = `hingeController.CurrentAngle` (GEN:2479, `GetCurrentHingeAngle`).

### 2.4 Base pose
`base_pose = {position (0,0,0), rotation (0,0,0,1)}`, `base_scale = (0.2,0.2,0.2)` in every label of the current scene
(sample label lines 105-122). The FK-"tip local -Y" convention of the final_robot scan: tip local +Y was the older forearm2 scene
(`empiricalBaseConvention`, see 3.4).

### 2.5 Q1 hinge label vs geometry mismatch (REPRODUCE OR FIX DELIBERATELY)
`hinge_angle_degrees` = the raw uniform sample in [-145, 5] but the rendered arm and all keypoints use `clamp(sample,-140,0)`.
About (5+5)/150 = 6.7% of frames are mislabelled in angle by up to 5 deg (the sample is outside [-140,0]). Camera aiming
(`ArmTargetWorld`) and the arc-crop sweep use the UNCLAMPED value / range [-145,5]. `dataset.py:340` trains the angle head on
`hinge_angle_degrees/180`. To match "label-for-label" keep `hinge_angle_degrees = sample` and clamp only the geometry; to fix,
clamp the label (a deliberate deviation, call it out).

### 2.6 Splat assets
Two Unity assets in `UNITY/Assets/GaussianAssets/final_robot_clean/`:
* `robot_arm_150k_upperarm_clean.asset`: 68,591 splats, boundsMin (-0.38188604,-0.31950948,-0.3143035), boundsMax (0.37220687, 1.4111028, 0.4051505).
* `robot_arm_150k_forearm_clean.asset`: 52,762 splats, boundsMin (-0.30980167,-1.9509627,-0.29992345), boundsMax (0.32207465, 0.16497901, 0.807371).
  Format flags all 0 = full float32 (`m_PosFormat/ScaleFormat/SHFormat/ColorFormat = 0`, no chunk file).
Source PLYs (Brush export, binary_little_endian, SH degree 3, "Re-oriented: origin = elbow hinge centre, +Y up (upper arm), +Z front"):
`C:\data\Final Arm Scanning\splats\150k_split\robot_arm_150k_upperarm.ply` (79,256 splats) and
`robot_arm_150k_forearm.ply` (58,814 splats); metadata in `hinge_info.json` there (axis (1,0,0), upper arm direction (0,1,0), units
COLMAP-arbitrary). PLY property order: `x y z scale_0..2 opacity rot_0..3 f_dc_0..2 f_rest_0..44` (no normals; the importer tolerates missing).
The `_clean` versions were produced by `RKT/scripts/clean_splat_ply.py` (drop non-finite, far-field outside the bulk 0.5..99.5 percentile box
of splats with sigmoid(opacity) >= 0.05 widened by 10%, and isolated splats beyond median + 8*MAD of k=12 NN distance; positions untouched).
The cleaned PLY files are NOT on disk anywhere I searched (only the Unity assets exist; I did not find the invocation arguments either, the defaults are
k=12, mad-k=8, margin=0.10, bulk-opacity=0.05). Counts removed: forearm 58,814 -> 52,762 (10.3%), upper 79,256 -> 68,591 (13.5%).

RECOMMENDED: do not re-clean. Load the Unity asset binaries directly (they ARE the cleaned splats, Morton-reordered):
* `*_pos.bytes`: N x float32x3 (x,y,z) = 12 B/splat, Morton order (633,144 B for 52,762).
* `*_oth.bytes`: per splat 16 B = uint32 rotation (smallest-3, 10-10-10-2 packed, `EncodeQuatToNorm10`, ~1e-3 quantisation) + float32x3 scale (LINEAR sigma, already exp'd) (844,192 B).
* `*_col.bytes`: RGBA float32 texture, 2048 wide, Morton 16x16-tile swizzle: `tile=idx>>8; x=(tile%128)*16+mx; y=(tile/128)*16+my` with (mx,my)=DecodeMorton2D_16x16(idx&0xFF) (GaussianSplatting.hlsl:183-194).
  Texel = (dc0.r, dc0.g, dc0.b, opacity) where dc0 = f_dc*0.2820948+0.5 and opacity = sigmoid(raw). (1,048,576 B = 2048 x 32 x 16)
* `*_shs.bytes`: per splat 48 float32 = 15 x float3 (sh1..shF, interleaved [r,g,b] per coefficient) + 1 float3 padding (192 B/splat).
If loading PLYs instead, apply the importer's LinearizeData exactly (section 2.7) and the SH reorder (2.7). The Morton order is irrelevant to
rendering except for the sort tie order.

### 2.7 Importer transforms (Packages/org.nesnausk.gaussian-splatting/Editor/Utils/GaussianFileReader.cs, GaussianUtils.cs)
Per PLY splat (`LinearizeDataJob`, GaussianFileReader.cs:211-233):
* position: read RAW. No RH->LH flip, no axis swap, no scale. (The mirror is the -1 X scale on the VISUAL transforms, 2.1.)
* rotation: PLY `rot_0..3` = (w,x,y,z). `NormalizeSwizzleRotation`: normalise then reorder to (x,y,z,w) = (rot_1,rot_2,rot_3,rot_0).
  Stored packed (lossy 10 bit). Shader builds `R` from (x,y,z,w) with the standard matrix
  `[[1-2(yy+zz), 2(xy-wz), 2(xz+wy)],[2(xy+wz),1-2(xx+zz),2(yz-wx)],[2(xz-wy),2(yz+wx),1-2(xx+yy)]]` and `M = R * diag(scale)`, `Sigma = M M^T`.
* scale: `abs(exp(scale_i))` (log-scale to linear sigma), no other change. `_SplatScale = 1` in the scene.
* colour: `dc = f_dc * 0.2820948 + 0.5` (kSH_C0), opacity `= sigmoid(opacity_raw)`.
* SH higher bands: PLY has `f_rest_0..44` channel-major (15 R, then 15 G, then 15 B). `ReorderSHs` makes them per-coefficient interleaved
  `[sh_j.r, sh_j.g, sh_j.b]` for j=1..15 (GaussianFileReader.cs:~177-199). In numpy: `f_rest.reshape(N,3,15).transpose(0,2,1)` -> `[N,15,3]`, which is the gsplat layout.
* NaN/inf splats: none left in the clean assets.
* Morton reorder of splats (and bounds from raw positions) is purely storage.

---------------------------------------------------------------------------------------------------------------------

## 3. Camera model

### 3.1 Intrinsics (serialized, GEN:1213-1222)
Render target 1280x960, ARGB32, 24-bit depth (`renderResolution = (1280,960)`; `outputResolution` serialized as 512 is UNUSED, only
`cropOutputSize = 192` matters).
`useQuestCaptureProjection=1`, `questVerticalFovDeg = 58.0142`, `questProjectionAspect = 1.3333334`, lens shift 0, near 0.03, far 1000
(camera YAML). With these: `fy = 480/tan(29.0071 deg) = 865.69`, `fx = 640/(aspect*tan(29.0071 deg)) = 865.69`, `cx = 640`, `cy = 480`
(in the bottom-up convention; cy is symmetric so identical top-down). Labels write `fx,fy,cx,cy,width=1280,height=960` measured numerically
through `WorldToScreenPoint` (GEN:2842-2851: `c = W2S(cam + R*(0,0,1))`, `cx=c.x, cy=c.y, fx = W2S(...(1,0,1)).x - c.x, fy = W2S(...(0,1,1)).y - c.y`).
HISTORY WARNING: the v007 dataset (and v005) were generated with fov 72.9557 / aspect 1.0, giving `fx=865.61, fy=649.21` (anisotropic: image
vertically compressed ~25%, see GEN:81-91 and the v007 label `intrinsics`). The scene was fixed on 2026-10-19 to the isotropic 58.0142/4:3.
Decide which target the Python port reproduces; the current scene = isotropic.
Principal point is exactly the image centre (no lens shift, no distortion).

### 3.2 Pose sampling: random prior (GEN:1740-1759, 2099-2159)
Used when the empirical branch is not taken (40% of frames at `empiricalPoseProbability=0.6`).
Serialized values: `cameraDistance=(0.28,0.8)`, `closeRangeBias=0.2`, `closeRangeMax=0.35`, `cameraElevation=(-20,75)`, `cameraAzimuth=(0,360)`,
`frontAzimuthDeg=0`, `referenceElevationDeg=8.176197`, `azimuthOffsetRange=(-90,90)`, `elevationOffsetRange=(0,90)`,
`fullSphereTailProbability=0.08`, `lookAtJitterMeters=0.02`, `offAxisProbability=0.75`, `offAxisRadiusFraction=(0,1.1)`, `centeredBandFraction=0.15`,
`orbitCamera=0`.
```
distance = U(0.28, 0.35)  if U01 < 0.2   else U(0.28, 0.8)
tail = U01 < 0.08
if tail: elev = U(-20, 75); az = U(0, 360)
else:    az = 0 + U(-90, 90); elev = clamp(8.176197 + U(0, 90), -89, 89)
target = ArmTargetWorld(hinge_sample)       # midpoint of elbow and tip, FK with the UNCLAMPED sample (GEN:2042-2081)
dir = (cos(elev) sin(az), sin(elev), cos(elev) cos(az))   # angles in radians; azimuth measured from +Z toward +X, elevation above XZ plane
camPos = target + dir * distance
aim = normalize(target + insideUnitSphere*0.02 - camPos)  # insideUnitSphere = volume-uniform ball
up = (0,1,0) unless |aim.y| > 0.98 then (0,0,1)
R_c = LookRotation(aim, up)      # columns: right = normalize(up x aim), upv = aim x right, fwd = aim   (cross in plain component form)
peripheral = U01 < 0.75
rmin = peripheral ? max(0, 0.15) : 0          # configuredMin = max(0, min(0,1.1)) = 0, radiusMin = max(configuredMin, 0.15)
rmax = peripheral ? 1.1 : 0.15
radius = sqrt(U(rmin^2, rmax^2));  ang = U(0, 2pi)
nx = cos(ang)*radius;  ny = sin(ang)*radius
vt = tan(58.0142/2 deg);  ht = vt * (1280/960)
ray_cam = normalize((nx*ht, ny*vt, 1))
R_off = FromToRotation((0,0,1), ray_cam)            # shortest-arc rotation
cam_rot = R_c * inverse(R_off)                      # so the target projects at normalized offset (nx, ny) of the half-frame (up = +ny)
```
So 75% of random frames place the arm midpoint anywhere between 15% and 110% of the half-image extent from the centre (110% = truncated
views), uniform in area; 25% within 15%. The arm TARGET (midpoint) is the aimed point; the elbow and tip are elsewhere.

### 3.3 Pose sampling: empirical replay (GEN:1043-1139, 1660-1739)
Bank: `empiricalLabelFolder = datasets/real/v002/labels` (relative to the RKT checkout; resolved via `RKT_REPO_ROOT`), `maxEmpiricalSamples=10000`.
Load: list `*.json` in the folder; (no stems) Fisher-Yates shuffle with `UnityEngine.Random.Range(0,i+1)` from `i=n-1` down; take the first `min(10000,n)`;
skip labels with `base_pose == null` or `schema_version < 2`. For each kept label (`ResolveEmpiricalFlip`, 3.4):
```
armFrame = flip ? label.base_pose.rotation * Euler(180,0,0) : label.base_pose.rotation
camPosInBase = inverse(armFrame) * (label.camera_position - label.base_pose.position)
camRotInBase = inverse(armFrame) * label.camera_rotation
```
(Only camera/base poses from the real label are used; hinge from `hinge_angle_degrees` is overridden because `randomizeEmpiricalHinge=1`.
`replayEmpiricalSequence=0`, `replayEmpiricalCrop=0`, `pairEmpiricalBackground=0`, `replayEmpiricalForearmOffset=0` serialized.) NOTE the bank is the
v002 label folder; memory `real-dataset-v003.md` says v002 labels are corrupt in LABEL geometry (extra flip, fy 649.21), whether the poses are still trusted
is the open question Q-pose.
Per frame when this branch is taken (probability 0.6):
```
ref = bank[Random.Range(0, N)]
offset_ref = ref.camPosInBase ; d = normalize(offset_ref)
az = atan2(d.x, d.z) (deg) + U(-28, 28);  el = clamp(asin(d.y) (deg) + U(-22, 22), -89, 89)
scale = U(0.6, 1.6);  dist = clamp(|offset_ref| * scale, 0.28, 0.75)
d' = (cos el sin az, sin el, cos el cos az);  orbit = FromToRotation(d, d')
pos_jit = insideUnitSphere * 0.02;  rot_jit = AngleAxis(U(-4, 4), onUnitSphere)
cam_pos = base.position + base.rotation * (d' * dist + pos_jit)
cam_rot = base.rotation * orbit * ref.camRotInBase * rot_jit
```
(only if `|offset_ref|^2 > 1e-8`, else no augmentation). The camera is NOT re-aimed at the arm: look direction rotates with `orbit` about the base origin.
`label.camera_*` are in the real label's world frame. Base here is identity, so cam_pos = d'*dist + jitter.

### 3.4 Convention auto-detect
`ResolveEmpiricalFlip` (Auto): compares sign of the label's `kp_local` forearm_tip.y with the scene's solver tip.y (-1.66). If signs differ, the label base is
`arm_frame * Rx(180)` and the replay frame is `base * Rx(180)`. 3,200 of 10,000 bank labels were flipped in v007 (manifest `empirical_flipped_samples`).
A Python port needs the same bank, `kp_local` and `base_pose` from those labels.

### 3.5 Near/far, other
near 0.03 m, far 1000 m; no culling concerns (arm ~0.35 m). Camera clear = solid (0,0,0,0).

---------------------------------------------------------------------------------------------------------------------

## 4. Randomisations (in order, serialized values)

### 4.1 RNG streams (GEN:1556, 1254; SyntheticHandOccluders.cs:113)
* Global `UnityEngine.Random.InitState(generationSeed = 20261010)` at start. Order of consumption: (a) `LoadBackgroundImages` shuffle of the file list
  (`Random.Range(0,i+1)`, i from n-1 to 1; takes first 100), (b) `LoadEmpiricalPoseSamples` shuffle, then per frame as below. UnityEngine.Random is Xorshift128-seeded; it cannot be
  matched bit-exactly from numpy. Aim for statistically equivalent, not bit-identical, output.
* `_photoRand = System.Random(seed ^ 0x41C64E6D)` (noise / legacy occluders; unused at noise 0).
* Hand RNG: `System.Random(seed ^ 0x5EED4A2D)` (`0x5EED_4A2D`), independent of the global stream.

### 4.2 Per-frame draw order on the global stream (frame slot k = 0 is WARM-UP: drawn but not saved)
1. `hinge = Range(-145, 5)` (ALWAYS drawn first).
2. `if U01 < 0.6` (and bank non-empty): `ref = Range(0,N)`; `hinge = Range(-145,5)` AGAIN (randomizeEmpiricalHinge) -> overrides step 1.
3. Empirical: `insideUnitSphere` (always), `Range(-4,4)` + `onUnitSphere` (rot jitter), `Range` az delta, `Range` el delta, `Range` scale.
   Random: `U01` (close band) + `Range`, tail `U01`, then 2 `Range` (az, el) or 2 `Range`(tail), `insideUnitSphere`, `U01` (peripheral), `Range` radius, `Range` angle.
4. Hands (own stream, 4.6) then render.
5. Background: real-bg branch skipped (no real backgrounds, `0.8` default not used), then `U01 < backgroundProbability(1.0)` (always true, still draws),
   `Range(0,count)` picks the file. Solid colour when no bank loaded (GEN:3066-3084) draws h,s,l.
6. Crop jitter: 3 draws (jx, jy, js) when `cropJitterFraction>0`.
7. Photometric: at the first frame of each 250-frame block (`saveIndex/250`) 5 `Range` draws (gamma, brightness, contrast, tintR, tintB; degenerate ranges still draw);
   every frame 3 `Range(-0,0)` per-frame jitter draws (value 0).
Frames dropped for zero visible keypoints still consume draws (`continue` at GEN:1795 happens before steps 5-7, so those are not consumed for alpha-drop but ARE for
the later zero-visible drop at GEN:1902). Not worth replicating exactly.

### 4.3 Hinge angle
Uniform `[-145, 5]` deg (`hingeAngleRange`), independent of camera. Geometry uses clamp to [-140,0] (Q1).

### 4.4 Camera/arm pose
Sections 3.2-3.3. The arm base never moves (identity), only the camera does.

### 4.5 Photometric (GEN:3333-3680; serialized: gamma (1,1), brightness (0.8,1.2), contrast (1,1), tint R (1,1), tint B (1,1), saturation 1.0, blurSigma 0.39,
noiseStd 0, colorShiftAmount 0, per-frame jitters 0, `photometricSessionFrames = 250`)
Session parameters are re-drawn when `saveIndex / 250` changes (saveIndex, not frameIndexOffset-adjusted; the same value is used for 250 consecutive SAVED slots including those
later dropped for zero-visible... the counter is `currentFrame-1`). Applied to the 192x192 BYTE image (after composite/resample), RGB only, alpha unchanged:
```
x = byte/255; x = x^(1/gamma)                              # gamma = 1 -> identity (pow still evaluated)
r = clamp(((x-0.5)*contrast+0.5)*brightness*tintR); g = same*brightness; b = same*brightness*tintB
luma = .2126 r + .7152 g + .0722 b;  c = clamp(luma + (c-luma)*saturation)   # saturation 1 -> identity
byte = clamp(int(c*255), 0, 255)                           # TRUNCATION, not rounding
```
Tone pass is SKIPPED when `|gamma-1|,|brightness-1|,|contrast-1|,|tintR-1|,|tintB-1|,|saturation-1| <= 0.001` (so a brightness within 0.001 of 1 skips it).
Then blur (when `blurSigma > 0.01`): `radius = clamp(round(sigma*2),1,5) = 1`; kernel `exp(-i^2/(2 sigma^2))` normalised = `[0.03593, 0.92814, 0.03593]`; separable,
clamp-to-edge; horizontal pass keeps FLOAT, vertical pass writes `byte = clamp(int(sum),0,255)` (truncation). Then the zero-noise "requantise" pass:
`byte = int(clamp01(v/255f) * 255f)` evaluated in float32, which can drop a level for some v (reproduce with
`np.floor(np.float32(v)/np.float32(255)*np.float32(255))`; precompute a 256 LUT). Noise/colour-shift code (`BoxMuller`, per-channel `(rand-0.5)*2*amount`) is
inactive at 0.
Applied values are logged: `applied_gamma/brightness/contrast/tint_r/tint_b` (= session value + per-frame jitter; jitter is 0).
Identity-in-scene parameters: gamma, contrast, tint R/B, saturation, per-frame jitters, noise, colour shift, reference relighting/chroma (strength 0, only for paired real backgrounds),
legacy flat occluders (`occluderCount = 0`). NOT identity: brightness gain per 250-frame session in [0.8,1.2], blur sigma 0.39.
NOTE preset values (`ApplyWideCoveragePreset` -> saturation 1.105, contrast 0.95, tint R 1.0025 / B 0.972, brightness 0.808-1.212) are NOT what the scene serializes
(saturation 1, contrast 1, tints 1, brightness 0.8-1.2). v007 manifest confirms the serialized ones.

### 4.6 Backgrounds (GEN:888-963, 1145-1151, 1814-1820, 2226-2287, shader 91-135)
* `backgroundFolder = datasets/synthetic/backgrounds` (RKT; 58 files `bg_0000.png`...), `backgroundProbability = 1`, `useFixedSolidBackground = 0`.
  Loads png/jpg/jpeg, shuffles, keeps at most 100, each resized ONCE to a square: centre-crop to `min(w,h)`, then bilinear resize to 1280x1280 (CPU
  `CenterSquareResize`, sample at `(dx+0.5)*cropSize/target-0.5` with `iy=clamp((int)sy,0,cropSize-2)`).
  Generation REFUSES to start if the folder is missing/empty and probability > 0. (No silent fallback.) Solid-colour fallback (only if a run is configured that way) is
  HSL `h=U01, s=U(.05,.4), l=U(.1,.5)` or `defaultBackgroundColor` when `useFixedSolidBackground`.
* In the GPU path the background UV equals the SPLAT UV (`bgUV = srcUV` because both aspects are 1:1): the 1280x1280 square background is effectively
  squashed to the 1280x960 frame (anisotropic 0.75 vertically) and then cropped with the same crop rect as the splat, then bilinear to 192. I.e. the background
  at output pixel (i,j) is `bg_square(u,v)` with `(u,v)` = the same normalised full-frame coordinate as the splat sample. Port with an `F.grid_sample` of the square
  background using the same normalised coords as the splat render. No separate random shift/scale/flip for the background; background selection is the only randomness.
* No hand/arm colour matching, no shadow, no blur of background beyond the global post blur.
* Real passthrough backgrounds (`realBackgroundFolder`) are disabled (`realBackgroundProbability=0`).

### 4.7 Hand occluders (SyntheticHandOccluders.cs; serialized YAML 784-823 identical to C# defaults)
Meshes: XR Hands sample `RightHand.fbx` (guid 56186ccf27ad7864681108ed88349071) and `LeftHand.fbx` (guid bf7151579c38e2a44be94ba8773876c1), rigged
SkinnedMeshRenderer, lit URP material, one directional key light (`ownKeyLight=1`). A Python port needs an equivalent rendering path for opaque lit meshes in
the same camera, composited with the splats by depth. If you cannot render the meshes, hands must be dropped or approximated, and the
`synthetic_augmentation.hands` strings/`hand_occluded` flags would be absent (they are analysis-only, training does not read them).
Per frame (own RNG): hand present with p=0.45; `count = 2` with p=0.25 else 1 (two hands = one left + one right); each hand: `hover` p=0.25 else grip.
```
axis = normalize(tip_w - elbow_w), len = |tip_w - elbow_w|     # world FK, clamped hinge angle? NO: uses the hingeAngle passed = UNCLAMPED sample (GEN:1765, TryGetForearmWorld)
t = U(0.05, 1.05) along forearm;  radius = U(0.14,0.17)*len;  handLen = U(0.34,0.48)*len
perpRef = normalize(ProjectOnPlane(cam - elbow, axis));  phi = (50%: U(-70,70)) else U(0,360);  n = AngleAxis(phi, axis)*perpRef
fingers = Cross(axis, n) * (+/-1);  fingers = AngleAxis(U(-30,30), n) * fingers
rot = LookRotation(fingers, n);  if hover: rot *= Euler(U(-40,40), U(-60,60), U(-40,40))
dist = radius + (hover ? U(0.15,0.6)*len : 0.12*handLen);  palmTarget = elbow + axis*(t*len) + n*dist
scale = handLen / 0.174   (model wrist-to-fingertip 0.174 m); palm bone placed at palmTarget
curl = hover ? U(0,30) : U(35,80);  fingers curl about local X by curl*w*U(0.85,1.15), w = 1/1.1/0.8 for proximal/intermediate/distal; thumb U(-15,25)
glove p=0.35 (gloveColors) else skinTones; colour *= U(0.85,1.1); smoothness glove U(.35,.7) skin U(.15,.45); emission fill U(0.15,0.4) * colour
light: intensity U(0.4,1.6), colour lerp((1,.9,.8),(.85,.92,1), U01), rotation Euler(U(20,80), U(0,360), 0)
```
(Skin tones/glove colours: YAML 809-820.) NOTE: the elbow/tip used for hand placement are the world FK of the UNCLAMPED hinge sample, while the rendered splat arm
is at the CLAMPED angle, so for the ~6.7% out-of-range samples hands are offset by up to 5 deg. Hand vertices are depth tested against splats, opaque, alpha 1.
Label effect: NONE on `visible`. `hand_occluded` is a bool analysis flag set when `MeshCollider.Raycast(camera -> keypoint, dist*0.995)` hits a baked hand mesh
(GEN:2890-2904) for tip, mid (0.5(elbow+tip)) and hinge (elbow). The keypoint stays `visible=true` and `confidence=1`. `synthetic_augmentation.hands` summary string
format: `"right|left" + ":hover|:grip" + ":glove|:skin" + ":t=%.2f"`, joined with `;`.

### 4.8 Floaters / opacity / splat settings
* Floaters removed offline by `clean_splat_ply.py` (2.6). No runtime floater filter.
* Both renderers: `m_SplatScale=1`, `m_OpacityScale=2`, `m_MinOpacity=0`, `m_SHOrder=3`, `m_SHOnly=0`, `m_SortNthFrame=1`, `m_SizeLimitMode=1`,
  `m_MaxWorldSize=0`, `m_MaxScreenSizePx=0` (size limits OFF), `m_RenderMode=0`, `m_Cutouts=[]`. URP renderer feature `m_ResolutionScale=1` and `m_DepthTestAgainstScene=1`
  (URP-*-Standalone-Renderer.asset). So no downscaling; splat accumulation buffer = 1280x960, RGBA16F.
* Per splat (SplatUtilities.compute:353-359): `opacity = min(sigmoid_op * 2.0, 65000)`; cull if `opacity < 1/255`. NOTE the factor 2: opacities are DOUBLED and only the per-fragment alpha is saturated.
* Fragment (RenderGaussianSplats.shader): `alpha = saturate(opacity * exp(-p.p))` where `p` is the quad coordinate; discard if `alpha < 1/255`.
  Quad half-extent in p-units = `min(2, sqrt(max(ln(255*opacity),0)))` (<= 2.83 sigma, effectively lossless vs infinite support).
* Blend: back-to-front premultiplied "over": `C += c*alpha*T` etc. = standard 3DGS compositing. No alpha cutoff other than 1/255, no per-pixel termination.
* 2D covariance (GaussianSplatting.hlsl:56-91): EWA `T = J W`, `W` = 3x3 of the OBJECT->VIEW matrix (so the 0.2 scale, the X mirror and the hinge rotation are all in W),
  `J` uses `focal = width*P00/2` (= fx = 865.69), view x/z and y/z clamped to +/-1.3*tanFovX (the code uses tanFovX for BOTH axes, a quirk), then `cov2d.xx += 0.3, cov2d.yy += 0.3`
  (gsplat `eps2d=0.3` classic mode, identical). Eigen-decomposition: `lambda2 = max(mid - radius, 0.1)`, axes `sqrt(2*lambda)` (max 4096 px).
* SH colour (compute:459-463, ShadeSH GaussianSplatting.hlsl:139-179): `dir = normalize(WorldToObject3x3 * (cam - splat_center_world))`, then ShadeSH negates it, i.e. uses
  `d = splat - cam` in the OBJECT (PLY) frame with the standard 3DGS real SH basis and signs (`C1*(-y*sh1 + z*sh2 - x*sh3)`, `C2` terms, `C3` terms, constants as in
  the reference 3DGS), colour = `max(dc + sum, 0)` (+0.5 already inside dc), NO upper clamp. Evaluated ONCE per splat from the cam position (center eye). Because the
  matrix includes the -1 X mirror and the hinge rotation, `d` is the direction in the UNMIRRORED, unrotated PLY frame. Use `dir_obj = normalize(L^-1 (center_world - cam_pos))`.
* Draw order: depth key = `-(MatrixSortView * center).z` (view-space forward distance of the CENTRE), 16-bit log-quantised between 0.01 and 1000 m:
  `t = saturate(log2(max(d,0.01)/0.01)/log2(1000/0.01)); key = 0xFFFE - uint(t*65534)`, ascending radix sort = back to front. Both parts (upper arm and forearm) are in ONE
  shared sort, interleaved by depth (not per object). Ties within a key bucket are in unspecified order (negligible: 1 step ~ 0.02% of distance).
* Accumulation precision: fp16 YCoCg with checkerboarded chroma, rebuilt in the composite by neighbour weighting (lossy at edges; ignore, a normal RGB accumulation is the
  intended reference).
* Frustum chunk culling and the 32 px margin never remove a visible pixel.

---------------------------------------------------------------------------------------------------------------------

## 5. Crop logic

### 5.1 Arm-relative arc crop (`ComputeArmRelativeCrop`, GEN:3111-3179). `armRelativeCrop=1`, `cropPadding=2`, `arcCropSamples=10`.
Render-resolution coordinates, BOTTOM-LEFT origin (same as `WorldToScreenPoint`).
```
pts = []
for each solver keypoint (elbow_pivot, forearm_tip):
   forearm group: for s in 0..10 (11 samples): angle = lerp(-145, 5, s/10)        # UNCLAMPED range endpoints (hingeAngleRange)
                      p = P + Rx(angle)(kp - P);  world = 0.2*p
   base group:   world = 0.2*kp
   sp = W2S(cam, world); if sp.z <= 0: skip; accumulate min/max of sp.x, sp.y   (NOTE: forearm_mid is not part of the sweep; elbow and tip only)
valid = count; if valid < 2 -> centred fallback crop
vx0=max(minX,0), vx1=min(maxX,1280), vy0=max(minY,0), vy1=min(maxY,960)
if (vx1-vx0 < 48) or (vy1-vy0 < 48): centred fallback
halfX = (vx1-vx0)*0.5*2.0 ; halfY = (vy1-vy0)*0.5*2.0 ; center = ((vx0+vx1)/2, (vy0+vy1)/2)
side = RoundToInt(max(halfX, halfY)*2)            # Unity RoundToInt = banker's rounding (round half to even)
side = max(side, RoundToInt(192*0.55*2) = 211)    # minimum side 211
side = min(side, min(1280, 960) = 960)
x = clamp(RoundToInt(center.x) - side/2 (integer division), 0, 1280-side)
y = clamp(RoundToInt(center.y) - side/2, 0, 960-side)
rect = (x, y, side, side)
```
Centred fallback (`ComputeCenteredCrop`): `cropSize = max(RoundToInt(960*0.65=624), 384) = 624`, `x=(1280-624)/2 = 328`, `y=(960-624)/2 = 168`.
Note the bounding box is of the arc PROJECTION clipped to the frame; keypoints with `sp.z<=0` are skipped, off-frame points still extend the box before clipping.
Arc crops are often huge in this scene (v007: ~86% full-frame 960 side per memory `arc-crop-gate-deadlock.md`), side capped at 960.

### 5.2 Jitter (`ApplyCropJitter`, GEN:3205-3219). `cropJitterFraction = 0.1` (scene; preset says 0.20, v007 used the scene value 0.1? v007 manifest does not record it; the serialized scene value is 0.1)
```
jx = (U01-0.5)*2*0.1*side;  jy = (U01-0.5)*2*0.1*side;  js = 1 + (U01-0.5)*2*0.1
side' = clamp(RoundToInt(side*js), 32, 960)
nx = clamp(RoundToInt(x + 0.5*(side - side') + jx), 0, 1280 - side')
ny = clamp(RoundToInt(y + 0.5*(side - side') + jy), 0, 960 - side')
```
Order of draws: jx, jy, js (in that order).  Jitter is applied AFTER the keypoint alpha validation and BEFORE compositing; the jittered rect is what is written to `crop_rect`.
(The `hand`, `cropRect` also feeds `view_features`.)

### 5.3 Resample to 192x192 (GPU path `useGpuPipeline = 1`, shader DataGenComposite.shader)
For output pixel with UV `(u,v)` in [0,1] (v from the BOTTOM of the target in Unity RT space), `srcUV = (cx0 + u*side)/1280, (cy0 + v*side)/960` (bottom-up), clamped to [0, 0.9999];
sample the 1280x960 splat texture with the default BILINEAR filter (no mipmaps, no antialiasing prefilter: a 960->192 decimation is 5x aliased, which is why
the training pipeline mip-filters on device, see memory `passthrough-feed-is-the-capture.md`). Pixel-centre sampling: output pixel (i,j) samples source
`cx0 + (i+0.5)*side/192` (continuous coords). The label mapping in 1.7 is consistent with this.
The same `srcUV` is used for the background (squashed square image, 4.6).
Composite (shader line 172): `col = splat.rgb * splat.a + bg * (1 - splat.a)`; output alpha 1. SEE 8.5: `splat.rgb` is ALREADY premultiplied, so splat contribution is
multiplied by alpha twice, and the blend happens in linear space.
CPU fallback (`useGpuPipeline=0`) bilinear in byte space; not used.

### 5.4 Keypoints into crop coords
Section 1.7 formula; computed from the JITTERED rect (GEN:1829-1845). `visible_crop = visible_render && 0 <= cx_scaled < side... ` precisely `cx >= 0 && cy >= 0 && cx < side && cy < side`
evaluated on the pre-scale bottom-up offsets `(x_bu - cx0, y_bu - cy0)` (GEN:1842).

---------------------------------------------------------------------------------------------------------------------

## 6. Visibility, occlusion, extras

### 6.1 Per keypoint at render resolution (`ProjectKeypoints`, GEN:2432-2677)
* Project with the camera (pinhole of 3.1). `inBounds = 0 <= x <= 1280 && 0 <= y <= 960 && z > 0`.
* tip and hinge: `visible = inBounds && !selfOccluded`. `selfOccluded` is a ray vs. the BASE renderer's oriented AABB; `baseRenderer` is null in this scene so
  selfOccluded is ALWAYS false (no self-occlusion modelling at all; a hidden elbow keypoint behind the arm is still `visible=true` until the alpha test).
* mid: `dot(camForward, normalize(mid_world - cam_pos)) > 0.05`, then `inBounds` -> visible=1, conf=1. Else visible=0, conf=0 (position still the unclamped projection when in front).
* Not in bounds: `x,y` are the unclamped projection (also for z<=0 the numbers are Unity's W2S which can be meaningless), `visible=false`, `confidence=0`.
* Splat-alpha validation (`splatAlphaValidation=1`, `splatAlphaThreshold=0.05`, GEN:3698-3772): for each still-visible keypoint read the 5x5 alpha block centred at
  `px=clamp(floor(x),0,1279), py=clamp(floor(y_bu),0,959)` of the render target (`y_bu` bottom-up, block origin clamped so it stays inside) and take the MAX alpha byte/255; if `< 0.05`
  the keypoint is demoted to `visible=false, confidence=0`. If NO keypoint is visible after this the frame is dropped (`zero_visible_drops`). The render alpha includes hand pixels (alpha 1) so a
  hand over a keypoint keeps it visible.
* After cropping: `visible &= inside crop`; if no keypoint remains visible the frame is dropped again (GEN:1898-1906). Frames with only some keypoints visible are kept; hidden keypoints
  retain true coordinates (needed by `dataset.py` hidden-keypoint masking: `vis = visible && 0<=x<S && 0<=y<S` after scaling).
* `elbow_hinge` keypoint name rename `elbow_pivot` -> `elbow_hinge`; filtered to tip/mid/hinge and sorted tip, mid, hinge (GEN:2644-2673).

### 6.2 `keypoints_full`
The same 3 labels at render resolution AFTER alpha validation (so `visible/confidence` reflect the alpha demotion) but BEFORE the crop test; coordinates top-down unclamped; `hand_occluded` as above.

### 6.3 `view_features` (UNITY ModelViewFeatures.cs / RKT scripts/view_features.py; must stay identical)
Computed only when `mirrorHorizontally=false && flipVertically=false`. Inputs: `c2w` (camera-to-world, Unity frame), `fx,fy,cx,cy`, `H=960`, jittered `crop_rect` (TOP-DOWN),
`baseRotation = baseTransform.rotation` (identity).
```
u = cx0_td + 0.5*w;  v = cy0_td + 0.5*h                      # crop centre, top-down px
ray_cam = normalize(((u-cx)/fx, ((H - v) - cy)/fy, 1))
ray_world = normalize(R_c2w * ray_cam);  up_world = normalize(R_c2w * (0,1,0))
ray_base = inverse(q_base) * ray_world;  up_base = inverse(q_base) * up_world
view = [ray_base(3), up_base(3), w/fx, 1.0]                   # float32[8]
```
Check against the v007 label: `view_features = [-0.88739,-0.04025,-0.45926,-0.02844,0.99642,-0.07966,1.00392,1.0]` (crop w 869, fx 865.61 -> 1.0039).
`R_c2w` here is the 3x3 of the stored `camera_to_world_m` (row-major, so `c2w[0..2]` is row 0 = (right.x, up.x, fwd.x)). `dataset.py` recomputes from the label; it does not read `view_features`.

### 6.4 Intrinsics / camera_to_world
`camera_to_world_m = Matrix4x4.TRS(cam_pos, cam_rot, 1)` row-major (`m[r,c]`, translation in elements 3,7,11). Columns of the 3x3 are camera right, up, forward in world, Unity frame.

---------------------------------------------------------------------------------------------------------------------

## 7. Determinism and batching
* `UnityEngine.Random.InitState(20261010)` once per run; the whole stream is single-threaded and strictly sequential (frame k depends on k-1 draws, including dropped frames).
  There is no per-frame reseeding, so a parallel Python port must choose its own scheme (e.g. per-frame `Generator(seed, frame_index)`); the statistics, not the stream, should match.
* Frame slot 0 is a warm-up and is not saved (`currentFrame > 0` gate, GEN:1776); the first saved frame is saveIndex 0 = slot 1.
* `totalFrames` counts slots (`maxFrames = totalFrames + 1`), saved <= requested; `generationSeed` and the manifest are the only reproducibility record.
* Photometric session index = `saveIndex / 250`; with dropped frames the session boundaries follow `currentFrame-1`, not the written file count.
* Large runs: parts of 10,000 (v007 used 100,000 per part); merge with `merge_dataset_parts.py` before training; `frameIndexOffset` for continuation runs.
* PNG writes are asynchronous on 3 threads with a pending cap of 256; no effect on content (output bytes are verified identical to `EncodeToPNG`).
* Scene is run in the Editor in Play mode (window `SyntheticKeypointDataGeneratorWindow.cs` buttons: lines 107-129 presets, 308-315 fields; a batch is just StartGeneration with the
  serialized fields). The window also contains a default `outputRoot = D:\data\RobotKeypointTraining\data` (line 554) for a single-run helper; the scene overrides it. No CLI/batch-mode entry point was found.

---------------------------------------------------------------------------------------------------------------------

## 8. Unity-specific pitfalls for the Python port

1. Handedness. Unity is left-handed (+X right, +Y up, +Z forward). gsplat/OpenCV is right-handed with +Y DOWN, +Z forward. Safe approach: do all geometry in Unity component
   coordinates and only convert at the camera: build a 4x4 world->camera in OpenCV axes as `diag(1,-1,1) * W2C_unity` where `W2C_unity = inverse(c2w)`. The determinant of the Unity
   c2w rotation is +1 (a proper rotation of components), the same component matrix is valid as an OpenCV camera after the Y flip. Do NOT additionally flip X. The splat X mirror is
   carried by `diag(-1,1,1)` inside `L` (2.1); apply it to means AND covariances. A Python renderer that treats the PLY as already right-handed would render the arm mirrored.
2. Quaternions: Unity `(x,y,z,w)`; `q*v` = standard `v + 2w(q_v x v) + 2 q_v x (q_v x v)` (matches `view_features._quat_rotate`). `Quaternion.Euler(x,y,z)` = `Rz * Rx * Ry` ordering (z first, then x, then y when applying
   to a vector); only `Euler(a,0,0)` (hinge) and `Euler(180,0,0)` (flip) appear here. `AngleAxis(a, axis)` is the standard Rodrigues rotation.
   `LookRotation(fwd, up)`: right = normalize(cross(up, fwd)), upv = cross(fwd, right). `FromToRotation(a,b)`: shortest-arc quaternion (axis = cross(a,b)); when a and b are antiparallel Unity picks an arbitrary axis (not hit here).
3. Projection / W2S: `WorldToScreenPoint` returns pixels with origin BOTTOM-LEFT, z = view depth along camera forward (positive in front); image centre = (640, 480) exactly (edge convention). In Python:
   `u = fx*X/Z + 640`, `y_bu = fy*Y/Z + 480`, then `y_td = 960 - y_bu`. Pixel-centre rasterisation convention: pixel (i,j) centre at (i+0.5, j+0.5).
4. Row order. `Texture2D.ReadPixels` yields bottom-up memory; `EncodeToPNG` writes row 0 of the texture as the BOTTOM of the PNG, so the saved PNG is upright and labels use `H - y_bu`. If you work with top-down arrays directly there is no flip bug to reproduce:
   just make sure the label formula matches 1.7. `flipVertically=false` in the scene (the old D3D flip hack is OFF).
5. Colour space (high impact, verify). The project is in LINEAR colour space (`ProjectSettings m_ActiveColorSpace: 1`). Splat accumulation (premultiplied, sRGB-valued SH colours) is converted
   with `SRGBToLinear` applied to the PREMULTIPLIED colour and blended `One, OneMinusSrcAlpha` into the camera target (GaussianComposite.shader:140-162). Equivalent to the reference 3DGS image `C` in display (sRGB) space
   if the target is stored sRGB-encoded. With a default `RenderTexture(..., ARGB32)` in linear mode the RT is an sRGB-format target (store = linear->sRGB, sampling = sRGB->linear),
   so the RT readback in `DataGenComposite` sees LINEAR values and the final blend is done in LINEAR light, then re-encoded to sRGB bytes on write. I did not verify the RT's actual format (Quality level "High Fidelity"
   vs "Balanced" HDR flag differs, URP-Balanced `m_SupportsHDR: 1`, Performant `0`, MSAA 4 in both). Expected pipeline for `out_byte`:
   `out_srgb = OETF( EOTF(C_pre) * a + EOTF(bg_srgb) * (1 - a) )`, where `C_pre` is the premultiplied accumulated 3DGS colour (sRGB-valued, clamped to [0,1] on RT storage) and `a` the accumulated alpha;
   NOTE the extra `* a` on an already premultiplied colour (a bug that darkens soft silhouette edges by `a` again). Over opaque pixels (a = 1) this is just `C`.
   RESOLVE EMPIRICALLY (Q2) before trusting: take a v007 image+mask pair and its background and check edge pixels against this formula and against the textbook `C + (1-a)*bg` in sRGB.
6. Hands: render with a real rasteriser path; URP Lit, MSAA 4x. Splat composite depth-tests against the depth buffer with the alpha-weighted splat depth (ZTest LEqual), so
   hands in front hide splats, hands behind are covered, partially (soft alpha) edges follow the premultiplied over.
7. Mask encoding: mask = `(a,a,a,1)` written to an ARGB32 (probably sRGB) target and read back with ReadPixels; if the RT is sRGB the byte equals `OETF(a)*255`, not `a*255`. Training treats the mask only as "arm pixels" for
   blur localisation. If exact parity matters, compare against a real mask (Q2).
8. Alpha of the camera RT: the splat composite writes `dst.a = a + dst.a*(1-a)` onto a (0,0,0,0) clear; the generator's alpha probe and mask rely on this being the splat coverage. HDR/intermediate-format settings
   in URP (B10G11R11 drops alpha) can silently lose it; gsplat just returns alpha, no issue.
9. Sort order / accumulation: gsplat tile-based radix sort by depth works per tile and uses the splat centre depth too; keep the per-pixel front-to-back transmittance. Differences vs Unity: gsplat caps per-splat alpha at 0.999 (Unity: 1.0), stops at T<1e-4; pass `opacities = sigmoid*2` UNCLAMPED
   (Unity applies `saturate(opacity*exp(-power))` per fragment). With `opacity*2` many splats saturate in the core; clamping to 1 before the multiplication would change the render.
10. SH degree 3 with the view direction in the OBJECT frame (8.1/4.8): do not feed gsplat's world-frame `means - campos`. Either pre-evaluate colours per part (`dir_obj` per splat) and call gsplat with `sh_degree=None, colors=[C,N,3]`, or transform cameras into each part's object frame.
11. Pixel centres and bilinear crop: the 192 crop is one bilinear tap of the 1280x960 render per output pixel; do it with `grid_sample(align_corners=False)` on the full-frame render, in the same order (resample, composite, photometric).
    Do not antialias on downscale if you want parity; if you do, document it.
12. Integer/rounding rules: `RoundToInt` (banker's rounding to even) in the crop, `(int)` truncation for bytes, `/2` integer division for `side/2`.
13. The mid keypoint is computed from the transform math with `pivotLocal=(0,0,0)` and the clamped angle; hands use the UNCLAMPED angle (Q1).

---------------------------------------------------------------------------------------------------------------------

## 9. What training reads from a synthetic frame (RKT scripts/dataset.py, view_features.py, augment.py)
`KeypointHeatmapDataset` (`dataset.py:~230-345`):
* files: `images/<stem>.png` (RGB), `labels/<stem>.json`, optional `masks/<foreground_mask_file or stem>.png` (only for forearm arm-blur aug, must be same size as the image).
* label fields read: `keypoints[*].{x,y,visible}` (all 3, positional order tip, mid, hinge; `num_keypoints = len(keypoints)` from the first label), `image_width`, `image_height` (to scale to the 192 input),
  `hinge_angle_degrees` (angle target `/180`), `foreground_mask_file`, plus for view features: `intrinsics.{fx,fy,cx,cy,height|width}`, `camera_to_world_m`, `crop_rect.{x,y,width,height}`, `base_pose.rotation`
  (`view_features.from_label`; if any is missing/degenerate the all-zero "no view" vector is used). Group split reads `synthetic_augmentation.session_id` > `empirical_reference_stem` > `source` prefix `synthetic_empirical:` > `capture_session`/`session_id` > stem
  (`group_key_for_label`).
* Heatmaps: `visible = label.visible && 0 <= x,y < 192` after scaling; hidden keypoints get an all-zero heatmap but keep their coordinate (clamped to +/-4 in norm space). `confidence`, `hand_occluded`, `keypoints_full`, `crop_rect` (except via view), `synthetic_augmentation.*` other than
  the group key, `background_file`, `source` (other than the group key) are NOT read by the loader.
* Image preprocessing: `ToTensor`, `Normalize(mean 0.45, std 0.22)`. Training-time augmentation (`augment.py`: in-plane rotation with keypoint + view update, photometric, arm blur) happens on top.
* Because `view_features.py` needs `camera_to_world_m` with the Unity frame and top-down `crop_rect`, the Python generator MUST write exactly these conventions or the view input breaks silently.

---------------------------------------------------------------------------------------------------------------------

## 10. Verified example (use as a unit test)
v007 frame `part_0000_01480` (label quoted in repo). Tip: `keypoints_full` (449.1626, 175.5717) top-down on the 1280x960 frame; `crop_rect` (0, 31, 869, 869);
crop-local tip `(449.1626-0)*192/869 = 99.2396`, `(175.5717-31)*192/869 = 31.9422` matches the label (99.2396, 31.9422). `crop_rect.y_bu = 960-31-869 = 60`.
Hinge label -138.985 (within [-140,0], clamp inactive).

## 11. Open questions / not determined
* Q1 hinge label vs clamped geometry (2.5): reproduce or fix? Affects ~6.7% of frames by up to 5 deg.
* Q2 Colour/alpha pipeline (8.5, 8.7): is the camera RT sRGB, is the double premultiplication really present on screen, what is the mask byte vs alpha mapping, and is the effect from the
  Editor's active quality level (HDR on/off, MSAA 4)? Needs a 5-minute empirical check on a real v007 pair (image, mask, background `bg_xxxx.png`, label) or a Unity-side probe. I could not
  run Python/render here.
* Q-pose Which pose bank: the scene points at `datasets/real/v002/labels` (v002 labels are flagged corrupt in memory `real-dataset-v003.md` for LABEL geometry; poses may still be fine) and requires
  `schema_version >= 2` and `base_pose`/`kp_local` from the label. The bank files are in `RKT/datasets/real/v002/labels` (not inspected here).
* The cleaned PLYs (inputs of the Unity assets) are not on disk and the exact `clean_splat_ply.py` arguments are unknown; use the Unity `.bytes` files (2.6) as the canonical splat data.
* Hand rendering: the exact mesh files are in the XR Hands package sample (fbx guids in 4.7); an equivalent Python raster (pyrender/nvdiffrast) with the same lighting model (URP Lit, directional light + emission fill + smoothness) is a design choice, not a spec; their pixels cannot be matched exactly.
* Exact UnityEngine.Random stream (Xorshift128+ variant) is not reproducible without re-implementing Unity's generator and call order; only statistical equivalence is possible.
* YCoCg checkerboard chroma reconstruction in the splat composite introduces small chroma errors at silhouettes; not modelled.
* The `E:\RobotKeypointTraining\datasets\synthetic\v007` output tree is not on this machine; only `v007_sample1000` (1,000 frames) and `datasets/synthetic/v005` (older schema) were available for format verification.
* Differences between serialized scene values and `ApplyWideCoveragePreset()`: the scene wins (camera distances, off-axis 0.75, front-sector -90..90 / 0..90, crop jitter 0.1, saturation 1, contrast 1, brightness 0.8-1.2). I did not diff v007's actual label statistics against these (the
  manifest matches on hinge/azimuth/elevation/distance clamp/brightness/contrast/saturation/tint but not on cropJitter, random-prior ranges).
* v007 used the pre-2026-10-19 anisotropic intrinsics (fx 865.6, fy 649.2); current scene gives isotropic fx = fy = 865.69. A new dataset is not label-for-label comparable to v007 in image geometry.
