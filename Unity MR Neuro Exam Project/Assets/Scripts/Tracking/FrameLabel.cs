using System;
using System.Collections.Generic;
using UnityEngine;

// Training-label schema, shared by the synthetic generator
// (SyntheticKeypointDataGenerator) and on-device real capture
// (ForearmKeypointDetector). Everything here must stay JsonUtility-serializable:
// public fields only, no dictionaries, no nullables, no properties.

[Serializable]
public class KeypointLabel
{
    public string name;
    /// <summary>Sub-pixel position, top-down pixels of the labelled image. Floats since
    /// 2026-10-14: integer rounding cost up to 0.5 px at 192 (2.5 px on a 960 crop), the
    /// same order as the error budget. Readers already parse these as numbers.</summary>
    public float x;
    public float y;
    public float confidence; // 1.0 = fully visible, 0.0 = occluded/out of frame
    public bool visible;
    /// <summary>Synthetic: the keypoint is inside the image but covered by a rendered
    /// hand. It stays visible=true — its position is still defined and learnable from the
    /// rest of the forearm — so this flag is for analysis only.</summary>
    public bool hand_occluded;
}

/// <summary>Pinhole intrinsics for the frame a label was captured from.</summary>
[Serializable]
public class IntrinsicsLabel
{
    public float fx, fy, cx, cy;
    public int width, height;
}

/// <summary>Pixel rect (top-down image coordinates).</summary>
[Serializable]
public class RectLabel
{
    public int x, y, width, height;
}

[Serializable]
public class PoseLabel
{
    public Vector3 position;
    public Quaternion rotation;
}

/// <summary>A keypoint's definition in base-local space, so labels can be re-derived offline.</summary>
[Serializable]
public class KpLocalLabel
{
    public string name;
    public Vector3 local_position;
    public int group; // KeypointGroup: 0 = Base, 1 = Forearm
    /// <summary>How the final world keypoint is derived. In particular,
    /// forearm_mid is the final midpoint of elbow_hinge and forearm_tip;
    /// local_position is only its zero-angle reference.</summary>
    public string derivation;
}

/// <summary>Synthetic-only augmentation values needed for deterministic calibration.</summary>
[Serializable]
public class SyntheticAugmentationLabel
{
    /// <summary>
    /// Stem of the real label whose camera pose this frame replays, or "" when the
    /// frame came from the bounded random prior instead.
    ///
    /// Together with <see cref="session_id"/> this is the GROUP KEY for building an
    /// honest train/val split. maxEmpiricalSamples = 10,000 reference poses against a
    /// 100k render batch means ~10 near-duplicate renders per reference pose (~50 for
    /// a 500k batch), so a frame-level random split puts near-duplicates of essentially
    /// every validation frame into training. That is what let a 34°-wide training set
    /// certify at 4.36° val MAE / 94.3% PCK while failing by 22.6° on device.
    /// </summary>
    public string empirical_reference_stem;

    /// <summary>
    /// Group key for frames with no empirical reference: a stable id for the
    /// independent pose draw this frame belongs to. Never empty — random-prior frames
    /// get their own per-frame id so the group split treats them as independent,
    /// which they are.
    /// </summary>
    public string session_id;
    public float empirical_azimuth_delta_degrees;
    public float empirical_elevation_delta_degrees;
    public float empirical_distance_scale;
    public float empirical_reference_distance_meters;
    public float empirical_output_distance_meters;
    public float applied_gamma;
    public float applied_brightness;
    public float applied_contrast;
    public float applied_tint_r;
    public float applied_tint_b;
    /// <summary>Rendered examiner hands this frame (SyntheticHandOccluders summary, e.g.
    /// "right:grip:skin:t=0.82"); "" = none.</summary>
    public string hands;
}

[Serializable]
public class FrameLabel
{
    // ── v1 fields (unchanged; older tooling still reads these) ──

    public int frame_index;

    /// <summary>Which robot the frame shows: "arm" (default, also every synthetic label) or "leg"
    /// (real captures while LimbRigManager's active limb is the leg; ankle = elbow_hinge, toe =
    /// forearm_tip by naming contract).</summary>
    public string limb = "arm";
    /// <summary>Vision model active at capture (e.g. "ft_018", "synth_019"); "" when unknown.</summary>
    public string model_name;

    public float hinge_angle_degrees;
    public Vector3 camera_position;
    public Quaternion camera_rotation;
    public List<KeypointLabel> keypoints;
    public int image_width;
    public int image_height;

    /// <summary>Label provenance: "" = synthetic generator, "ble_auto" = legacy on-device
    /// 192px crop capture, "ble_auto_full" = full-frame capture with verified alignment,
    /// "unverified" = full-frame image saved before alignment was confirmed (no labels),
    /// "manual_full" = hand-labeled full frame.</summary>
    public string source;

    /// <summary>FrameTrust bitmask at capture time (real captures only) — used to
    /// curate the auto-labeled set before fine-tuning.</summary>
    public int trust_flags;

    // ── v2 fields ───────────────────────────────────────────────
    //
    // v1 captured only a 192px crop and none of the geometry behind it, so a session
    // whose anchor was slightly off could never be re-cropped or corrected — it could
    // only be thrown away. Everything below exists so a full frame plus its label is
    // enough to re-derive the keypoints offline under a corrected base pose, or to
    // re-crop under a different crop policy, without recapturing.

    /// <summary>2 for the full-frame schema. Absent/0 means a v1 label.</summary>
    public int schema_version;

    /// <summary>Real captures: the capture run (session directory) this frame belongs to.
    /// Frames of one run are near-duplicates at 10 Hz, so train/val/test splits group on
    /// it (see dataset.group_key_for_label).</summary>
    public string capture_session;

    /// <summary>Image file this label belongs to, e.g. "real_00042.jpg".</summary>
    public string image_file;

    /// <summary>Synthetic-only: aligned grayscale splat-alpha mask filename.</summary>
    public string foreground_mask_file;

    /// <summary>Synthetic-only: background image used for this frame.</summary>
    public string background_file;

    /// <summary>Synthetic-only: exact pose and photometric augmentation provenance.</summary>
    public SyntheticAugmentationLabel synthetic_augmentation;

    /// <summary>CameraFrameData.Timestamp at capture.</summary>
    public float timestamp;

    /// <summary>"ble" | "ekf" | "none" — where hinge_angle_degrees came from.</summary>
    public string hinge_source;

    /// <summary>Uncalibrated sensor reading, before angleMultiplier/angleOffset.
    /// Kept so a bad BLE calibration can be re-derived after the fact.</summary>
    public float hinge_angle_raw;

    /// <summary>Seconds between the hinge reading and this frame. Large values mean
    /// the angle was stale and the label should be treated as suspect.</summary>
    public float hinge_age_seconds;

    /// <summary>Camera sensor exposure → frame noticed by the app (ms); -1 when unknown.
    /// hinge_age_seconds is measured between notice times, so a moving arm's label angle
    /// is off by roughly angular_velocity × (hinge_age + camera_lag).</summary>
    public float camera_lag_ms = -1f;

    /// <summary>Whether the operator had visually confirmed the FK keypoints against
    /// the physical arm when this frame was taken. False means do not train on it.</summary>
    public bool alignment_confirmed;

    public IntrinsicsLabel intrinsics;

    /// <summary>Camera-to-world as 16 floats, row-major (Matrix4x4 m00,m01,... order).
    /// Authoritative over camera_position/camera_rotation — it avoids any
    /// Unity-vs-numpy quaternion convention mismatch in offline tooling.</summary>
    public float[] camera_to_world_m;

    /// <summary>The crop the device actually fed the model, in full-frame pixels.</summary>
    public RectLabel crop_rect;

    /// <summary>True when the arc crop failed and a fallback rect was used.</summary>
    public bool crop_was_fallback;

    public bool priors_valid;

    /// <summary>Physical geometry-base pose the keypoints were forward-kinematically derived from.</summary>
    public PoseLabel base_pose;

    public Vector3 base_scale;
    public Vector3 hinge_pivot_local;
    public Vector3 hinge_axis_local;

    /// <summary>Forearm rotation offset (Euler degrees) in force at capture — the
    /// operator's virtual-to-real alignment correction.</summary>
    public Vector3 forearm_rotation_offset;

    /// <summary>The rotation the forward kinematics actually applied about the hinge pivot:
    /// <c>Euler(authoredZero + offset) * Inverse(Euler(authoredZero))</c>. It equals
    /// <c>Euler(forearm_rotation_offset)</c> only when the hinge transform's authored local
    /// rotation is identity, so offline re-derivation must prefer this field. An all-zero
    /// value means a label written before the field existed.</summary>
    public Quaternion forearm_rotation_offset_delta;

    /// <summary>Keypoint definitions in base-local space.</summary>
    public KpLocalLabel[] kp_local;

    // ── Model view input (2026-10-14) ───────────────────────────

    /// <summary>The ModelViewFeatures vector for this frame (what the runtime feeds the
    /// model's "view" input). Training recomputes it from the fields above
    /// (view_features.py); this copy is the parity check between the C# and Python
    /// implementations. Empty when the base pose was unknown.</summary>
    public float[] view_features;

    /// <summary>Synthetic: every keypoint projected into the FULL render (top-down px),
    /// unclamped, even when outside the crop or the frame. The crop-local `keypoints`
    /// only say "invisible" for those; this says where they are, which is what the
    /// crop-coverage analysis (how many off-crop keypoints are still in the frame) needs.</summary>
    public List<KeypointLabel> keypoints_full;

    // ── Hands (real captures, 2026-10-14) ───────────────────────

    /// <summary>Quest hand tracking at capture time, one entry per hand skeleton in the
    /// scene. Empty for synthetic data and for captures before the field existed.</summary>
    public HandJointsLabel[] hands;

    /// <summary>Summary over all tracked hands: smallest image distance (full-frame px)
    /// from any hand joint to each labelled keypoint. -1 when no hand is tracked.
    /// "hand on the forearm" ≈ min_hand_dist_tip_px small or min_hand_dist_forearm_m &lt; ~0.05.</summary>
    public float min_hand_dist_tip_px = -1f;
    public float min_hand_dist_mid_px = -1f;
    public float min_hand_dist_hinge_px = -1f;

    /// <summary>Smallest 3D distance (metres) from any tracked hand joint to the labelled
    /// elbow→tip segment. -1 when no hand is tracked.</summary>
    public float min_hand_dist_forearm_m = -1f;

    /// <summary>Hand poses are read when the frame is noticed, not at exposure: they lag
    /// the image by about camera_lag_ms. Recorded so a motion-aware filter can widen its
    /// tolerance.</summary>
    public string hands_timing = "";

    // ── Stereo (real captures, 2026-10-14) ──────────────────────

    /// <summary>The other passthrough camera's image saved with this frame, for the stereo
    /// pilot. valid=false when no stereo pair was captured.</summary>
    public StereoLabel stereo;
}

/// <summary>Second-camera image paired with a full-frame capture.</summary>
[Serializable]
public class StereoLabel
{
    public bool valid;
    public string camera;              // "Left" / "Right"
    public string image_file;          // relative to the session dir, e.g. images_right/real_00042.jpg
    /// <summary>Row-major 4x4 camera-to-world of the second camera = primary camera_to_world_m
    /// × primary_to_secondary_m (same convention as camera_to_world_m).</summary>
    public float[] camera_to_world_m;
    /// <summary>Row-major 4x4 rigid lens-to-lens transform (second camera in the primary
    /// camera frame), averaged over simultaneous GetCameraPose() pairs.</summary>
    public float[] primary_to_secondary_m;
    public int extrinsic_samples;
    public float baseline_m;
    public IntrinsicsLabel intrinsics;
    /// <summary>Second-camera image timestamp minus the primary's (ms). Large values mean
    /// the pair is not simultaneous and should be dropped or motion-compensated.</summary>
    public float timestamp_offset_ms;
}

/// <summary>One hand's joints at capture time (OVRSkeleton bone order).</summary>
[Serializable]
public class HandJointsLabel
{
    public string hand;            // "left" / "right"
    public bool tracked;
    public bool high_confidence;
    public Vector3[] joints_world;
    /// <summary>Joints projected into this frame (top-down full-frame px); (-1,-1) when
    /// behind the camera.</summary>
    public Vector2[] joints_px;
}
