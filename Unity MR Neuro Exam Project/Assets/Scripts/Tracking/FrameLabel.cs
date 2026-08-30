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
    public int x;
    public int y;
    public float confidence; // 1.0 = fully visible, 0.0 = occluded/out of frame
    public bool visible;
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
}

[Serializable]
public class FrameLabel
{
    // ── v1 fields (unchanged; older tooling still reads these) ──

    public int frame_index;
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

    /// <summary>Keypoint definitions in base-local space.</summary>
    public KpLocalLabel[] kp_local;
}
