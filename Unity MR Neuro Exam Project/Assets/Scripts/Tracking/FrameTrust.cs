using System;

/// <summary>
/// Per-frame trust bitmask for the forearm tracking pipeline (HOT3D-style
/// quality-mask pattern: independent per-frame validity signals combined with
/// AND/OR by consumers instead of scattered booleans).
///
/// Flags are POSITIVE trust signals: set = the check passed, clear = the check
/// failed or could not be evaluated. Producers:
///   ForearmKeypointDetector — ArcCropValid, PeakTip/Mid/Hinge, Collinear
///   HingeAngleEstimator     — DirectModelAngle, TipMidRatio, AngleAgreement, PhysicalRange, PivotRayAdmitted
///
/// Consumers: the estimator/EKF measurement gates, TrackingDebugVisualizer, and
/// the real-capture labeler (written into label JSON as trust_flags for offline
/// training-data curation).
/// </summary>
[Flags]
public enum FrameTrust
{
    None             = 0,
    /// <summary>Crop came from the projected prior pose, not a stale/centered fallback.</summary>
    ArcCropValid     = 1 << 0,
    /// <summary>Tip peak confidence above threshold.</summary>
    PeakTip          = 1 << 1,
    /// <summary>Mid peak confidence above threshold.</summary>
    PeakMid          = 1 << 2,
    /// <summary>Hinge peak confidence above threshold.</summary>
    PeakHinge        = 1 << 3,
    /// <summary>Tip/mid/hinge collinearity gate evaluated and passed.</summary>
    Collinear        = 1 << 4,
    // 1 << 5 (formerly HandClear) removed 2026-07-12 with the hand-occlusion veto —
    // left unassigned rather than renumbering, since trust_flags is persisted into
    // real-capture label JSON and other bit values must stay stable.
    /// <summary>Diagnostic: one joint reprojection solution explains both tip and mid.</summary>
    TipMidRatio      = 1 << 6,
    /// <summary>Diagnostic: solution is unambiguous and inside the residual-quality budget.</summary>
    AngleAgreement   = 1 << 7,
    /// <summary>Diagnostic: solved angle lies inside the configured search bounds.</summary>
    PhysicalRange    = 1 << 8,
    /// <summary>Hinge ray passed the anchor-distance admission gate and the warm-up
    /// streak, and was appended to the pivot triangulation buffer.</summary>
    PivotRayAdmitted = 1 << 9,
    /// <summary>The joint angle came directly from the trained ONNX angle head.</summary>
    DirectModelAngle = 1 << 10,
    /// <summary>The crop fed to the model is a genuine square framing produced by the
    /// arc, full-view-scan or recovery path — NOT a stale/centred fallback. Set
    /// independently of <see cref="ArcCropValid"/>, which additionally requires that
    /// the crop came from the projected prior pose.
    ///
    /// Added 2026-08-29 after measuring the fine-tune set. In datasets/real/v003,
    /// 2790 of 3230 crops are exactly 960x960 and 1189 of those are literally
    /// (0,0,960,960) — the very tile the full-view scanner emits. A full-view crop is
    /// therefore the MOST in-distribution input this model ever sees, so treating
    /// "not ArcCropValid" as "out of distribution" was factually wrong, and it
    /// deadlocked the direct-angle path (see HingeAngleEstimator.EmitDirectModelAngle).</summary>
    CropInDistribution = 1 << 11,
}
