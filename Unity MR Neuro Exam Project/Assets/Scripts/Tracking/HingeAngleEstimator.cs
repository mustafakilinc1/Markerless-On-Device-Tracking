using System.Collections.Generic;
using UnityEngine;

public enum HingeObservationSource
{
    None,
    DirectModel,
    LegacyGeometry,
    /// <summary>Keypoint reprojection fused with the network angle as a prior. Still
    /// carries the raw network angle, so Calibrate Vision can fit it.</summary>
    Fused,
}

public static class HingeObservationSourceExtensions
{
    /// <summary>True for observations whose RawDirectModelAngleDeg is the network's angle
    /// output — what Calibrate Vision fits — whichever estimator produced the emitted angle.</summary>
    public static bool CarriesNetworkAngle(this HingeObservationSource s)
        => s == HingeObservationSource.DirectModel || s == HingeObservationSource.Fused;
}

/// <summary>Immutable evidence snapshot emitted exactly once for every processed detection.</summary>
public readonly struct HingeObservation
{
    public readonly float CaptureTimestamp;
    public readonly float EmitTimestamp;
    public readonly float RawDirectModelAngleDeg;
    public readonly float CorrectedAngleDeg;
    public readonly float EmittedAngleDeg;
    public readonly HingeObservationSource Source;
    public readonly float RawConfidence;
    public readonly float ScaledConfidence;
    public readonly FrameTrust TrustFlags;
    public readonly HingeAngleEstimator.RejectReason RejectReason;
    public readonly RectInt CropRect;
    public readonly bool ArcFramed;
    public readonly bool CropInDistribution;
    public readonly float TipConfidence;
    public readonly float MidConfidence;
    public readonly float HingeConfidence;
    public readonly float KeypointDisagreementPx;
    public readonly bool PassedEstimatorGates;
    public readonly bool WasClamped;
    /// <summary>The network's learned angle uncertainty (angle_sigma_degrees); 0 when the model has none.</summary>
    public readonly float ModelAngleSigmaDeg;
    /// <summary>The network's per-keypoint presence (tip, mid, hinge); NaN when the model has none.</summary>
    public readonly Vector3 KeypointPresence;

    public HingeObservation(float captureTimestamp, float emitTimestamp,
        float rawDirectModelAngleDeg, float correctedAngleDeg, float emittedAngleDeg,
        HingeObservationSource source, float rawConfidence, float scaledConfidence,
        FrameTrust trustFlags, HingeAngleEstimator.RejectReason rejectReason,
        RectInt cropRect, float tipConfidence, float midConfidence, float hingeConfidence,
        float keypointDisagreementPx, bool passedEstimatorGates, bool wasClamped,
        float modelAngleSigmaDeg = 0f, Vector3 keypointPresence = default)
    {
        ModelAngleSigmaDeg = modelAngleSigmaDeg;
        KeypointPresence = keypointPresence;
        CaptureTimestamp = captureTimestamp;
        EmitTimestamp = emitTimestamp;
        RawDirectModelAngleDeg = rawDirectModelAngleDeg;
        CorrectedAngleDeg = correctedAngleDeg;
        EmittedAngleDeg = emittedAngleDeg;
        Source = source;
        RawConfidence = rawConfidence;
        ScaledConfidence = scaledConfidence;
        TrustFlags = trustFlags;
        RejectReason = rejectReason;
        CropRect = cropRect;
        ArcFramed = (trustFlags & FrameTrust.ArcCropValid) != 0;
        CropInDistribution = (trustFlags & FrameTrust.CropInDistribution) != 0;
        TipConfidence = tipConfidence;
        MidConfidence = midConfidence;
        HingeConfidence = hingeConfidence;
        KeypointDisagreementPx = keypointDisagreementPx;
        PassedEstimatorGates = passedEstimatorGates;
        WasClamped = wasClamped;
    }
}

/// <summary>
/// 1-DOF hinge angle estimator. Angle-enabled models use their direct regression
/// output as the primary measurement; older models can fall back to reprojection.
///
/// When the hinge keypoint is visible, its camera ray owns pivot POSITION: the
/// solver jointly searches pivot depth along that ray and hinge angle, then scores
/// the projected tip/mid pixels. Rendered-avatar translation is therefore not an
/// input to the visual measurement. A multi-view triangulated pivot or the most
/// recent vision pivot is used only when the current hinge keypoint is unavailable.
///
/// WHY (2026-08-19 rewrite): the previous version recovered each keypoint's depth
/// by intersecting its view ray with the hinge rotation plane, and only rejected
/// the intersection when |dot(rayDir, axis)| < 1e-6. In the natural viewing pose —
/// looking at the forearm roughly perpendicular to the flexion axis — that dot
/// product measures ~0.06-0.10 on device, so the ray is nearly PARALLEL to the
/// plane and the intersection amplifies every error by ~1/dot ≈ 16×. Measured
/// against the logged 2026-08-19 session geometry, a 2 cm pivot error (well inside
/// the accepted triangulation residual) produced a 58° tip-vs-mid split, while the
/// same error at a well-conditioned viewing angle produced 0.4°. That split then
/// failed every downstream agreement gate, so the EKF took zero vision updates in
/// a 95 s run. Reprojection never recovers depth, so the degeneracy does not
/// exist: the near-parallel view is the case where the arm sweeps WIDEST across
/// the image, i.e. the best-conditioned one.
///
/// It also collapses the old two-estimates-must-agree scheme into one solve: a
/// single θ that explains both pixels is strictly stronger evidence than two
/// independently-unprojected angles landing near each other, it degrades
/// gracefully to one keypoint, and its residual is a real confidence rather than
/// a heuristic.
///
/// The hinge pivot is triangulated from multi-frame elbow_hinge detections and
/// does NOT depend on the 3DGS model placement. Axis and zero reference come from
/// the anchor rotation (trusted).
///
/// Emits (hingeAngleDeg, confidence) for KalmanPoseFusion.
/// </summary>
public class HingeAngleEstimator : MonoBehaviour
{
    // ── Events ──────────────────────────────────────────────────

    /// <summary>
    /// (hingeAngleDeg, confidence, captureTimestamp) — confidence ≤ 0 means no valid
    /// estimate. captureTimestamp is the Time.realtimeSinceStartup of the camera frame
    /// the angle was measured from, NOT the emit time: the consumer must age the
    /// measurement by (Time.realtimeSinceStartup - captureTimestamp) before fusing it.
    /// </summary>
    public event System.Action<float, float, float> OnHingeAngleEstimated;
    public event System.Action<HingeObservation> OnHingeObservation;

    /// <summary>Capture time of the frame currently being processed, carried to every emit site.</summary>
    private float _captureTimestamp;

    // ── Inspector ───────────────────────────────────────────────

    [Header("Direct Model Angle")]
    [Tooltip("Use the ONNX angle_degrees output before any virtual-arm or reprojection geometry.")]
    [SerializeField] private bool preferDirectModelAngle = true;
    [Tooltip("Use the legacy keypoint reprojection solve only when the loaded model has no finite angle output.")]
    [SerializeField] private bool allowLegacyGeometryFallback = true;
    [Tooltip("Confidence multiplier applied to the direct model angle when the crop was " +
             "in-distribution but NOT arc-framed (full-view scan or recovery tile). Such a " +
             "crop is common in the fine-tune set so the angle is usable, but the prior it " +
             "would correct is by definition stale, so it is de-rated rather than trusted " +
             "outright. Must stay high enough to clear KalmanPoseFusion's " +
             "minVisualHingeConfidence (0.12) on a decent detection, or the direct path " +
             "cannot bootstrap the prior and the pipeline deadlocks.")]
    [Range(0f, 1f)]
    [SerializeField] private float nonArcCropConfidenceScale = 0.6f;
    [Tooltip("Emit no angle from recovery or full-view crops; they then only re-seed the arc " +
             "crop. On the 10/24 device sweeps those crops were 31% of detections and 16% of " +
             "their accepted angles were > 30° off, against 3% on arc crops. Off by default; " +
             "session A/B via TrackingSessionConditions.")]
    [SerializeField] private bool rejectNonArcCropAngles = false;

    /// <summary>Runtime switch for the session A/B (TrackingSessionConditions).</summary>
    public bool RejectNonArcCropAngles
    {
        get => rejectNonArcCropAngles;
        set => rejectNonArcCropAngles = value;
    }

    /// <summary>Runtime switch for the session A/B: fused keypoint+network angle vs the direct
    /// network angle.</summary>
    public bool UseFusedAngle
    {
        get => useFusedAngle;
        set => useFusedAngle = value;
    }
    [Tooltip("Reject the direct model angle when the coordinate head's keypoints_norm " +
             "disagrees with the heatmap peaks. This is the only available check on a " +
             "confidently-wrong angle: ModelAngleConfidence is derived from the heatmap " +
             "peaks and stays high on exactly those frames. Needs no geometry, base pose " +
             "or anchor. Off = pre-2026-08-29 behaviour.")]
    [SerializeField] private bool rejectInconsistentModelAngle = true;
    [Tooltip("Max coordinate-head vs heatmap disagreement, in MODEL-INPUT pixels, with all " +
             "three peaks found. Calibrated on 3230 v003 frames: good frames average " +
             "2.84 px and only 0.3% exceed 6.")]
    [SerializeField] private float angleKeypointAgreementPx = 6f;
    [Tooltip("Tighter budget when the hinge peak is missing, because the check then " +
             "averages over two keypoints instead of three. 4 of the 14 worst angle " +
             "failures in v003 are hinge-missing frames that pass the 6 px budget.")]
    [SerializeField] private float angleKeypointAgreementPxNoHinge = 2f;
    [Tooltip("Reject the direct model angle when the model's own learned uncertainty " +
             "(angle_sigma_degrees) is above Max Model Angle Sigma Deg. Off by default. " +
             "Replayed on 580 held-out v004 frames (ft_014_epoch3, analysis/gate_replay.py): " +
             "on top of the kp/peak check, 5° keeps 88% of frames, lowers MAE 6.7°→6.0° and " +
             "drops 5 of the 14 >30° errors that check lets through. No effect on models " +
             "without the sigma output.")]
    [SerializeField] private bool rejectHighModelAngleSigma = false;
    [SerializeField] private float maxModelAngleSigmaDeg = 5f;
    [Tooltip("Affine calibration applied only to the raw direct-model angle.")]
    [SerializeField] private float visionAngleGain = 1f;
    [SerializeField] private float visionAngleBias;
    // Angle-dependent correction from Calibrate Vision (knots on the raw angle). When set it
    // replaces gain/bias; see VisionAngleCorrection.
    private float[] _visionCurveKnots;
    private float[] _visionCurveCorrections;

    [Header("Fused Angle (keypoints + network prior)")]
    [Tooltip("Solve the hinge angle from the tip/mid keypoints through the SAME forward " +
             "kinematics the auto-labeler uses (ForearmKeypointDetector.GetKeypointsWorld, " +
             "forearm rotation offset included), with the network angle as a prior whose " +
             "variance grows when its decode disagrees with the peaks. Replay on v003 " +
             "(the August 2026 baseline, identical detections, optimistic — the August 2026 baseline was fine-tuned there): " +
             "network alone 6.4° MAE, fused ~1°, and < 4° with 4 cm of injected anchor error. " +
             "NOT yet validated on a real-arm session. Off = the direct/legacy paths below, unchanged.")]
    [SerializeField] private bool useFusedAngle = false;
    [Tooltip("Keypoint σ in MODEL-INPUT px at full peak confidence (scaled to full-frame px " +
             "by the crop and divided by the peak confidence).")]
    [SerializeField] private float fusedKeypointSigmaInputPx = 1.5f;
    [Tooltip("Network-angle prior σ (degrees) when its decode agrees with the peaks.")]
    [SerializeField] private float fusedPriorSigmaDeg = 8f;
    [Tooltip("When the model exports angle_sigma_degrees (2026-10-14+ models), use its " +
             "learned per-frame σ as the prior's base width instead of Fused Prior Sigma Deg. " +
             "The kpDis and weak-peak terms below are still added: they are evidence the " +
             "network cannot see about itself. No effect on models without the output.")]
    [SerializeField] private bool useLearnedAngleSigma = true;
    [Tooltip("Floor (degrees) on the learned σ, so an over-confident head can never pin the " +
             "fused solve to the network angle.")]
    [SerializeField] private float learnedAngleSigmaFloorDeg = 2f;
    internal float? SessionLearnedSigmaFloorDeg { get; set; }
    public float EffectiveLearnedSigmaFloorDeg => SessionLearnedSigmaFloorDeg ?? learnedAngleSigmaFloorDeg;
    [Tooltip("Added prior σ per model-input px of keypoints_norm-vs-peak disagreement " +
             "(kpDis). The angle head reads a global soft-argmax; when that drifts from the " +
             "peaks the angle is where the >30° tail lives (Phase 0, 25 of 27 tail frames).")]
    [SerializeField] private float fusedPriorGapGainDegPerPx = 0.5f;
    [Tooltip("Added prior σ (degrees) when any peak is below Fused Weak Peak Conf.")]
    [SerializeField] private float fusedPriorWeakPeakDeg = 10f;
    [Range(0f, 1f)] [SerializeField] private float fusedWeakPeakConf = 0.4f;
    [Tooltip("Translate the projected arm so its elbow lands on the detected hinge peak " +
             "before fitting. Absorbs anchor TRANSLATION error (replay: 4 cm costs 3.8° with it, " +
             "7.5° without).")]
    [SerializeField] private bool fusedHingeShift = true;
    [Tooltip("Posterior σ (degrees) that maps to confidence 1; confidence falls as ref/σ.")]
    [SerializeField] private float fusedConfidenceRefDeg = 3f;
    [Tooltip("Reject a frame before the fused solve when its keypoints disagree with the angle head " +
             "or the head's own σ is high. Without it the fused path emitted every frame, so 30-50 px " +
             "kpDis / 40° σ garbage reached the display (EKF hinge cov sits at its ceiling, so nothing " +
             "smooths it). Replayed on the 2026-12-04 real-arm session (ft_016, both solo verify runs): " +
             "jumps >30° while the arm was still 20 → 2/min, median error 11.9° → 4.2° together with " +
             "the 0.139 arm scale, for 32% of frames.")]
    [SerializeField] private bool fusedRejectUnreliable = true;
    [Tooltip("Max keypoints_norm-vs-peak disagreement (kpDis, the same px value the estimator log records) for a fused frame.")]
    [SerializeField] private float fusedMaxKeypointDisagreementPx = 4f;
    [Tooltip("Max learned angle σ (degrees) for a fused frame. Ignored by models without the output.")]
    [SerializeField] private float fusedMaxModelAngleSigmaDeg = 10f;

    [Header("Reprojection Solve")]
    [Tooltip("Minimum individual keypoint confidence to use it in the solve.")]
    [Range(0f, 1f)] [SerializeField] private float minKeypointConf = 0.1f;
    [Tooltip("Coarse sweep step (degrees) over the physical hinge range. The best coarse " +
             "bracket is then refined by golden-section search, so this only has to be fine " +
             "enough to not skip a basin (the reprojection curve has at most two minima).")]
    [Range(0.5f, 5f)] [SerializeField] private float coarseStepDeg = 2f;
    [Tooltip("Legacy severe-mismatch reference retained for serialized compatibility. " +
             "Reprojection residual now lowers confidence continuously instead of hard-rejecting.")]
    [SerializeField] private float maxReprojErrPx = 45f;
    [Tooltip("Residual scale (pixels) for confidence and the diagnostic Q flag. Confidence uses " +
             "a smooth heavy-tailed curve rather than reaching zero here. Sized from the edit-mode sweep: with a " +
             "converged triangulated pivot and 6 px of keypoint noise the residual sits near " +
             "7 px, a 1 cm pivot error near 12 px, and a 2 cm error near 21 px.")]
    [SerializeField] private float reprojConfZeroPx = 24f;
    [Tooltip("A keypoint whose own residual at the joint solution exceeds this (pixels) is " +
             "treated as a mis-detection, dropped, and the angle re-solved from the survivor. " +
             "This replaces the old tip/mid ratio + disagreement gates: a single angle that " +
             "explains both pixels is a strictly stronger check than two angles agreeing.")]
    [SerializeField] private float maxKeypointReprojErrPx = 32f;
    [Tooltip("The circle projects to an ellipse, so one pixel can match two angles. When a " +
             "second, well-separated minimum sits within this many pixels of the best one the " +
             "frame is flagged ambiguous: the branch nearest the last emitted angle is taken " +
             "and confidence is scaled by the ambiguous factor below.")]
    [SerializeField] private float ambiguityMarginPx = 6f;
    [Tooltip("Angular separation (degrees) required before two coarse minima count as " +
             "genuinely different solutions rather than one basin.")]
    [SerializeField] private float ambiguitySeparationDeg = 15f;
    [Tooltip("Confidence multiplier when only one keypoint survived the solve.")]
    [Range(0.1f, 1f)] [SerializeField] private float singleKeypointConfScale = 0.7f;
    [Tooltip("Confidence multiplier when the solution is two-way ambiguous.")]
    [Range(0.05f, 1f)] [SerializeField] private float ambiguousConfScale = 0.4f;
    [Tooltip("Confidence multiplier while the pivot is still the hinge-ray/anchor fallback " +
             "rather than a converged triangulation. A displaced pivot can admit a WRONG angle " +
             "that still reprojects well — the edit-mode sweep found 9/210 such cases with a " +
             "2 cm pivot error, some past 15° error at only ~5 px residual, and none of them " +
             "flagged ambiguous. The residual cannot see that failure, so pivot provenance has " +
             "to be priced in separately.")]
    [Range(0.05f, 1f)] [SerializeField] private float fallbackPivotConfScale = 0.35f;
    [Tooltip("Where the 'mid' keypoint sits along hinge→tip. Matches SparsePoseSolver's " +
             "forearm_mid definition (elbow + dir * length * 0.5).")]
    [Range(0.2f, 0.8f)] [SerializeField] private float midFraction = 0.5f;

    [Header("Vision-Owned Pivot")]
    [Tooltip("Nearest camera-to-hinge depth considered by the joint hinge-ray solve (metres).")]
    [SerializeField] private float minPivotDepthM = 0.20f;
    [Tooltip("Farthest camera-to-hinge depth considered by the joint hinge-ray solve (metres).")]
    [SerializeField] private float maxPivotDepthM = 2.50f;
    [Tooltip("Coarse pivot-depth step. The best angle/depth cell is refined locally, so 0.10 m " +
             "keeps the device search inexpensive without limiting final precision.")]
    [SerializeField] private float pivotDepthStepM = 0.10f;
    [Tooltip("Confidence multiplier when a recent vision-derived pivot is reused because the " +
             "current frame has no usable hinge keypoint.")]
    [Range(0.1f, 1f)] [SerializeField] private float recentVisionPivotConfScale = 0.75f;

    [Header("Triangulator")]
    [Tooltip("Minimum camera-pose spread (metres) before triangulated pivot is trusted.")]
    [SerializeField] private float minBaseline = 0.10f;
    [Tooltip("Maximum rays to buffer for triangulation.")]
    [Range(10, 200)] [SerializeField] private int maxRays = 100;
    [Tooltip("Minimum hinge detection confidence to contribute a ray. Raised 0.15→0.30 " +
             "(2026-07-10): degenerate close-up crops produced confident-but-wrong hinge " +
             "detections at 0.15–0.3 that poisoned the least-squares pivot for the rest " +
             "of the session.")]
    [Range(0.1f, 1f)] [SerializeField] private float minHingeConfForRay = 0.30f;
    [Tooltip("Maximum mean point-to-ray residual (metres) for the triangulated pivot to be " +
             "trusted. Above this the solve is contaminated by outlier rays; the estimator " +
             "stays on the hinge-ray/anchor pivot fallback instead of using a garbage pivot " +
             "(observed on-device: q≈0.07–0.13 pivots 0.3–0.5 m from the anchor froze " +
             "tracking entirely).")]
    [SerializeField] private float maxTriangulationError = 0.035f;
    [Tooltip("Legacy anchor-divergence diagnostic threshold. It no longer vetoes a vision pivot; " +
             "rendered-arm placement must not control visual measurement validity.")]
    [SerializeField] private float maxPivotAnchorDist = 0.30f;
    [Tooltip("Rays older than this (seconds) are dropped from the triangulation buffer. " +
             "Without an age window, one batch of bad rays keeps the solve above the residual " +
             "gate forever (observed on-device: triPivot stuck WAITING for minutes after a " +
             "focus-loss period injected garbage rays).")]
    [SerializeField] private float rayMaxAgeSec = 45f;

    [Header("Ray Admission Gate")]
    [Tooltip("Legacy anchor-ray distance retained for serialized compatibility and diagnostics. " +
             "Ray admission now uses detector confidence + keypoint collinearity, not avatar placement.")]
    [SerializeField] private float maxRayAnchorDist = 0.20f;
    [Tooltip("Consecutive gate-passing hinge detections required before rays are admitted " +
             "to the triangulator again after a rejection or reset (SAMURAI stable_frames " +
             "warm-up). A single plausible-looking bad frame cannot re-seed the solve.")]
    [Range(1, 10)] [SerializeField] private int rayWarmupStreak = 3;

    // NOTE (2026-07-12): the estimator-level EMA output smoothing was removed.
    // It was the SECOND smoothing stage on the hinge (KalmanPoseFusion's EKF is
    // the first) and code comments documented it adding lag more than rejecting
    // noise. The EKF is now the single filter; visualHingeNoiseStd in
    // KalmanPoseFusion was retuned upward to compensate for the raw measurement.

    [Header("Physical Range Gate")]
    [Tooltip("Minimum physically plausible hinge angle (degrees). Estimates outside this range are rejected.")]
    [SerializeField] private float physicalRangeMinDeg = -75f;
    [Tooltip("Maximum physically plausible hinge angle (degrees). Estimates outside this range are rejected.")]
    [SerializeField] private float physicalRangeMaxDeg = 95f;
    [Tooltip("Direct-model angles up to this far past a limit are clamped to it instead of " +
             "rejected. At a hard stop a correct reading sits on the limit, so half of the noisy " +
             "readings land just past it; rejecting them stalled tracking whenever the arm rested " +
             "at full extension. Must match VisionCalibrationSettings.physicalRangePaddingDeg.")]
    [SerializeField] private float physicalRangeToleranceDeg = 5f;

    // ── Dependencies ────────────────────────────────────────────

    [Header("Dependencies")]
    [SerializeField] private ForearmKeypointDetector detector;
    [SerializeField] private SparsePoseSolver geometrySource;
    [SerializeField] private TelemetrySplatAvatarController telemetryController;

    // ── Debug ───────────────────────────────────────────────────

    [Header("Debug (Read-Only)")]
    [Tooltip("Angle that best explains the TIP pixel alone (model convention) — diagnostic only.")]
    [SerializeField] private float lastAngleTip;
    [Tooltip("Angle that best explains the MID pixel alone (model convention) — diagnostic only.")]
    [SerializeField] private float lastAngleMid;
    [SerializeField] private float lastFusedAngle;
    [SerializeField] private float lastConfidence;
    [Tooltip("Weighted RMS reprojection residual of the accepted solve, in full-frame pixels.")]
    [SerializeField] private float lastReprojRmsPx;
    [SerializeField] private float lastTipReprojPx;
    [SerializeField] private float lastMidReprojPx;
    [SerializeField] private int lastKeypointsUsed;
    [SerializeField] private bool lastSolutionAmbiguous;
    [SerializeField] private PivotSource lastPivotSource;
    [SerializeField] private RejectReason lastRejectReason;
    [SerializeField] private float lastPivotDepthM;
    [SerializeField] private float lastAnchorPivotDivergenceM;
    [SerializeField] private int diagFrame;
    [SerializeField] private Vector3 triangulatedPivot;
    [SerializeField] private bool triangulationReady;
    [SerializeField] private float triangulationQuality;

    // Read-only accessors for the debug overlay (TrackingDebugVisualizer)
    public float LastAngleTip => lastAngleTip;
    public float LastAngleMid => lastAngleMid;
    public float LastFusedAngle => lastFusedAngle;
    public float LastConfidence => lastConfidence;
    public float LastReprojRmsPx => lastReprojRmsPx;
    public float LastTipReprojPx => lastTipReprojPx;
    public float LastMidReprojPx => lastMidReprojPx;
    public int LastKeypointsUsed => lastKeypointsUsed;
    public bool LastSolutionAmbiguous => lastSolutionAmbiguous;
    public PivotSource LastPivotSource => lastPivotSource;
    public RejectReason LastRejectReason => lastRejectReason;
    public float LastPivotDepthM => lastPivotDepthM;
    public float LastAnchorPivotDivergenceM => lastAnchorPivotDivergenceM;
    public bool IsTriangulationReady => triangulationReady;
    public float TriangulationQuality => triangulationQuality;
    public bool LastUsesDirectModelAngle => lastPivotSource == PivotSource.DirectModel;
    public float VisionAngleGain => visionAngleGain;
    public float VisionAngleBias => visionAngleBias;

    /// <summary>Combined detector + estimator trust flags of the last processed frame.</summary>
    public FrameTrust LastFrameTrust { get; private set; }

    // ── Private state ───────────────────────────────────────────

    private Vector3 hingePivotLocal;
    private Vector3 hingeAxisLocal;
    private Vector3 tipLocalPos;
    private Vector3 baseWorldPos;
    private Quaternion baseWorldRot;
    // Set by KalmanPoseFusion: false while the anchor pose is stale/uncalibrated.
    private bool _basePoseTrusted;
    private float _lastUntrustedWarnTime = float.NegativeInfinity;
    private float _lastDirectUnavailableWarnTime = float.NegativeInfinity;
    private const float UntrustedWarnIntervalSec = 5f;

    // ── Clock ───────────────────────────────────────────────────
    //
    // Every time-dependent decision in this component (ray ageing, the recent-pivot
    // window, warn throttles) reads Now, never Time.time directly. On device Now IS
    // Time.time — _clock is null in every build path, so behaviour is unchanged. The
    // offline replay harness substitutes the capture timestamps of the frames it is
    // replaying, which is what makes rayMaxAgeSec and HingeRayMaxAge mean the same
    // thing offline as they do on the headset. Replaying at editor wall-clock instead
    // would silently disable both windows and make the triangulator look healthier
    // offline than it is on device.
    private System.Func<float> _clock;
    private float Now => _clock != null ? _clock() : Time.time;

    /// <summary>
    /// Metric scale for the keypoint geometry. Normally the solver's measured physical
    /// scale; during replay it is the scale the capture session was actually LABELLED
    /// under, which is not the same number — v003 was captured at 0.20 (a 0.27 m
    /// forearm) and the solver has since been given a tape-measured length. Scoring a
    /// replay under today's scale against labels drawn under the old one would measure
    /// the difference between the two, not the pipeline.
    /// </summary>
    private Vector3 EffectiveBaseScale
    {
        get
        {
#if UNITY_EDITOR
            if (_replayBaseScale.HasValue) return _replayBaseScale.Value;
#endif
            return geometrySource != null ? geometrySource.PhysicalKeypointScale : Vector3.one;
        }
    }
#if UNITY_EDITOR
    private Vector3? _replayBaseScale;
#endif

    // Triangulation state (parallel lists; rays are appended chronologically)
    private readonly List<Ray> _hingeRays = new List<Ray>();
    private readonly List<Vector3> _rayCamPositions = new List<Vector3>();
    private readonly List<float> _rayTimes = new List<float>();
    private Vector3 _triangulatedPivotWorld;
    private bool _triangulationReady;

    // Last pivot solved from image evidence. This is deliberately separate from
    // the anchor/render pose and bridges brief hinge-keypoint dropouts.
    private Vector3 _lastVisionPivotWorld;
    private float _lastVisionPivotTime = float.NegativeInfinity;

    // Latest hinge detection ray for the pre-triangulation pivot fallback
    private Ray _lastHingeRay;
    private float _lastHingeRayTime = float.NegativeInfinity;
    private const float HingeRayMaxAge = 2f; // seconds — hinge is static, a recent ray stays valid

    // Ray-admission warm-up streak (SAMURAI stable_frames pattern)
    private int _hingeRayStreak;

    // Last emitted angle, re-sent with conf=0 when a frame yields no estimate
    private float lastEmittedAngle;
    // Same angle in the GEOMETRY convention — the continuity hint the solver uses
    // to break the ellipse's two-way tie. NaN until the first accepted estimate,
    // which the solver reads as "no preference".
    private float lastEmittedAngleGeometry = float.NaN;
    private ForearmDetection _currentDetection;
    private bool _observationEmitted;

    public void SetVisionAngleCalibration(float gain, float bias)
    {
        if (float.IsNaN(gain) || float.IsInfinity(gain) || gain <= 0f
            || float.IsNaN(bias) || float.IsInfinity(bias))
            throw new System.ArgumentOutOfRangeException(nameof(gain), "Vision calibration must be finite with positive gain.");
        visionAngleGain = gain;
        visionAngleBias = bias;
    }

    /// <summary>Installs (or with null clears) the angle-dependent correction curve.</summary>
    public void SetVisionAngleCurve(float[] knotsRaw, float[] corrections)
    {
        if (!VisionAngleCorrection.HasCurve(knotsRaw, corrections))
        {
            _visionCurveKnots = _visionCurveCorrections = null;
            return;
        }
        _visionCurveKnots = (float[])knotsRaw.Clone();
        _visionCurveCorrections = (float[])corrections.Clone();
    }

    public bool HasVisionAngleCurve => _visionCurveKnots != null;

    private float CorrectVisionAngle(float raw) => VisionAngleCorrection.Apply(
        raw, visionAngleGain, visionAngleBias, _visionCurveKnots, _visionCurveCorrections);

    // ── Lifecycle ───────────────────────────────────────────────

    private void Start()
    {
        if (detector == null)
            detector = GetComponent<ForearmKeypointDetector>();
        if (geometrySource == null)
            geometrySource = FindFirstObjectByType<SparsePoseSolver>();
        if (telemetryController == null)
            telemetryController = TelemetrySplatAvatarController.Active;
        if (telemetryController != null)
        {
            physicalRangeMinDeg = telemetryController.minAngleLimit;
            physicalRangeMaxDeg = telemetryController.maxAngleLimit;
        }

        if (detector != null)
            detector.OnForearmDetected += OnForearmDetected;

        LoadGeometry();
    }

    private void LoadGeometry()
    {
        if (geometrySource != null && geometrySource.GetKeypoints() != null)
        {
            var kps = geometrySource.GetKeypoints();
            hingePivotLocal = geometrySource.HingeLocalPivot;
            hingeAxisLocal = geometrySource.HingeLocalAxis;

            Vector3 pivotLocal = Vector3.zero;
            foreach (var kp in kps)
            {
                if (kp.name.Contains("elbow_pivot"))
                    pivotLocal = kp.localPosition;
                if (kp.name.Contains("forearm_tip") || kp.name.Contains("forearm_end"))
                    tipLocalPos = kp.localPosition;
            }

            Debug.Log($"[HingeAngleEstimator] Ready: pivot={pivotLocal}, tip={tipLocalPos}, axis={hingeAxisLocal}");
        }
    }

    // ── Limb retargeting (arm <-> leg) ──────────────────────────

    private bool _onLeg;
    private float _armGain = 1f, _armBias;
    private float[] _armCurveKnots, _armCurveCorr;

    private void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; }
    private void OnDisable() { LimbRigManager.LimbChanged -= OnLimbChanged; }

    /// <summary>Re-copies the active telemetry's min/max limits (changed by the vision sweep calibration).</summary>
    public void SyncPhysicalRange()
    {
        if (telemetryController == null) return;
        physicalRangeMinDeg = telemetryController.minAngleLimit;
        physicalRangeMaxDeg = telemetryController.maxAngleLimit;
    }

    private void OnLimbChanged(Limb limb)
    {
        var rig = LimbRigManager.ActiveRigOrNull;
        if (rig == null) return;
        bool toLeg = limb == Limb.Leg;
        if (toLeg == _onLeg) return;

        if (geometrySource == null) geometrySource = FindFirstObjectByType<SparsePoseSolver>();
        if (geometrySource != null) geometrySource.RetargetTo(rig);
        telemetryController = rig.telemetry != null ? rig.telemetry : TelemetrySplatAvatarController.Active;
        if (telemetryController != null)
        {
            // Model-space physical range of the new limb (gates, search sweep, clamps).
            physicalRangeMinDeg = telemetryController.minAngleLimit;
            physicalRangeMaxDeg = telemetryController.maxAngleLimit;
        }
        LoadGeometry();
        ResetTriangulator();
        lastEmittedAngleGeometry = float.NaN;
        _observationEmitted = false;

        // The Calibrate Vision fit belongs to one limb's model: park the arm's, start the leg uncorrected.
        if (toLeg)
        {
            _armGain = visionAngleGain; _armBias = visionAngleBias;
            _armCurveKnots = _visionCurveKnots; _armCurveCorr = _visionCurveCorrections;
            visionAngleGain = 1f; visionAngleBias = 0f;
            _visionCurveKnots = _visionCurveCorrections = null;
        }
        else
        {
            visionAngleGain = _armGain; visionAngleBias = _armBias;
            _visionCurveKnots = _armCurveKnots; _visionCurveCorrections = _armCurveCorr;
        }
        _onLeg = toLeg;
        Debug.Log($"[HingeAngleEstimator] Limb -> {limb}: range=[{physicalRangeMinDeg:F1},{physicalRangeMaxDeg:F1}], " +
                  $"visionCal gain={visionAngleGain:F3} bias={visionAngleBias:F2} curve={HasVisionAngleCurve}.");
    }

    private void OnDestroy()
    {
        if (detector != null)
            detector.OnForearmDetected -= OnForearmDetected;
    }

    /// <summary>
    /// Set the trusted physical pose of the geometry/keypoint base frame.
    /// Called by KalmanPoseFusion each frame.
    /// </summary>
    /// <param name="worldPos">World position of the PHYSICAL geometry base —
    /// the frame in which the configured 3D keypoints are expressed. It must
    /// include the RobotBase→geometry hierarchy transform but not avatar display
    /// calibration offsets.</param>
    /// <param name="worldRot">World rotation of that physical geometry frame.</param>
    /// <param name="poseTrusted">False when the caller is coasting on a stale or
    /// never-calibrated anchor pose. All of this estimator's geometry is
    /// referenced to the base pose, so an untrusted pose makes every angle
    /// meaningless — the estimator reports no-confidence rather than guessing.</param>
    public void SetBasePose(Vector3 worldPos, Quaternion worldRot, bool poseTrusted = true)
    {
        baseWorldPos = worldPos;
        baseWorldRot = worldRot;
        _basePoseTrusted = poseTrusted;
    }

#if UNITY_EDITOR
    // ══════════════════════════════════════════════════════════════
    // ── Offline replay seam (Editor only) ─────────────────────
    //
    // Compiled out of every player build, so nothing here can affect the device.
    // It exists because the geometry path — base pose, pivot triangulation, the
    // reprojection solve — has never been measured against real captured frames:
    // the estimator only runs when a headset is producing camera frames, and by
    // then every input is confounded with every other. GeometryReplaySelfTest
    // drives THIS component (not a re-implementation of it) over the recorded
    // frames of datasets/real/v003.
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Configure the estimator for offline replay: the geometry that Start() would
    /// normally read off a SparsePoseSolver in the scene, plus the clock and the
    /// physical range gate.
    ///
    /// The range matters more than it looks. The serialized defaults are
    /// [-75°, +95°] and are overwritten at runtime from the telemetry controller's
    /// limits; a replay with no controller in the scene would keep the defaults and
    /// silently reject every angle below -75°, which is a third of v003's range.
    /// </summary>
    /// <param name="clock">Replay clock, in the same units as detection capture
    /// timestamps. Pass null to fall back to Time.time.</param>
    public void ConfigureForReplay(
        Vector3 pivotLocal, Vector3 axisLocal, Vector3 tipLocal, Vector3 baseScale,
        SparsePoseSolver geometry, TelemetrySplatAvatarController telemetry,
        float rangeMinDeg, float rangeMaxDeg,
        System.Func<float> clock)
    {
        _replayBaseScale = baseScale;
        hingePivotLocal = pivotLocal;
        hingeAxisLocal = axisLocal;
        tipLocalPos = tipLocal;
        geometrySource = geometry;
        telemetryController = telemetry;
        physicalRangeMinDeg = Mathf.Min(rangeMinDeg, rangeMaxDeg);
        physicalRangeMaxDeg = Mathf.Max(rangeMinDeg, rangeMaxDeg);
        _clock = clock;
        detector = null;   // no live detector to unsubscribe from in OnDestroy
    }

    /// <summary>Which angle path the replay should exercise: the shipped direct-model
    /// path, or the legacy reprojection geometry (which is the only path that runs the
    /// pivot triangulator at all).</summary>
    public void SetReplayAnglePath(bool preferDirect, bool allowLegacyFallback)
    {
        preferDirectModelAngle = preferDirect;
        allowLegacyGeometryFallback = allowLegacyFallback;
    }

    /// <summary>Toggle the angle/keypoint consistency gate for A/B replay.</summary>
    public void SetReplayAngleKeypointGate(bool enabled)
    {
        rejectInconsistentModelAngle = enabled;
    }

    public void SetReplayVisionCalibration(float gain, float bias)
    {
        SetVisionAngleCalibration(gain, bias);
        SetVisionAngleCurve(null, null);
    }

    public void SetReplayVisionCalibration(VisionCalibrationProfile profile)
    {
        SetVisionAngleCalibration(profile.gain, profile.bias);
        SetVisionAngleCurve(profile.curve_applied ? profile.curve_knots_raw_deg : null,
            profile.curve_correction_deg);
    }

    /// <summary>Feed one detection through the real estimation path, exactly as the
    /// detector's OnForearmDetected event would on device.</summary>
    public void SubmitDetection(ForearmDetection det) => OnForearmDetected(det);

    /// <summary>Replay-only: the FK the fused solve projects through for the next frame
    /// (the label's own geometry), standing in for the live detector's.</summary>
    public void SetReplayForwardKinematics(KeypointForwardKinematics fk) => _replayFk = fk;

    /// <summary>Replay-only: switch the fused path on or off.</summary>
    public void SetReplayFusedAngle(bool enabled) => useFusedAngle = enabled;

    /// <summary>Base-scale actually in use, so a replay report can state the metric
    /// geometry its numbers were produced under.</summary>
    public Vector3 ReplayBaseScale => EffectiveBaseScale;

    /// <summary>Rays currently held by the triangulator — the quantity that decides
    /// whether triPivot ever leaves WAITING.</summary>
    public int ReplayRayCount => _hingeRays.Count;

    /// <summary>Camera-position spread across the buffered rays, in metres. Below
    /// minBaseline the triangulation is refused however many rays there are.</summary>
    public float ReplayRayBaseline
    {
        get
        {
            float maxDist = 0f;
            for (int i = 0; i < _rayCamPositions.Count; i++)
                for (int j = i + 1; j < _rayCamPositions.Count; j++)
                    maxDist = Mathf.Max(maxDist,
                        Vector3.Distance(_rayCamPositions[i], _rayCamPositions[j]));
            return maxDist;
        }
    }

    /// <summary>Consecutive gate-passing hinge detections, for diagnosing a
    /// triangulator that never reaches its warm-up streak.</summary>
    public int ReplayHingeRayStreak => _hingeRayStreak;

    public Vector3 ReplayTriangulatedPivot => _triangulatedPivotWorld;
#endif

    // ── Forward kinematics for the fused path (device + replay) ──

    /// <summary>World tip / mid / elbow-keypoint positions at a model-space hinge angle.</summary>
    public delegate void KeypointForwardKinematics(float hingeAngleDeg,
        out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld);

    private KeypointForwardKinematics _replayFk;
    private KeypointForwardKinematics _detectorFk;

    private bool TryGetForwardKinematics(out KeypointForwardKinematics fk)
    {
        if (_replayFk != null) { fk = _replayFk; return true; }
        if (detector != null && detector.GeometryReady && detector.TryGetPriorPose(out _, out _, out _))
        {
            fk = _detectorFk ??= detector.GetKeypointsWorld;
            return true;
        }
        fk = null;
        return false;
    }

    // ── Estimation ──────────────────────────────────────────────

    private void OnForearmDetected(ForearmDetection det)
    {
        diagFrame++;
        _currentDetection = det;
        _observationEmitted = false;
        RefreshPhysicalRangeFromController();
        FrameTrust trust = det.Trust;
        _captureTimestamp = det.CaptureTimestamp;

        // The base-pose gate comes FIRST, ahead of the direct-model branch.
        //
        // It used to sit below, which made it unreachable on the path that actually
        // runs: preferDirectModelAngle returned before the only safety gate in this
        // method, so an untrusted base pose (stale/uncalibrated anchors) still
        // produced confident angles. The direct head does not read the base pose,
        // but everything downstream of this estimator does — the crop prior that
        // frames the model input is projected from it, so an untrusted base pose
        // means the model was almost certainly fed an out-of-distribution crop.
        if (!_basePoseTrusted)
        {
            EmitNoEstimate(trust, RejectReason.BasePoseUntrusted);

            if (Now - _lastUntrustedWarnTime > UntrustedWarnIntervalSec)
            {
                _lastUntrustedWarnTime = Now;
                Debug.LogWarning("[HingeAngleEstimator] Physical geometry-base pose not trusted " +
                    "(spatial anchors stale/uncalibrated or geometry hierarchy unresolved) — " +
                    "suppressing vision hinge estimates.");
            }
            return;
        }

        // Fused path: keypoints through the labeler's own FK, network angle as a prior.
        // Falls through to the paths below only when FK is unavailable (no geometry yet).
        if (useFusedAngle && TryEmitFusedAngle(det, trust))
            return;

        // The learned head is already in the training-label/model convention and
        // is intentionally independent of the rendered arm, anchor pose, pivot,
        // reprojection residual, and legacy J/Q diagnostics.
        if (preferDirectModelAngle)
        {
            if (det.ModelAngleValid)
            {
                EmitDirectModelAngle(det, trust);
                return;
            }

            if (!allowLegacyGeometryFallback)
            {
                EmitNoEstimate(trust, RejectReason.DirectModelUnavailable);
                return;
            }

            // The fallthrough to the legacy solver used to be completely silent: with
            // preferDirectModelAngle on, no angle head in the ONNX, and the legacy
            // fallback allowed, nothing at all was logged. The 2026-08-29 session
            // therefore contained zero evidence that the deployed model had no
            // angle_degrees output — it had to be found by grepping the .onnx.
            if (Now - _lastDirectUnavailableWarnTime > UntrustedWarnIntervalSec)
            {
                _lastDirectUnavailableWarnTime = Now;
                Debug.LogWarning("[HingeAngleEstimator] preferDirectModelAngle is on but the " +
                    "detection carries no valid model angle — falling back to the legacy " +
                    "keypoint-reprojection solver. Check that the deployed ONNX exports an " +
                    "'angle_degrees' output.");
            }
        }

        // Every angle below is measured relative to the base pose (gated above): the
        // pivot, the axis and the zero-angle reference derive from its ROTATION.
        // Translation is replaced by image evidence whenever the hinge keypoint is
        // visible.
        //
        // Anchor-derived circle center (see pivot-resolution comment below) —
        // needed both as the triangulation sanity reference and as the fallback pivot.
        Vector3 baseScale = EffectiveBaseScale;
        Vector3 axisHat = hingeAxisLocal.normalized;
        Vector3 centerLocal = hingePivotLocal + Vector3.Dot(tipLocalPos - hingePivotLocal, axisHat) * axisHat;
        Vector3 anchorCenter = baseWorldPos + baseWorldRot * Vector3.Scale(centerLocal, baseScale);

        // ── Vision-owned hinge ray ──────────────────────────────
        // The current hinge ray is immediately useful to the joint angle/depth
        // solve. Admission to the persistent triangulator is stricter: a confident
        // hinge must also belong to a complete, collinear keypoint set. Neither path
        // is gated against the rendered/anchor position.
        Ray currentHingeRay = default;
        bool hasCurrentHingeRay = det.HingeValid
            && det.HingeConfidence >= minKeypointConf
            && TryPixelToWorldRay(det.HingePixel, det.Intrinsics, det.CameraToWorld,
                out currentHingeRay);

        if (hasCurrentHingeRay)
        {
            _lastHingeRay = currentHingeRay;
            _lastHingeRayTime = Now;

            bool raySupported = det.HingeConfidence >= minHingeConfForRay
                && (trust & FrameTrust.Collinear) != 0;
            if (raySupported)
            {
                _hingeRayStreak++;
                if (_hingeRayStreak >= rayWarmupStreak)
                {
                    trust |= FrameTrust.PivotRayAdmitted;
                    AddHingeRay(currentHingeRay);

                    bool solved = TrySolveTriangulation(out _triangulatedPivotWorld, out float quality);
                    _triangulationReady = solved && quality <= maxTriangulationError;
                    triangulationQuality = quality;
                    triangulatedPivot = _triangulatedPivotWorld;
                    triangulationReady = _triangulationReady;
                }
            }
            else
            {
                _hingeRayStreak = 0;
            }
        }
        else
        {
            _hingeRayStreak = 0;
        }

        if (!det.TipValid && !det.MidValid)
        {
            EmitNoEstimate(trust, RejectReason.NoAngleKeypoint);
            return;
        }

        var geom = BuildRigGeometry(anchorCenter);
        GetSearchRangeGeometryDeg(out float searchLo, out float searchHi);

        float wTip = (det.TipValid && det.TipConfidence >= minKeypointConf) ? det.TipConfidence : 0f;
        float wMid = (det.MidValid && det.MidConfidence >= minKeypointConf) ? det.MidConfidence : 0f;

        if (wTip <= 0f && wMid <= 0f)
        {
            EmitNoEstimate(trust, RejectReason.NoAngleKeypoint);
            return;
        }

        PivotSource pivotSource;
        Vector3 fallbackPivot;
        if (_triangulationReady)
        {
            fallbackPivot = _triangulatedPivotWorld;
            pivotSource = PivotSource.Triangulated;
        }
        else if (Now - _lastVisionPivotTime <= HingeRayMaxAge)
        {
            fallbackPivot = _lastVisionPivotWorld;
            pivotSource = PivotSource.RecentVision;
        }
        else
        {
            fallbackPivot = anchorCenter;
            pivotSource = PivotSource.AnchorFallback;
        }

        ReprojectionSolution SolveFrame(float tipWeight, float midWeight)
        {
            if (hasCurrentHingeRay)
            {
                return SolveByHingeRayReprojection(
                    geom, det.Intrinsics, det.CameraToWorld, det.HingePixel,
                    det.TipPixel, tipWeight, det.MidPixel, midWeight,
                    searchLo, searchHi, coarseStepDeg,
                    minPivotDepthM, maxPivotDepthM, pivotDepthStepM,
                    ambiguitySeparationDeg, ambiguityMarginPx,
                    lastEmittedAngleGeometry);
            }

            RigGeometry fixedGeom = geom;
            fixedGeom.CircleCenterWorld = fallbackPivot;
            ReprojectionSolution fixedSolve = SolveByReprojection(
                fixedGeom, det.Intrinsics, det.CameraToWorld,
                det.TipPixel, tipWeight, det.MidPixel, midWeight,
                searchLo, searchHi, coarseStepDeg,
                ambiguitySeparationDeg, ambiguityMarginPx,
                lastEmittedAngleGeometry);
            fixedSolve.PivotWorld = fallbackPivot;
            fixedSolve.PivotDepthM = Vector3.Distance(
                det.CameraToWorld.GetPosition(), fallbackPivot);
            return fixedSolve;
        }

        if (hasCurrentHingeRay)
            pivotSource = PivotSource.CurrentHingeRay;

        var solve = SolveFrame(wTip, wMid);

        if (!solve.Solved)
        {
            EmitNoEstimate(trust, RejectReason.NoProjectionSolution);
            return;
        }

        // ── Per-keypoint outlier rejection ──────────────────────
        // A keypoint the joint solution cannot explain is a mis-detection, not a
        // reason to distrust the frame. Drop it and re-solve from the survivor.
        // This subsumes the old tip/mid ratio and disagreement gates: one angle
        // explaining both pixels is a strictly stronger consistency check.
        bool tipUsed = wTip > 0f, midUsed = wMid > 0f;
        if (tipUsed && midUsed)
        {
            bool tipBad = solve.TipErrPx > maxKeypointReprojErrPx;
            bool midBad = solve.MidErrPx > maxKeypointReprojErrPx;
            if (tipBad ^ midBad)
            {
                if (tipBad) { wTip = 0f; tipUsed = false; }
                else        { wMid = 0f; midUsed = false; }

                solve = SolveFrame(wTip, wMid);

                if (!solve.Solved)
                {
                    EmitNoEstimate(trust, RejectReason.OutlierResolveFailed);
                    return;
                }
            }
            else if (!tipBad && !midBad)
            {
                // One angle explains both keypoints at the rig's tip/mid spacing.
                trust |= FrameTrust.TipMidRatio;
            }
        }

        int usedCount = (tipUsed ? 1 : 0) + (midUsed ? 1 : 0);
        float angleModel = GeometryToModelAngle(solve.AngleGeometryDeg);
        bool inRange = IsAngleInPhysicalRange(angleModel, 0.05f);
        if (inRange)
        {
            angleModel = Mathf.Clamp(angleModel, physicalRangeMinDeg, physicalRangeMaxDeg);
            trust |= FrameTrust.PhysicalRange;
        }
        if (!solve.Ambiguous && solve.RmsPx <= reprojConfZeroPx)
            trust |= FrameTrust.AngleAgreement;

        // ── Confidence from continuous evidence ─────────────────
        // A Cauchy-like residual curve degrades smoothly instead of turning R/A/P
        // into hidden binary vetoes. The fusion threshold and EKF NIS gate decide
        // whether the measurement is useful.
        float residualScale = Mathf.Max(reprojConfZeroPx, 1e-3f);
        float residualRatio = solve.RmsPx / residualScale;
        float geomQuality = 1f / (1f + residualRatio * residualRatio);
        float wSum = wTip + wMid;
        float keypointQuality = wSum > 0f ? (wTip * wTip + wMid * wMid) / wSum : 0f;
        float pivotQuality = 1f;
        if (pivotSource == PivotSource.CurrentHingeRay)
            pivotQuality = Mathf.Sqrt(Mathf.Clamp01(det.HingeConfidence));
        else if (pivotSource == PivotSource.RecentVision)
            pivotQuality = recentVisionPivotConfScale;
        else if (pivotSource == PivotSource.AnchorFallback)
            pivotQuality = fallbackPivotConfScale;

        float conf = geomQuality * keypointQuality * pivotQuality;
        if (usedCount < 2) conf *= singleKeypointConfScale;
        if (solve.Ambiguous) conf *= ambiguousConfScale;
        if (!inRange) conf = 0f;

        // Single-keypoint diagnostics for the overlay: the angle each pixel would
        // imply on its own. Not used by the estimate — a large tip/mid divergence
        // here now means "one of the detections is wrong", not "the geometry is
        // degenerate", because reprojection removes the amplification that used to
        // manufacture such splits out of a 2 cm pivot error.
        lastAngleTip = solve.TipOnlySolved ? GeometryToModelAngle(solve.TipOnlyAngleDeg) : 0f;
        lastAngleMid = solve.MidOnlySolved ? GeometryToModelAngle(solve.MidOnlyAngleDeg) : 0f;
        lastReprojRmsPx = solve.RmsPx;
        lastTipReprojPx = tipUsed ? solve.TipErrPx : 0f;
        lastMidReprojPx = midUsed ? solve.MidErrPx : 0f;
        lastKeypointsUsed = usedCount;
        lastSolutionAmbiguous = solve.Ambiguous;
        lastPivotSource = pivotSource;
        lastPivotDepthM = solve.PivotDepthM;
        lastAnchorPivotDivergenceM = Vector3.Distance(solve.PivotWorld, anchorCenter);
        bool severeResidual = solve.RmsPx > maxReprojErrPx;
        bool anchorDiverged = lastAnchorPivotDivergenceM > maxPivotAnchorDist;
        float currentRayAnchorDistance = hasCurrentHingeRay
            ? DistancePointToRay(anchorCenter, currentHingeRay)
            : 0f;
        bool rayAnchorDiverged = hasCurrentHingeRay
            && currentRayAnchorDistance > maxRayAnchorDist;
        lastConfidence = conf;
        lastRejectReason = conf > 0f ? RejectReason.None : RejectReason.OutsidePhysicalRange;
        LastFrameTrust = trust;

        if (pivotSource == PivotSource.CurrentHingeRay && conf > 0f)
        {
            _lastVisionPivotWorld = solve.PivotWorld;
            _lastVisionPivotTime = Now;
        }

        // Emit the RAW estimate — the EKF (with its NIS gate) is the single
        // smoothing/filtering stage. The removed EMA here was a second filter
        // that mostly added lag (see header note).
        if (conf > 0f)
        {
            lastEmittedAngle = angleModel;
            lastEmittedAngleGeometry = solve.AngleGeometryDeg;
            lastFusedAngle = angleModel;
            OnHingeAngleEstimated?.Invoke(angleModel, conf, _captureTimestamp);
        }
        else
        {
            OnHingeAngleEstimated?.Invoke(lastEmittedAngle, 0f, _captureTimestamp);
        }

        EmitObservation(float.NaN, angleModel,
            conf > 0f ? angleModel : lastEmittedAngle,
            HingeObservationSource.LegacyGeometry, conf, conf,
            trust, conf > 0f ? RejectReason.None : lastRejectReason,
            conf > 0f, false);

        if (diagFrame <= 3 || diagFrame % 30 == 0)
        {
            string triStatus = _triangulationReady
                ? $"triPivot=({_triangulatedPivotWorld.x:F2},{_triangulatedPivotWorld.y:F2},{_triangulatedPivotWorld.z:F2}) q={triangulationQuality:F3}"
                : "triPivot=WAITING";
            Debug.Log($"[HingeAngleEstimator] #{diagFrame} " +
                $"angle={angleModel:F1}° conf={conf:F2} rms={solve.RmsPx:F1}px " +
                $"(tip={solve.TipErrPx:F1}px mid={solve.MidErrPx:F1}px) kps={usedCount} " +
                $"tipOnly={lastAngleTip:F1}° midOnly={lastAngleMid:F1}° " +
                $"ambiguous={solve.Ambiguous} inRange={inRange} " +
                $"pivot={pivotSource} depth={solve.PivotDepthM:F2}m " +
                $"anchorDelta={lastAnchorPivotDivergenceM:F2}m trust={trust} " +
                $"warn[residual={severeResidual},anchor={anchorDiverged},ray={rayAnchorDiverged}] " +
                $"rayStreak={_hingeRayStreak} {triStatus}");

            // ── Geometry residual, as signed 2-D pixel deltas ────────
            // Scalar rms cannot separate a translation error from a scale error from a
            // rotation error: all three grow with distance from the pivot, which is why
            //   dTip ≈ dMid as VECTORS ................ translation error
            //   |dTip| ≈ 2|dMid|, dTipAngleVsArm ≈ 90° .... rotation error (arc plane tilt)
            //
            // scaleRatio is only meaningful on the FIXED-pivot branch. When the pivot came
            // from the hinge ray it lies on a ray through the camera centre, so projPivot is
            // identically det.HingePixel and a uniform arm-scale error is EXACTLY absorbed by
            // pivot depth — projection, residual and recovered angle are all unchanged. On
            // that branch scaleRatio measures only the tip residual along the arm and is
            // structurally ~1. Metric arm length is unobservable here by construction; it
            // matters upstream, in ComputeArcCrop, which projects at metric scale from a
            // fixed prior pose with no free depth.
            var projGeom = geom;
            projGeom.CircleCenterWorld = solve.PivotWorld;
            Matrix4x4 worldToCam = det.CameraToWorld.inverse;
            Vector3 tipW = ForearmPointWorld(projGeom, solve.AngleGeometryDeg, 1f);
            Vector3 midW = ForearmPointWorld(projGeom, solve.AngleGeometryDeg, projGeom.MidFraction);
            bool tipProj = ProjectToPixel(tipW, worldToCam, det.Intrinsics, out Vector2 projTip);
            bool midProj = ProjectToPixel(midW, worldToCam, det.Intrinsics, out Vector2 projMid);
            bool pivProj = ProjectToPixel(solve.PivotWorld, worldToCam, det.Intrinsics,
                out Vector2 projPivot);

            Vector2 dTip = tipProj && det.TipValid ? projTip - det.TipPixel : Vector2.zero;
            Vector2 dMid = midProj && det.MidValid ? projMid - det.MidPixel : Vector2.zero;
            float projArmPx = tipProj && pivProj ? Vector2.Distance(projTip, projPivot) : 0f;
            float detArmPx = det.TipValid && det.HingeValid
                ? Vector2.Distance(det.TipPixel, det.HingePixel) : 0f;
            float scaleRatio = detArmPx > 1f ? projArmPx / detArmPx : 0f;
            // Angle between the tip residual and the arm's own image direction.
            float dTipAngleVsArm = 0f;
            if (dTip.sqrMagnitude > 1e-4f && det.TipValid && det.HingeValid)
            {
                Vector2 armDir = det.TipPixel - det.HingePixel;
                if (armDir.sqrMagnitude > 1e-4f)
                    dTipAngleVsArm = Vector2.Angle(dTip, armDir);
            }
            Vector3 axisWorld = baseWorldRot * hingeAxisLocal.normalized;
            Vector3 baseScaleNow = geometrySource != null
                ? geometrySource.PhysicalKeypointScale : Vector3.one;

            Debug.Log($"[HingeAngleEstimator] #{diagFrame} geom " +
                $"projTip=({projTip.x:F0},{projTip.y:F0}) detTip=({det.TipPixel.x:F0},{det.TipPixel.y:F0}) " +
                $"dTip=({dTip.x:F0},{dTip.y:F0})|{dTip.magnitude:F0} " +
                $"projMid=({projMid.x:F0},{projMid.y:F0}) detMid=({det.MidPixel.x:F0},{det.MidPixel.y:F0}) " +
                $"dMid=({dMid.x:F0},{dMid.y:F0})|{dMid.magnitude:F0} " +
                $"projArmPx={projArmPx:F0} detArmPx={detArmPx:F0} " +
                $"scaleRatio={(pivotSource == PivotSource.CurrentHingeRay ? "NA(pivot-on-ray)" : scaleRatio.ToString("F2"))} " +
                $"dTipAngleVsArm={dTipAngleVsArm:F0}° | " +
                $"baseP=({baseWorldPos.x:F2},{baseWorldPos.y:F2},{baseWorldPos.z:F2}) " +
                $"baseR={baseWorldRot.eulerAngles} baseScale={baseScaleNow.ToString("F3")} " +
                $"axisWorld=({axisWorld.x:F2},{axisWorld.y:F2},{axisWorld.z:F2}) " +
                $"pivotW=({solve.PivotWorld.x:F2},{solve.PivotWorld.y:F2},{solve.PivotWorld.z:F2})");
        }
    }

    private void EmitDirectModelAngle(ForearmDetection det, FrameTrust trust)
    {
        trust |= FrameTrust.DirectModelAngle;
        lastAngleTip = 0f;
        lastAngleMid = 0f;
        lastReprojRmsPx = 0f;
        lastTipReprojPx = 0f;
        lastMidReprojPx = 0f;
        lastKeypointsUsed = 0;
        lastSolutionAmbiguous = false;
        lastPivotSource = PivotSource.DirectModel;
        lastPivotDepthM = 0f;
        lastAnchorPivotDivergenceM = 0f;

        // Which crop the angle head can be trusted on.
        //
        // This gate used to require ArcCropValid outright, on the reasoning that any
        // other crop puts the arm at "an apparent scale and offset the training set
        // never contained". That reasoning was never checked against the training set,
        // and it is wrong: in datasets/real/v003 (the fine-tune's real half) 2790 of
        // 3230 crops are exactly 960x960, and 1189 of those are literally
        // (0,0,960,960) — the tile ComputeFullViewScanCrop emits. Full-view and
        // recovery crops are the model's most common input, not its rarest.
        //
        // The cost of getting this wrong was a hard deadlock: an arc crop needs a good
        // prior, the prior only improves from an EKF update, an update needs a
        // measurement, and both measurement paths were shut — geometry on reprojection
        // residual, direct angle on this gate. The 2026-08-29 19:35 session rejected
        // 19 of 19 estimates as CropOutOfDistribution over 112 s with the angle head
        // live and reporting -35 deg to -132 deg at angleC up to 0.76.
        //
        // What genuinely IS out of distribution is the fallback crop — a stale
        // rectangle or a blind centre square, which is what the original comment
        // describes and which CropInDistribution excludes. Beyond that, require the
        // heatmap head to corroborate on the SAME crop: if the framing were really
        // unrecognisable the peaks would collapse too, so two of three peaks is
        // independent evidence that the crop contains a legible arm. That check is the
        // answer to "its confidence output does not know that" — ModelAngleConfidence
        // alone is not load-bearing here.
        bool arcFramed = (trust & FrameTrust.ArcCropValid) != 0;
        if (!arcFramed)
        {
            if ((trust & FrameTrust.CropInDistribution) == 0)
            {
                EmitNoEstimate(trust, RejectReason.CropOutOfDistribution);
                return;
            }

            int peaks = ((trust & FrameTrust.PeakTip) != 0 ? 1 : 0)
                      + ((trust & FrameTrust.PeakMid) != 0 ? 1 : 0)
                      + ((trust & FrameTrust.PeakHinge) != 0 ? 1 : 0);
            if (peaks < 2)
            {
                EmitNoEstimate(trust, RejectReason.CropOutOfDistribution);
                return;
            }

            if (rejectNonArcCropAngles)
            {
                EmitNoEstimate(trust, RejectReason.NonArcCrop);
                return;
            }
        }

        // ── Angle/keypoint consistency ─────────────────────────
        // angle_degrees comes from the coordinate head; the peaks come from the heatmap
        // head. When they disagree the angle is untrustworthy — and ModelAngleConfidence
        // cannot detect this, because it is itself derived from heatmap peak response and
        // so stays HIGH on exactly these frames.
        //
        // Measured over all 3230 frames of datasets/real/v003 against BLE ground truth:
        // frames whose angle is within 15 deg sit at a mean 2.84 px disagreement, and only
        // 0.3% of them exceed 6 px. Of the 14 frames with >45 deg angle error, 64% exceed
        // 6 px. The threshold fires on 34 frames in 3230 and 9 of those are real blowups.
        //
        // The hinge case is separate. With the hinge peak missing the check averages over
        // two keypoints instead of three and is correspondingly weaker, so those frames get
        // a tighter budget rather than a free pass — 4 of the 14 blowups are hinge-missing
        // frames that pass comfortably at 6 px. Combined, the rule catches 13 of 14 blowups
        // (>45 deg: 0.43% -> 0.04%; >30 deg: 1.27% -> 0.11%) for 8% of good frames.
        if (rejectInconsistentModelAngle && !float.IsNaN(det.AngleKeypointDisagreementPx))
        {
            bool hingeSeen = (trust & FrameTrust.PeakHinge) != 0;
            float budget = hingeSeen
                ? angleKeypointAgreementPx
                : angleKeypointAgreementPxNoHinge;
            if (det.AngleKeypointDisagreementPx > budget)
            {
                EmitNoEstimate(trust, RejectReason.AngleKeypointMismatch);
                return;
            }
        }

        // ── Learned uncertainty ─────────────────────────────────
        // angle_sigma_degrees ranks the real angle error better than ModelAngleConfidence
        // (Spearman 0.27 vs 0.13 on held-out v004), and catches confidently-wrong frames
        // the kp/peak check passes. Its absolute scale runs ~1.8x small, so the threshold
        // is set on replayed frames rather than read as a literal 1-sigma.
        bool sigmaValid = det.ModelAngleSigmaDeg > 0f && !float.IsInfinity(det.ModelAngleSigmaDeg);
        if (rejectHighModelAngleSigma && sigmaValid && det.ModelAngleSigmaDeg > maxModelAngleSigmaDeg)
        {
            EmitNoEstimate(trust, RejectReason.HighModelAngleSigma);
            return;
        }

        float rawAngle = det.ModelAngleDeg;
        float angle = CorrectVisionAngle(rawAngle);
        if (!IsAngleInPhysicalRange(angle, physicalRangeToleranceDeg))
        {
            EmitNoEstimate(trust, RejectReason.OutsidePhysicalRange);
            return;
        }
        angle = Mathf.Clamp(angle, physicalRangeMinDeg, physicalRangeMaxDeg);

        float confidence = Mathf.Clamp01(det.ModelAngleConfidence);
        if (!arcFramed) confidence *= nonArcCropConfidenceScale;
        if (confidence <= 0f)
        {
            EmitNoEstimate(trust, RejectReason.DirectModelLowConfidence);
            return;
        }

        float unclampedAngle = angle;
        angle = Mathf.Clamp(unclampedAngle, physicalRangeMinDeg, physicalRangeMaxDeg);
        bool wasClamped = !Mathf.Approximately(angle, unclampedAngle);
        trust |= FrameTrust.PhysicalRange;
        lastFusedAngle = angle;
        lastConfidence = confidence;
        lastRejectReason = RejectReason.None;
        LastFrameTrust = trust;
        lastEmittedAngle = angle;
        OnHingeAngleEstimated?.Invoke(angle, confidence, _captureTimestamp);
        EmitObservation(rawAngle, unclampedAngle, angle,
            HingeObservationSource.DirectModel, det.ModelAngleConfidence, confidence,
            trust, RejectReason.None, true, wasClamped);

        if (diagFrame <= 3 || diagFrame % 30 == 0)
        {
            Debug.Log($"[HingeAngleEstimator] #{diagFrame} angle={angle:F1}° " +
                $"conf={confidence:F2} (rawAngleC={det.ModelAngleConfidence:F2} " +
                $"arcFramed={arcFramed} kpDis={det.AngleKeypointDisagreementPx:F1}px " +
                $"sigma={det.ModelAngleSigmaDeg:F1}°) source=ONNX_DIRECT trust={trust} " +
                $"cond={TrackingSessionConditions.ActiveLabel}");
        }
    }

    // ── Fused angle ─────────────────────────────────────────────

    /// <summary>
    /// MAP hinge angle from the tip/mid peaks projected through the labeler's FK, with the
    /// (calibration-corrected) network angle as a Gaussian prior. Returns false only when
    /// no FK is available, so the caller can fall back to the older paths.
    /// </summary>
    private bool TryEmitFusedAngle(ForearmDetection det, FrameTrust trust)
    {
        if (!TryGetForwardKinematics(out KeypointForwardKinematics fk))
            return false;

        // A fallback crop (stale rect / blind centre square) is out of distribution for
        // both heads; same rule as the direct path.
        if ((trust & FrameTrust.CropInDistribution) == 0)
        {
            EmitNoEstimate(trust, RejectReason.CropOutOfDistribution);
            return true;
        }
        if (rejectNonArcCropAngles && (trust & FrameTrust.ArcCropValid) == 0)
        {
            EmitNoEstimate(trust, RejectReason.NonArcCrop);
            return true;
        }
        if (fusedRejectUnreliable && det.ModelAngleValid)
        {
            if (!float.IsNaN(det.AngleKeypointDisagreementPx)
                && det.AngleKeypointDisagreementPx > fusedMaxKeypointDisagreementPx)
            {
                EmitNoEstimate(trust, RejectReason.AngleKeypointMismatch);
                return true;
            }
            if (det.ModelAngleSigmaDeg > 0f && !float.IsInfinity(det.ModelAngleSigmaDeg)
                && det.ModelAngleSigmaDeg > fusedMaxModelAngleSigmaDeg)
            {
                EmitNoEstimate(trust, RejectReason.HighModelAngleSigma);
                return true;
            }
        }

        Matrix4x4 w2c = det.CameraToWorld.inverse;
        CameraIntrinsics intr = det.Intrinsics;
        int inputSize = detector != null ? detector.DetectionSettings.ModelInputSize : 192;
        float toFull = det.CropRect.width > 0 ? det.CropRect.width / (float)Mathf.Max(inputSize, 1) : 5f;

        float tipSigma = det.TipValid && det.TipConfidence > 0f
            ? fusedKeypointSigmaInputPx * toFull / Mathf.Max(det.TipConfidence, 0.2f) : 0f;
        float midSigma = det.MidValid && det.MidConfidence > 0f
            ? fusedKeypointSigmaInputPx * toFull / Mathf.Max(det.MidConfidence, 0.2f) : 0f;

        // The elbow keypoint does not move with the hinge, so its detected-vs-projected
        // offset is the anchor's translation error in this view.
        Vector2 shift = Vector2.zero;
        if (fusedHingeShift && det.HingeValid && det.HingeConfidence > 0f)
        {
            fk(0.5f * (physicalRangeMinDeg + physicalRangeMaxDeg), out _, out _, out Vector3 hw);
            if (ArcCropSolver.TryProject(hw, w2c, intr, out Vector2 ph))
                shift = det.HingePixel - ph;
        }

        float raw = det.ModelAngleValid ? det.ModelAngleDeg : float.NaN;
        float prior = float.NaN, priorSigma = 0f;
        if (det.ModelAngleValid)
        {
            prior = CorrectVisionAngle(raw);
            float gap = float.IsNaN(det.AngleKeypointDisagreementPx) ? 16f : det.AngleKeypointDisagreementPx;
            float weakest = Mathf.Min(det.TipConfidence, Mathf.Min(det.MidConfidence, det.HingeConfidence));
            float baseSigma = useLearnedAngleSigma && det.ModelAngleSigmaDeg > 0f
                && !float.IsInfinity(det.ModelAngleSigmaDeg)
                ? Mathf.Max(det.ModelAngleSigmaDeg, EffectiveLearnedSigmaFloorDeg)
                : fusedPriorSigmaDeg;
            priorSigma = baseSigma + fusedPriorGapGainDegPerPx * gap
                + (weakest < fusedWeakPeakConf ? fusedPriorWeakPeakDeg : 0f);
        }

        if (tipSigma <= 0f && midSigma <= 0f && float.IsNaN(prior))
        {
            EmitNoEstimate(trust, RejectReason.NoAngleKeypoint);
            return true;
        }

        bool Project(float th, out Vector2 tip, out Vector2 mid)
        {
            fk(th, out Vector3 tw, out Vector3 mw, out _);
            bool ok = ArcCropSolver.TryProject(tw, w2c, intr, out tip)
                    & ArcCropSolver.TryProject(mw, w2c, intr, out mid);
            tip += shift; mid += shift;
            return ok;
        }

        if (!SolveFusedAngle(Project, det.TipPixel, tipSigma, det.MidPixel, midSigma,
                prior, priorSigma, physicalRangeMinDeg, physicalRangeMaxDeg,
                out float angle, out float posteriorSigma, out float rmsPx))
        {
            EmitNoEstimate(trust, RejectReason.NoProjectionSolution);
            return true;
        }

        float confidence = Mathf.Clamp(fusedConfidenceRefDeg / Mathf.Max(posteriorSigma, 1e-3f), 0.05f, 1f);
        bool arcFramed = (trust & FrameTrust.ArcCropValid) != 0;
        if (!arcFramed) confidence *= nonArcCropConfidenceScale;

        trust |= FrameTrust.PhysicalRange;
        lastAngleTip = 0f;
        lastAngleMid = 0f;
        lastReprojRmsPx = rmsPx;
        lastTipReprojPx = 0f;
        lastMidReprojPx = 0f;
        lastKeypointsUsed = (tipSigma > 0f ? 1 : 0) + (midSigma > 0f ? 1 : 0);
        lastSolutionAmbiguous = false;
        lastPivotSource = PivotSource.DirectModel;
        lastPivotDepthM = 0f;
        lastAnchorPivotDivergenceM = 0f;
        LastFusedElbowShiftPx = shift.magnitude;
        lastFusedAngle = angle;
        lastConfidence = confidence;
        lastRejectReason = RejectReason.None;
        LastFrameTrust = trust;
        lastEmittedAngle = angle;
        OnHingeAngleEstimated?.Invoke(angle, confidence, _captureTimestamp);
        EmitObservation(raw, prior, angle, HingeObservationSource.Fused,
            det.ModelAngleConfidence, confidence, trust, RejectReason.None, true, false);

        if (diagFrame <= 3 || diagFrame % 30 == 0)
        {
            Debug.Log($"[HingeAngleEstimator] #{diagFrame} angle={angle:F1}° conf={confidence:F2} " +
                $"σpost={posteriorSigma:F1}° net={raw:F1}°(σ {priorSigma:F1}) kps={lastKeypointsUsed} " +
                $"rms={rmsPx:F1}px elbowShift={shift.magnitude:F0}px kpDis={det.AngleKeypointDisagreementPx:F1}px " +
                $"source=FUSED trust={trust} cond={TrackingSessionConditions.ActiveLabel}");
        }
        return true;
    }

    /// <summary>Fused path: full-frame px between the detected elbow peak and the anchor-projected
    /// elbow keypoint — the base pose's translation error as seen in the last frame.</summary>
    public float LastFusedElbowShiftPx { get; private set; }

    public delegate bool FusedProjection(float hingeAngleDeg, out Vector2 tipPx, out Vector2 midPx);

    /// <summary>
    /// cost(θ) = Σ_k ln(1 + (r_k(θ)/σ_k)²) + ½((θ − θ_net)/σ_net)² over [lo, hi]: 1° sweep,
    /// golden-section refine, posterior σ from the cost curvature. A σ ≤ 0 drops that term.
    /// Prototyped as GeometryReplaySelfTest stage H; keep the two in step.
    /// </summary>
    public static bool SolveFusedAngle(FusedProjection project,
        Vector2 tipPx, float tipSigma, Vector2 midPx, float midSigma,
        float priorDeg, float priorSigma, float lo, float hi,
        out float angle, out float posteriorSigma, out float rmsPx)
    {
        angle = float.NaN; posteriorSigma = float.PositiveInfinity; rmsPx = float.NaN;
        bool useTip = tipSigma > 0f, useMid = midSigma > 0f;
        bool usePrior = priorSigma > 0f && !float.IsNaN(priorDeg);
        if ((!useTip && !useMid && !usePrior) || hi <= lo) return false;

        float Cost(float th)
        {
            float c = 0f;
            if (useTip || useMid)
            {
                if (!project(th, out Vector2 pt, out Vector2 pm)) return float.PositiveInfinity;
                if (useTip) { float r = (pt - tipPx).magnitude / tipSigma; c += Mathf.Log(1f + r * r); }
                if (useMid) { float r = (pm - midPx).magnitude / midSigma; c += Mathf.Log(1f + r * r); }
            }
            if (usePrior) { float z = (th - priorDeg) / priorSigma; c += 0.5f * z * z; }
            return c;
        }

        float bestTh = lo, bestC = float.PositiveInfinity;
        for (float th = lo; th <= hi + 1e-3f; th += 1f)
        {
            float c = Cost(th);
            if (c < bestC) { bestC = c; bestTh = th; }
        }
        if (float.IsPositiveInfinity(bestC)) return false;

        float a = Mathf.Max(lo, bestTh - 1f), b = Mathf.Min(hi, bestTh + 1f);
        const float Invphi = 0.6180339887f;
        float x1 = b - (b - a) * Invphi, x2 = a + (b - a) * Invphi;
        float f1 = Cost(x1), f2 = Cost(x2);
        for (int it = 0; it < 20; it++)
        {
            if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - (b - a) * Invphi; f1 = Cost(x1); }
            else         { a = x1; x1 = x2; f1 = f2; x2 = a + (b - a) * Invphi; f2 = Cost(x2); }
        }
        angle = 0.5f * (a + b);

        const float h = 0.5f;
        float c0 = Cost(angle);
        float cm = Cost(Mathf.Max(lo, angle - h)), cp = Cost(Mathf.Min(hi, angle + h));
        float curvature = (float.IsInfinity(cm) || float.IsInfinity(cp)) ? 0f : (cp + cm - 2f * c0) / (h * h);
        posteriorSigma = curvature > 1e-6f ? 1f / Mathf.Sqrt(curvature) : 90f;

        if ((useTip || useMid) && project(angle, out Vector2 ft, out Vector2 fm))
        {
            float s = 0f; int n = 0;
            if (useTip) { s += (ft - tipPx).sqrMagnitude; n++; }
            if (useMid) { s += (fm - midPx).sqrMagnitude; n++; }
            rmsPx = Mathf.Sqrt(s / n);
        }
        return true;
    }

    /// <summary>Re-send the last angle with zero confidence and preserve the exact rejection reason.</summary>
    private void EmitNoEstimate(FrameTrust trust, RejectReason reason)
    {
        lastConfidence = 0f;
        lastReprojRmsPx = 0f;
        lastTipReprojPx = 0f;
        lastMidReprojPx = 0f;
        lastKeypointsUsed = 0;
        lastSolutionAmbiguous = false;
        lastRejectReason = reason;
        LastFrameTrust = trust;
        OnHingeAngleEstimated?.Invoke(lastEmittedAngle, 0f, _captureTimestamp);
        ForearmDetection det = _currentDetection;
        bool direct = preferDirectModelAngle && det.ModelAngleValid;
        float raw = direct ? det.ModelAngleDeg : float.NaN;
        float corrected = direct ? CorrectVisionAngle(raw) : float.NaN;
        EmitObservation(raw, corrected, lastEmittedAngle,
            direct ? HingeObservationSource.DirectModel : HingeObservationSource.LegacyGeometry,
            det.ModelAngleConfidence, 0f, trust, reason, false, false);

        if (diagFrame <= 3 || diagFrame % 30 == 0)
        {
            Debug.Log($"[HingeAngleEstimator] #{diagFrame} rejected={reason} " +
                $"trust={trust} rayStreak={_hingeRayStreak} " +
                $"triReady={_triangulationReady} sigma={det.ModelAngleSigmaDeg:F1}° " +
                $"cond={TrackingSessionConditions.ActiveLabel}");
        }
    }

    private void EmitObservation(float rawDirectAngleDeg, float correctedAngleDeg,
        float emittedAngleDeg, HingeObservationSource source,
        float rawConfidence, float scaledConfidence, FrameTrust trust,
        RejectReason reason, bool passedEstimatorGates, bool wasClamped)
    {
        if (_observationEmitted) return;
        _observationEmitted = true;
        ForearmDetection det = _currentDetection;
        float emittedAt = Time.realtimeSinceStartup;
        if (Tracking.HeadsetSessionLog.IsRecording)
            Tracking.HeadsetSessionLog.Record("estimator.csv",
                "capture_t,emit_t,app_frame,condition,source,raw_deg,corrected_deg,emitted_deg,accepted,was_clamped,reject_reason,trust_bits,raw_conf,scaled_conf,kp_disagreement_px,model_sigma_deg,learned_sigma_floor_deg,crop_x,crop_y,crop_w,crop_h",
                _captureTimestamp, emittedAt, Time.frameCount, TrackingSessionConditions.ActiveLabel, source,
                rawDirectAngleDeg, correctedAngleDeg, emittedAngleDeg, passedEstimatorGates, wasClamped,
                reason, (int)trust, rawConfidence, scaledConfidence, det.AngleKeypointDisagreementPx,
                det.ModelAngleSigmaDeg, source == HingeObservationSource.Fused ? EffectiveLearnedSigmaFloorDeg : float.NaN,
                det.CropRect.x, det.CropRect.y, det.CropRect.width, det.CropRect.height);
        OnHingeObservation?.Invoke(new HingeObservation(
            _captureTimestamp,
            emittedAt,
            rawDirectAngleDeg,
            correctedAngleDeg,
            emittedAngleDeg,
            source,
            rawConfidence,
            scaledConfidence,
            trust,
            reason,
            det.CropRect,
            det.TipConfidence,
            det.MidConfidence,
            det.HingeConfidence,
            det.AngleKeypointDisagreementPx,
            passedEstimatorGates,
            wasClamped,
            det.ModelAngleSigmaDeg,
            det.KeypointPresence));
    }

    // ══════════════════════════════════════════════════════════════
    // ── Reprojection Solver ───────────────────────────────────
    // ══════════════════════════════════════════════════════════════

    public enum PivotSource
    {
        None,
        DirectModel,
        CurrentHingeRay,
        Triangulated,
        RecentVision,
        AnchorFallback,
    }

    public enum RejectReason
    {
        None,
        BasePoseUntrusted,
        NoAngleKeypoint,
        NoProjectionSolution,
        OutlierResolveFailed,
        OutsidePhysicalRange,
        DirectModelUnavailable,
        AngleKeypointMismatch,
        DirectModelLowConfidence,
        /// <summary>The model input crop was not the projected-prior arc crop, so the
        /// angle head was asked to extrapolate outside its training framing.</summary>
        CropOutOfDistribution,
        /// <summary>The model's learned angle uncertainty (angle_sigma_degrees) was above
        /// maxModelAngleSigmaDeg.</summary>
        HighModelAngleSigma,
        /// <summary>rejectNonArcCropAngles is on and the crop was a recovery or full-view tile.</summary>
        NonArcCrop,
    }

    /// <summary>
    /// Everything the forward model needs to place a keypoint in world space for a
    /// candidate hinge angle, precomputed once per frame.
    /// </summary>
    public struct RigGeometry
    {
        /// <summary>World position of the tip's circle centre (the resolved pivot).</summary>
        public Vector3 CircleCenterWorld;
        /// <summary>Rotation from unscaled base-local space to world.</summary>
        public Quaternion BaseWorldRot;
        /// <summary>Base-local → world scale, applied per axis (may mirror).</summary>
        public Vector3 BaseScale;
        /// <summary>Unit hinge axis in unscaled base-local space.</summary>
        public Vector3 AxisHatLocal;
        /// <summary>Tip offset from the circle centre at angle 0, ⟂ to the axis, base-local.</summary>
        public Vector3 RadialTipLocal;
        /// <summary>Axial offset of the tip from the hinge pivot, base-local units.</summary>
        public float AxialTip;
        /// <summary>Fraction along hinge→tip at which the mid keypoint sits.</summary>
        public float MidFraction;
    }

    /// <summary>Outcome of one reprojection solve.</summary>
    public struct ReprojectionSolution
    {
        public bool Solved;
        /// <summary>Best angle in the GEOMETRY convention (before multiplier/offset).</summary>
        public float AngleGeometryDeg;
        /// <summary>Weighted RMS pixel residual at the solution.</summary>
        public float RmsPx;
        public float TipErrPx;
        public float MidErrPx;
        /// <summary>A second, well-separated minimum scored within the ambiguity margin.</summary>
        public bool Ambiguous;
        public bool TipOnlySolved;
        public float TipOnlyAngleDeg;
        public bool MidOnlySolved;
        public float MidOnlyAngleDeg;
        /// <summary>Pivot selected by the solve, independent of rendered-arm translation.</summary>
        public Vector3 PivotWorld;
        /// <summary>Camera-to-pivot distance along the hinge ray, in metres.</summary>
        public float PivotDepthM;
    }

    private RigGeometry BuildRigGeometry(Vector3 circleCenterWorld)
    {
        Vector3 axisHat = hingeAxisLocal.sqrMagnitude > 1e-8f
            ? hingeAxisLocal.normalized
            : Vector3.right;
        Vector3 refLocal = tipLocalPos - hingePivotLocal;
        float axial = Vector3.Dot(refLocal, axisHat);

        return new RigGeometry
        {
            CircleCenterWorld = circleCenterWorld,
            BaseWorldRot = baseWorldRot,
            BaseScale = EffectiveBaseScale,
            AxisHatLocal = axisHat,
            RadialTipLocal = refLocal - axial * axisHat,
            AxialTip = axial,
            MidFraction = midFraction
        };
    }

    /// <summary>
    /// World position of the tip (<paramref name="fraction"/> = 1) or any point
    /// along the forearm at hinge angle <paramref name="angleDeg"/>.
    ///
    /// Mirrors KeypointGeometry.ToWorld's composition — rotate in UNSCALED
    /// base-local space about the local hinge axis, then apply the (possibly
    /// mirrored) base scale, then the base rotation — but anchors the result at
    /// the observed circle centre instead of the anchor-derived base position, so
    /// the estimate does not inherit anchor/3DGS placement error.
    /// </summary>
    public static Vector3 ForearmPointWorld(in RigGeometry g, float angleDeg, float fraction)
    {
        Quaternion R = Quaternion.AngleAxis(angleDeg, g.AxisHatLocal);
        // Radial part rotates; the axial part does not. At fraction f the keypoint
        // sits f along hinge→tip, so its axial offset from the TIP's circle centre
        // is (f - 1) * axialTip.
        Vector3 offsetLocal = (fraction - 1f) * g.AxialTip * g.AxisHatLocal
                            + fraction * (R * g.RadialTipLocal);
        return g.CircleCenterWorld + g.BaseWorldRot * Vector3.Scale(offsetLocal, g.BaseScale);
    }

    /// <summary>
    /// Projects a world point to full-frame pixels using the same convention as
    /// ForearmKeypointDetector and the inverse of the estimator's unprojection:
    ///   u = x/z * fx + cx,   v = height - (y/z * fy + cy)
    /// Returns false when the point is at or behind the image plane.
    /// </summary>
    public static bool ProjectToPixel(Vector3 worldPoint, in Matrix4x4 worldToCam,
        in CameraIntrinsics intr, out Vector2 pixel)
    {
        Vector3 pc = worldToCam.MultiplyPoint3x4(worldPoint);
        if (pc.z <= 1e-4f) { pixel = default; return false; }
        pixel = new Vector2(
            pc.x / pc.z * intr.fx + intr.cx,
            intr.height - (pc.y / pc.z * intr.fy + intr.cy));
        return true;
    }

    /// <summary>Build a world-space camera ray from a full-frame pixel.</summary>
    public static bool TryPixelToWorldRay(Vector2 pixel, in CameraIntrinsics intr,
        in Matrix4x4 cameraToWorld, out Ray ray)
    {
        if (intr.fx <= 1e-4f || intr.fy <= 1e-4f || intr.width <= 0 || intr.height <= 0)
        {
            ray = default;
            return false;
        }

        float nx = (pixel.x - intr.cx) / intr.fx;
        float ny = (intr.height - pixel.y - intr.cy) / intr.fy;
        Vector3 directionCamera = new Vector3(nx, ny, 1f).normalized;
        ray = new Ray(cameraToWorld.GetPosition(),
            (cameraToWorld.rotation * directionCamera).normalized);
        return true;
    }

    /// <summary>
    /// Jointly solve hinge angle and pivot depth. The detected hinge pixel fixes
    /// the pivot ray; depth along that ray and angle are the only search variables.
    /// Consequently the solution is invariant to virtual/rendered-arm translation.
    /// </summary>
    public static ReprojectionSolution SolveByHingeRayReprojection(
        in RigGeometry g, in CameraIntrinsics intr, in Matrix4x4 cameraToWorld,
        Vector2 hingePixel,
        Vector2 tipPixel, float tipWeight,
        Vector2 midPixel, float midWeight,
        float loDeg, float hiDeg, float angleStepDeg,
        float minDepthM, float maxDepthM, float depthStepM,
        float ambiguitySeparationDeg, float ambiguityMarginPx,
        float continuityHintDeg)
    {
        var result = new ReprojectionSolution();
        float wSum = tipWeight + midWeight;
        if (wSum <= 0f || hiDeg <= loDeg || maxDepthM <= minDepthM
            || !TryPixelToWorldRay(hingePixel, intr, cameraToWorld, out Ray hingeRay))
        {
            return result;
        }

        angleStepDeg = Mathf.Max(angleStepDeg, 0.1f);
        depthStepM = Mathf.Max(depthStepM, 0.01f);
        int angleSteps = Mathf.Clamp(Mathf.CeilToInt((hiDeg - loDeg) / angleStepDeg), 1, 4096);
        int depthSteps = Mathf.Clamp(Mathf.CeilToInt((maxDepthM - minDepthM) / depthStepM), 1, 256);

        RigGeometry rig = g;
        CameraIntrinsics cam = intr;
        Matrix4x4 worldToCam = cameraToWorld.inverse;

        bool Score(float angle, float depth, out float weighted,
            out float tipSq, out float midSq)
        {
            weighted = 0f;
            tipSq = float.PositiveInfinity;
            midSq = float.PositiveInfinity;
            rig.CircleCenterWorld = hingeRay.origin + hingeRay.direction * depth;
            bool any = false;

            if (tipWeight > 0f)
            {
                if (!ProjectToPixel(ForearmPointWorld(rig, angle, 1f), worldToCam, cam,
                    out Vector2 projectedTip))
                    return false;
                tipSq = (projectedTip - tipPixel).sqrMagnitude;
                weighted += tipWeight * tipSq;
                any = true;
            }

            if (midWeight > 0f)
            {
                if (!ProjectToPixel(ForearmPointWorld(rig, angle, rig.MidFraction), worldToCam, cam,
                    out Vector2 projectedMid))
                    return false;
                midSq = (projectedMid - midPixel).sqrMagnitude;
                weighted += midWeight * midSq;
                any = true;
            }

            return any;
        }

        var coarseAngles = new List<float>(angleSteps + 1);
        var coarseDepths = new List<float>(angleSteps + 1);
        var coarseScores = new List<float>(angleSteps + 1);

        float bestAngle = 0f;
        float bestDepth = 0f;
        float bestScore = float.PositiveInfinity;
        float tipBestAngle = 0f, tipBestSq = float.PositiveInfinity;
        float midBestAngle = 0f, midBestSq = float.PositiveInfinity;

        for (int ai = 0; ai <= angleSteps; ai++)
        {
            float angle = Mathf.Lerp(loDeg, hiDeg, (float)ai / angleSteps);
            float angleBestDepth = minDepthM;
            float angleBestScore = float.PositiveInfinity;

            for (int di = 0; di <= depthSteps; di++)
            {
                float depth = Mathf.Lerp(minDepthM, maxDepthM, (float)di / depthSteps);
                if (!Score(angle, depth, out float score, out float tipSq, out float midSq))
                    continue;

                if (score < angleBestScore)
                {
                    angleBestScore = score;
                    angleBestDepth = depth;
                }
                if (tipWeight > 0f && tipSq < tipBestSq)
                {
                    tipBestSq = tipSq;
                    tipBestAngle = angle;
                }
                if (midWeight > 0f && midSq < midBestSq)
                {
                    midBestSq = midSq;
                    midBestAngle = angle;
                }
            }

            coarseAngles.Add(angle);
            coarseDepths.Add(angleBestDepth);
            coarseScores.Add(angleBestScore);
            if (angleBestScore < bestScore)
            {
                bestScore = angleBestScore;
                bestAngle = angle;
                bestDepth = angleBestDepth;
            }
        }

        if (float.IsPositiveInfinity(bestScore))
            return result;

        float bestRms = Mathf.Sqrt(bestScore / wSum);
        float rivalRms = float.PositiveInfinity;
        float rivalAngle = 0f;
        float rivalDepth = 0f;

        for (int i = 0; i < coarseScores.Count; i++)
        {
            float score = coarseScores[i];
            if (float.IsPositiveInfinity(score)) continue;
            bool localMinimum = (i == 0 || score <= coarseScores[i - 1])
                && (i == coarseScores.Count - 1 || score <= coarseScores[i + 1]);
            if (!localMinimum || Mathf.Abs(coarseAngles[i] - bestAngle) < ambiguitySeparationDeg)
                continue;

            float rms = Mathf.Sqrt(score / wSum);
            if (rms < rivalRms)
            {
                rivalRms = rms;
                rivalAngle = coarseAngles[i];
                rivalDepth = coarseDepths[i];
            }
        }

        bool ambiguous = !float.IsPositiveInfinity(rivalRms)
            && rivalRms - bestRms <= ambiguityMarginPx;
        float refinedAngle = bestAngle;
        float refinedDepth = bestDepth;
        if (ambiguous && !float.IsNaN(continuityHintDeg)
            && Mathf.Abs(rivalAngle - continuityHintDeg) < Mathf.Abs(bestAngle - continuityHintDeg))
        {
            refinedAngle = rivalAngle;
            refinedDepth = rivalDepth;
        }

        // Allocation-free local 2-D refinement around the selected coarse basin.
        float angleRadius = (hiDeg - loDeg) / angleSteps;
        float depthRadius = (maxDepthM - minDepthM) / depthSteps;
        float refinedScore = float.PositiveInfinity;
        for (int iteration = 0; iteration < 12; iteration++)
        {
            float iterationBestAngle = refinedAngle;
            float iterationBestDepth = refinedDepth;
            float iterationBestScore = refinedScore;

            for (int da = -1; da <= 1; da++)
            {
                float candidateAngle = Mathf.Clamp(refinedAngle + da * angleRadius, loDeg, hiDeg);
                for (int dd = -1; dd <= 1; dd++)
                {
                    float candidateDepth = Mathf.Clamp(refinedDepth + dd * depthRadius,
                        minDepthM, maxDepthM);
                    if (Score(candidateAngle, candidateDepth, out float score, out _, out _)
                        && score < iterationBestScore)
                    {
                        iterationBestScore = score;
                        iterationBestAngle = candidateAngle;
                        iterationBestDepth = candidateDepth;
                    }
                }
            }

            refinedAngle = iterationBestAngle;
            refinedDepth = iterationBestDepth;
            refinedScore = iterationBestScore;
            angleRadius *= 0.5f;
            depthRadius *= 0.5f;
        }

        if (!Score(refinedAngle, refinedDepth, out float finalScore,
            out float finalTipSq, out float finalMidSq))
            return result;

        result.Solved = true;
        result.AngleGeometryDeg = refinedAngle;
        result.RmsPx = Mathf.Sqrt(finalScore / wSum);
        result.TipErrPx = tipWeight > 0f ? Mathf.Sqrt(finalTipSq) : 0f;
        result.MidErrPx = midWeight > 0f ? Mathf.Sqrt(finalMidSq) : 0f;
        result.Ambiguous = ambiguous;
        result.TipOnlySolved = tipWeight > 0f && !float.IsPositiveInfinity(tipBestSq);
        result.TipOnlyAngleDeg = tipBestAngle;
        result.MidOnlySolved = midWeight > 0f && !float.IsPositiveInfinity(midBestSq);
        result.MidOnlyAngleDeg = midBestAngle;
        result.PivotDepthM = refinedDepth;
        result.PivotWorld = hingeRay.origin + hingeRay.direction * refinedDepth;
        return result;
    }

    /// <summary>
    /// Sweeps the hinge angle over [lo, hi], scoring each candidate by weighted
    /// squared reprojection error of the tip and mid pixels, then refines the best
    /// bracket by golden-section search. Static so HingeGeometrySelfTest can
    /// validate it in edit mode without a running scene.
    ///
    /// A weight of 0 excludes that keypoint. <paramref name="continuityHintDeg"/>
    /// breaks two-way ties (the circle projects to an ellipse, so a single pixel
    /// can match two angles); pass float.NaN when no previous estimate exists.
    /// </summary>
    public static ReprojectionSolution SolveByReprojection(
        in RigGeometry g, in CameraIntrinsics intr, in Matrix4x4 cameraToWorld,
        Vector2 tipPixel, float tipWeight,
        Vector2 midPixel, float midWeight,
        float loDeg, float hiDeg, float stepDeg,
        float ambiguitySeparationDeg, float ambiguityMarginPx,
        float continuityHintDeg)
    {
        var result = new ReprojectionSolution();
        float wSum = tipWeight + midWeight;
        if (wSum <= 0f || hiDeg <= loDeg) return result;

        stepDeg = Mathf.Max(stepDeg, 0.1f);
        Matrix4x4 worldToCam = cameraToWorld.inverse;
        int steps = Mathf.Clamp(Mathf.CeilToInt((hiDeg - loDeg) / stepDeg), 1, 4096);

        // `in` parameters cannot be captured by a local function — copy them out.
        RigGeometry rig = g;
        CameraIntrinsics cam = intr;

        // Local function: weighted squared pixel error at one angle, plus the
        // individual keypoint errors. Returns false when a used keypoint projects
        // behind the camera (that angle is simply not a candidate).
        bool Score(float angle, out float weighted, out float eTipSq, out float eMidSq)
        {
            weighted = 0f; eTipSq = float.PositiveInfinity; eMidSq = float.PositiveInfinity;
            bool any = false;

            if (tipWeight > 0f)
            {
                if (!ProjectToPixel(ForearmPointWorld(rig, angle, 1f), worldToCam, cam, out Vector2 p))
                    return false;
                eTipSq = (p - tipPixel).sqrMagnitude;
                weighted += tipWeight * eTipSq;
                any = true;
            }
            if (midWeight > 0f)
            {
                if (!ProjectToPixel(ForearmPointWorld(rig, angle, rig.MidFraction), worldToCam, cam, out Vector2 p))
                    return false;
                eMidSq = (p - midPixel).sqrMagnitude;
                weighted += midWeight * eMidSq;
                any = true;
            }
            return any;
        }

        // ── Coarse sweep ────────────────────────────────────────
        float bestAngle = 0f, bestScore = float.PositiveInfinity;
        float prev2 = float.PositiveInfinity, prev1 = float.PositiveInfinity;
        float prevAngle1 = 0f;
        float tipBestAngle = 0f, tipBestSq = float.PositiveInfinity;
        float midBestAngle = 0f, midBestSq = float.PositiveInfinity;

        // Local minima of the coarse curve, for the ambiguity check.
        var minimaAngles = new List<float>(8);
        var minimaScores = new List<float>(8);

        for (int i = 0; i <= steps; i++)
        {
            float angle = Mathf.Lerp(loDeg, hiDeg, (float)i / steps);
            if (!Score(angle, out float s, out float eTipSq, out float eMidSq))
            {
                prev2 = prev1; prev1 = float.PositiveInfinity; prevAngle1 = angle;
                continue;
            }

            if (s < bestScore) { bestScore = s; bestAngle = angle; }
            if (tipWeight > 0f && eTipSq < tipBestSq) { tipBestSq = eTipSq; tipBestAngle = angle; }
            if (midWeight > 0f && eMidSq < midBestSq) { midBestSq = eMidSq; midBestAngle = angle; }

            // Interior local minimum of the sampled curve
            if (prev1 < prev2 && prev1 < s)
            {
                minimaAngles.Add(prevAngle1);
                minimaScores.Add(prev1);
            }
            prev2 = prev1; prev1 = s; prevAngle1 = angle;
        }

        if (float.IsPositiveInfinity(bestScore)) return result;

        // Endpoints count as minima too — the true optimum may sit at a joint limit.
        if (minimaAngles.Count == 0)
        {
            minimaAngles.Add(bestAngle);
            minimaScores.Add(bestScore);
        }

        // ── Ambiguity: a rival minimum, well separated, scoring nearly as well ──
        float bestRms = Mathf.Sqrt(bestScore / wSum);
        float rivalRms = float.PositiveInfinity;
        float rivalAngle = 0f;
        for (int i = 0; i < minimaAngles.Count; i++)
        {
            if (Mathf.Abs(minimaAngles[i] - bestAngle) < ambiguitySeparationDeg) continue;
            float rms = Mathf.Sqrt(minimaScores[i] / wSum);
            if (rms < rivalRms) { rivalRms = rms; rivalAngle = minimaAngles[i]; }
        }
        bool ambiguous = rivalRms - bestRms <= ambiguityMarginPx;

        // Prefer the branch nearest the previous estimate when the two are tied.
        float refineAround = bestAngle;
        if (ambiguous && !float.IsNaN(continuityHintDeg)
            && Mathf.Abs(rivalAngle - continuityHintDeg) < Mathf.Abs(bestAngle - continuityHintDeg))
        {
            refineAround = rivalAngle;
        }

        // ── Golden-section refine within one coarse step either side ────────
        float span = (hiDeg - loDeg) / steps;
        float a = Mathf.Max(loDeg, refineAround - span);
        float b = Mathf.Min(hiDeg, refineAround + span);
        const float Invphi = 0.6180339887f;
        float c = b - (b - a) * Invphi;
        float d = a + (b - a) * Invphi;
        float fc = Score(c, out float sc, out _, out _) ? sc : float.PositiveInfinity;
        float fd = Score(d, out float sd, out _, out _) ? sd : float.PositiveInfinity;
        for (int it = 0; it < 24 && (b - a) > 0.01f; it++)
        {
            if (fc < fd)
            {
                b = d; d = c; fd = fc;
                c = b - (b - a) * Invphi;
                fc = Score(c, out float s, out _, out _) ? s : float.PositiveInfinity;
            }
            else
            {
                a = c; c = d; fc = fd;
                d = a + (b - a) * Invphi;
                fd = Score(d, out float s, out _, out _) ? s : float.PositiveInfinity;
            }
        }

        float finalAngle = 0.5f * (a + b);
        if (!Score(finalAngle, out float finalScore, out float finalTipSq, out float finalMidSq))
        {
            // Refinement wandered off the valid region — fall back to the coarse pick.
            finalAngle = refineAround;
            if (!Score(finalAngle, out finalScore, out finalTipSq, out finalMidSq))
                return result;
        }

        result.Solved = true;
        result.AngleGeometryDeg = finalAngle;
        result.RmsPx = Mathf.Sqrt(finalScore / wSum);
        result.TipErrPx = tipWeight > 0f ? Mathf.Sqrt(finalTipSq) : 0f;
        result.MidErrPx = midWeight > 0f ? Mathf.Sqrt(finalMidSq) : 0f;
        result.Ambiguous = ambiguous;
        result.TipOnlySolved = tipWeight > 0f && !float.IsPositiveInfinity(tipBestSq);
        result.TipOnlyAngleDeg = tipBestAngle;
        result.MidOnlySolved = midWeight > 0f && !float.IsPositiveInfinity(midBestSq);
        result.MidOnlyAngleDeg = midBestAngle;
        result.PivotWorld = g.CircleCenterWorld;
        result.PivotDepthM = Vector3.Distance(cameraToWorld.GetPosition(), g.CircleCenterWorld);
        return result;
    }

    // ── Angle conventions ───────────────────────────────────────

    /// <summary>
    /// Geometry/sensor convention → model convention. The active rig is
    /// multiplier=-1, offset=14°; omitting this made correct bends fail the
    /// [-140, 0] range gate while negative outliers were accepted.
    /// </summary>
    private float GeometryToModelAngle(float geometryDeg)
    {
        if (telemetryController == null) return geometryDeg;
        return geometryDeg * telemetryController.angleMultiplier + telemetryController.angleOffset;
    }

    /// <summary>
    /// The physical range is configured in MODEL units, but the solve sweeps in
    /// GEOMETRY units — map the interval across, handling a negative multiplier
    /// (which swaps the endpoints).
    /// </summary>
    private void GetSearchRangeGeometryDeg(out float loDeg, out float hiDeg)
    {
        float mult = telemetryController != null ? telemetryController.angleMultiplier : 1f;
        float offset = telemetryController != null ? telemetryController.angleOffset : 0f;

        if (Mathf.Abs(mult) < 1e-4f)
        {
            // Degenerate mapping — sweep the whole circle rather than nothing.
            loDeg = -180f; hiDeg = 180f;
            return;
        }

        float g1 = (physicalRangeMinDeg - offset) / mult;
        float g2 = (physicalRangeMaxDeg - offset) / mult;
        loDeg = Mathf.Min(g1, g2);
        hiDeg = Mathf.Max(g1, g2);
    }

    /// <summary>
    /// The BLE range calibrator can update the controller after this component's
    /// Start method has run. Refresh the gate for every detection so the estimator
    /// never accepts a visual angle that the calibrated mechanism cannot reach.
    /// </summary>
    private void RefreshPhysicalRangeFromController()
    {
        if (telemetryController == null)
            return;

        float min = telemetryController.minAngleLimit;
        float max = telemetryController.maxAngleLimit;
        if (float.IsNaN(min) || float.IsInfinity(min)
            || float.IsNaN(max) || float.IsInfinity(max))
            return;

        physicalRangeMinDeg = Mathf.Min(min, max);
        physicalRangeMaxDeg = Mathf.Max(min, max);
    }

    private bool IsAngleInPhysicalRange(float angleDeg, float toleranceDeg = 0f)
    {
        return !float.IsNaN(angleDeg) && !float.IsInfinity(angleDeg)
            && angleDeg >= physicalRangeMinDeg - toleranceDeg
            && angleDeg <= physicalRangeMaxDeg + toleranceDeg;
    }

    // ══════════════════════════════════════════════════════════════
    // ── Hinge Pivot Triangulator ──────────────────────────────
    // ══════════════════════════════════════════════════════════════

    private void AddHingeRay(Ray ray)
    {
        // Expire stale rays (oldest are at the front) so one bad batch can't
        // keep the solve above the residual gate indefinitely
        while (_rayTimes.Count > 0 && Now - _rayTimes[0] > rayMaxAgeSec)
            RemoveRayAt(0);

        Vector3 camPos = ray.origin;

        // Deduplicate: don't add rays from nearly-identical camera positions
        foreach (var pos in _rayCamPositions)
        {
            if (Vector3.Distance(camPos, pos) < 0.02f)
                return; // too close to an existing ray
        }

        // Enforce minimum baseline diversity: if adding this ray would exceed max capacity,
        // drop the oldest ray closest to another ray (keep spread wide)
        if (_hingeRays.Count >= maxRays)
            RemoveRayAt(0);

        _hingeRays.Add(ray);
        _rayCamPositions.Add(camPos);
        _rayTimes.Add(Now);
    }

    private void RemoveRayAt(int index)
    {
        _hingeRays.RemoveAt(index);
        _rayCamPositions.RemoveAt(index);
        _rayTimes.RemoveAt(index);
    }

    /// <summary>
    /// Solve for the pivot from the buffered hinge rays. On a high residual,
    /// prunes outlier rays (wrong detections from degenerate crops) once and
    /// re-solves. Returns true only when baseline spread is sufficient AND the
    /// mean point-to-ray residual is below maxTriangulationError — a solve that
    /// doesn't self-agree must not replace the anchor/ray fallback pivot.
    /// </summary>
    private bool TrySolveTriangulation(out Vector3 result, out float meanError)
    {
        result = Vector3.zero;
        meanError = 0f;

        if (_hingeRays.Count < 3) return false;

        // Check baseline spread
        Vector3 centroid = Vector3.zero;
        foreach (var camPos in _rayCamPositions) centroid += camPos;
        centroid /= _rayCamPositions.Count;

        float maxDispersion = 0f;
        foreach (var camPos in _rayCamPositions)
        {
            float d = Vector3.Distance(camPos, centroid);
            if (d > maxDispersion) maxDispersion = d;
        }
        if (maxDispersion < minBaseline) return false;

        if (!SolveRaysLeastSquares(out Vector3 p, out meanError)) return false;

        if (meanError > maxTriangulationError)
        {
            // Prune rays far from the current solution and re-solve once.
            float pruneDist = Mathf.Max(2f * meanError, 0.05f);
            for (int i = _hingeRays.Count - 1; i >= 0 && _hingeRays.Count > 3; i--)
            {
                if (DistancePointToRay(p, _hingeRays[i]) > pruneDist)
                    RemoveRayAt(i);
            }
            if (!SolveRaysLeastSquares(out p, out meanError)) return false;
        }

        if (meanError > maxTriangulationError) return false;

        result = p;
        return true;
    }

    private static float DistancePointToRay(Vector3 p, Ray ray)
    {
        float t = Vector3.Dot(p - ray.origin, ray.direction);
        return Vector3.Distance(p, ray.origin + t * ray.direction);
    }

    /// <summary>
    /// Closed-form least-squares point minimizing sum of squared distances to all
    /// buffered rays: each ray contributes a (I - dd^T) matrix; sum across rays,
    /// solve the 3x3 linear system.
    /// </summary>
    private bool SolveRaysLeastSquares(out Vector3 result, out float meanError)
    {
        result = Vector3.zero;
        meanError = 0f;

        // Build A (3×3) and b (3×1)
        float a00 = 0f, a01 = 0f, a02 = 0f;
        float a11 = 0f, a12 = 0f;
        float a22 = 0f;
        float b0 = 0f, b1 = 0f, b2 = 0f;

        for (int i = 0; i < _hingeRays.Count; i++)
        {
            Vector3 d = _hingeRays[i].direction;
            Vector3 o = _hingeRays[i].origin;

            // (I - d d^T) = [[1-dx², -dx dy, -dx dz],
            //                 [-dx dy, 1-dy², -dy dz],
            //                 [-dx dz, -dy dz, 1-dz²]]
            float rx = 1f - d.x * d.x;
            float ry = 1f - d.y * d.y;
            float rz = 1f - d.z * d.z;
            float rxy = -d.x * d.y;
            float rxz = -d.x * d.z;
            float ryz = -d.y * d.z;

            a00 += rx; a01 += rxy; a02 += rxz;
            a11 += ry; a12 += ryz;
            a22 += rz;

            // b = (I - d d^T) * o
            float bx = rx * o.x + rxy * o.y + rxz * o.z;
            float by = rxy * o.x + ry * o.y + ryz * o.z;
            float bz = rxz * o.x + ryz * o.y + rz * o.z;

            b0 += bx; b1 += by; b2 += bz;
        }


        // Solve 3×3 system via Cramer's rule (matrix is symmetric; a01,a02,a12 are the off-diagonals)
        float det = a00 * (a11 * a22 - a12 * a12)
                  - a01 * (a01 * a22 - a12 * a02)
                  + a02 * (a01 * a12 - a11 * a02);

        if (Mathf.Abs(det) < 1e-12f) return false;

        float invDet = 1f / det;
        float px = (b0 * (a11 * a22 - a12 * a12)
                  + a01 * (a12 * b2 - b1 * a22)
                  + a02 * (b1 * a12 - a11 * b2)) * invDet;
        float py = (a00 * (b1 * a22 - a12 * b2)
                  + b0 * (a02 * a12 - a01 * a22)
                  + a02 * (a01 * b2 - b1 * a02)) * invDet;
        float pz = (a00 * (a11 * b2 - b1 * a12)
                  + a01 * (b1 * a02 - a01 * b2)
                  + b0 * (a01 * a12 - a11 * a02)) * invDet;

        Vector3 p = new Vector3(px, py, pz);

        // Compute mean point-to-ray distance (quality metric)
        float totalErr = 0f;
        for (int i = 0; i < _hingeRays.Count; i++)
        {
            Vector3 d = _hingeRays[i].direction;
            Vector3 o = _hingeRays[i].origin;
            Vector3 toPoint = p - o;
            float t = Vector3.Dot(toPoint, d);
            Vector3 closest = o + t * d;
            totalErr += Vector3.Distance(p, closest);
        }
        meanError = totalErr / _hingeRays.Count;

        result = p;
        return true;
    }

    public void ResetTriangulator()
    {
        _hingeRays.Clear();
        _rayCamPositions.Clear();
        _rayTimes.Clear();
        _triangulationReady = false;
        _triangulatedPivotWorld = Vector3.zero;
        _lastHingeRayTime = float.NegativeInfinity;
        _hingeRayStreak = 0;
        _lastVisionPivotWorld = Vector3.zero;
        _lastVisionPivotTime = float.NegativeInfinity;
        lastPivotSource = PivotSource.None;
        lastRejectReason = RejectReason.None;
        triangulationReady = false;
        triangulationQuality = 0f;
    }
}
