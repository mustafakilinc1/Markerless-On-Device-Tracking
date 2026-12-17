// ──────────────────────────────────────────────────────────────
// KalmanPoseFusion.cs
// Multi-rate sensor fusion orchestrator using a proper 8-state
// error-state Extended Kalman Filter (ErrorStateEKF).
//
// Fuses three asynchronous sources:
//   1. Spatial Anchor  (Kabsch-optimal base pose — ~30 Hz)
//   2. BLE Telemetry   (timestamped hinge angle — ~20 Hz)
//   3. Visual Tracking (SparsePoseSolver analytic GN — ~30+ Hz)
//
// The error-state formulation avoids Euler-angle gimbal lock:
//   • Nominal rotation q_ref holds the large anchor orientation.
//   • Small tracking corrections accumulate in the δθ error state.
//   • After each visual base update, δθ is injected into q_ref
//     and reset to zero, keeping the linearisation valid.
//
// Hinge uses a constant-velocity model (φ, φ̇) so the EKF
// interpolates smoothly between 20 Hz BLE measurements at the
// 72 Hz output rate.
//
// Phase 5 — replaces the old 7-state additive EKF with a proper
// error-state formulation per the 3DGS tracking redesign plan.
//
// SCOPE: this component is VISION tracking. Its toggle starts and
// stops the camera → detector → EKF pipeline only. BLE tracking is
// a separate mode owned by BleTrackingController, which drives the
// hinge straight from the sensor with none of this running. The
// two are independent: either can run alone. When both are on the
// EKF fuses them here (BLE-authoritative, see IsBleAuthoritative)
// and its fused angle wins at the display end.
// ──────────────────────────────────────────────────────────────

using System;
using UnityEngine;
using UnityEngine.InputSystem;

public enum HingeRoutingMode
{
    BleAuthoritative,
    CalibrationFit,
    SoloVerify,
    VisionOnly,
}

public class KalmanPoseFusion : MonoBehaviour
{
    // ── Events ──────────────────────────────────────────────────

    public event Action<Vector3, Quaternion, float> OnFusedPoseUpdated;

    // ── Inspector: Dependencies ─────────────────────────────────

    [Header("Dependencies")]
    [SerializeField] private RobotBaseAnchorTracker anchorTracker;
    [SerializeField] private SplatPoseOptimizer poseOptimizer;
    [SerializeField] private SparsePoseSolver sparsePoseSolver;
    [SerializeField] private KeypointDetector2D keypointDetector;
    [SerializeField] private ForearmKeypointDetector forearmDetector;
    [SerializeField] private HingeAngleEstimator hingeEstimator;
    [SerializeField] private Transform robotBaseTransform;
    [SerializeField] private TelemetrySplatAvatarController telemetryController;

    // ── Inspector: EKF Process Noise ────────────────────────────

    [Header("EKF — Process Noise")]
    [Tooltip("Position random walk noise (m/√s).")]
    [SerializeField] private float sigmaPosWalk = 0.01f;
    [Tooltip("Rotation (δθ) random walk noise (deg/√s).")]
    [SerializeField] private float sigmaRotWalkDeg = 1.0f;
    [Tooltip("Hinge white-noise acceleration (deg/s^1.5).  Drives the constant-velocity process model.  Higher → more responsive.  " +
             "Raised 150→400 (2026-07-12): supports snappy −50→50° in ~1 s under sparse visual updates (~4 Hz).")]
    [SerializeField] private float sigmaHingeAccelDeg = 400.0f;

    // ── Inspector: EKF Measurement Noise ────────────────────────

    [Header("EKF — Measurement Noise")]
    [Tooltip("BLE hinge measurement std (degrees).  Tune based on observed BLE jitter.")]
    [Range(0.5f, 10f)] [SerializeField] private float bleNoiseStd = 2.0f;
    [Tooltip("Visual position measurement std at confidence=1 (metres).")]
    [SerializeField] private float visualPosNoiseStd = 0.005f;
    [Tooltip("Visual rotation measurement std at confidence=1 (degrees).")]
    [SerializeField] private float visualRotNoiseStd = 0.5f;
    [Tooltip("Visual hinge measurement std at confidence=1 (degrees).  Lower trust makes the hinge lag; higher makes it jittery. " +
             "Raised 0.2→1.5 (2026-07-12): the estimator's EMA pre-smoothing was removed (the EKF is now the single filter) " +
             "so raw per-frame measurements are noisier, and at ~30 Hz visual updates the filter gets 3× more corrections — " +
             "a larger R keeps the effective bandwidth similar while letting the NIS gate see honest innovation statistics.")]
    [SerializeField] private float visualHingeNoiseStd = 1.5f;
    [Tooltip("Minimum visual measurement noise multiplier when confidence=0.  Lower = more trust in low-confidence solves.")]
    [Range(2f, 100f)] [SerializeField] private float visualNoiseMaxMultiplier = 6f;
    [Tooltip("Replace the hand-set visualHingeNoiseStd with a running estimate of the residual " +
             "actually observed against BLE ground truth. The constant was ~19x too small in " +
             "variance on device (5.7° assumed vs ~23° measured), which pinned the Kalman gain " +
             "near 1 and mis-calibrated the NIS outlier gate.")]
    [SerializeField] private bool adaptVisualHingeNoise = true;
    [Tooltip("Floor for the learned visual hinge std (degrees). Stops a lucky run of residuals " +
             "from re-creating the over-trusting R this replaced.")]
    [SerializeField] private float minAdaptiveHingeNoiseStd = 1.5f;
    [Tooltip("Ceiling for the learned visual hinge std (degrees).")]
    [SerializeField] private float maxAdaptiveHingeNoiseStd = 45.0f;
    [Tooltip("BLE timestamp offset fitted against the vision capture clock. Subtracted from measured camera age.")]
    [SerializeField] private float visionBleLatencyOffsetSec;

    // ── Inspector: Visual hinge smoothing ───────────────────────

    [Header("Visual Hinge Smoothing (One-Euro)")]
    [Tooltip("Smooth visual hinge measurements before fusion. Cuts the still-arm wobble " +
             "(network noise amplified by the filter's motion extrapolation) while letting " +
             "fast motion through. See ErrorStateEKF.VisualHingePrefilter.")]
    [SerializeField] private bool smoothVisualHinge = true;
    // Defaults picked by GeometryReplaySelfTest's smoothing sweep over all 3230 v003
    // frames (2026-10-04): still-arm jitter 5.27°→3.62° with overall MAE unchanged
    // (7.61°→7.64°) and +1.0° while moving fast. Heavier settings cut jitter further
    // but add visible lag, and tracking speed is the priority.
    [Tooltip("Cutoff (Hz) while the arm is still. Lower = steadier at rest, laggier.")]
    [SerializeField] private float visualHingeMinCutoffHz = 2.0f;
    [Tooltip("Cutoff increase per °/s of hinge speed. Higher = less lag while moving.")]
    [SerializeField] private float visualHingeBeta = 0.005f;
    [Tooltip("Cutoff (Hz) of the speed estimate that drives the adaptation.")]
    [SerializeField] private float visualHingeDCutoffHz = 1.0f;

    // ── Inspector: EKF Initial Uncertainty ──────────────────────

    [Header("EKF — Initial Uncertainty")]
    [Tooltip("Initial position standard deviation (m).")]
    [SerializeField] private float initPosStd = 0.1f;
    [Tooltip("Initial rotation standard deviation (degrees).")]
    [SerializeField] private float initRotStdDeg = 5.0f;
    [Tooltip("Initial hinge angle standard deviation (degrees).")]
    [SerializeField] private float initHingeStdDeg = 10.0f;
    [Tooltip("Initial hinge velocity standard deviation (deg/s).")]
    [SerializeField] private float initHingeRateStd = 30.0f;

    // ── Inspector: Visual Tracking Trust ────────────────────────

    [Header("Visual Tracking Trust")]
    [Tooltip("Minimum confidence before visual measurements are rejected entirely.")]
    [Range(0f, 1f)] [SerializeField] private float minVisualConfidence = 0.05f;
    [Tooltip("Minimum confidence for the vision HINGE path specifically. The estimator's " +
             "confidence is now the reprojection residual scaled by keypoint confidence, so " +
             "this is a real quality threshold rather than a proxy for 'two keypoints agreed'.")]
    [Range(0f, 1f)] [SerializeField] private float minVisualHingeConfidence = 0.12f;
    [Tooltip("Confidence at or above which the hinge is considered visually LOCKED. Below it " +
             "measurements are still fused (with inflated noise) — they just don't claim a lock.")]
    [Range(0f, 1f)] [SerializeField] private float visualHingeLockConfidence = 0.30f;

    // ── Inspector: Anti-Drift Boundary ──────────────────────────

    [Header("Anti-Drift Boundary")]
    [Tooltip("Hard boundary (metres) from anchor position.  Act as a safety clamp after visual updates.")]
    [SerializeField] private float maxTrackingRadius = 0.15f;

    [Tooltip("Maximum allowed rotation drift from anchor (degrees).  Clamps yaw/roll drift when visual lock is intermittent.  " +
             "Reduced from 10°→5° to catch cumulative drift earlier.")]
    [SerializeField] private float maxRotationDriftDeg = 5f;

    // ── Inspector: Diagnostics (Read-Only) ──────────────────────

    [Header("Diagnostics (Read-Only)")]
    [SerializeField] private Vector3 fusedPosition;
    [SerializeField] private Quaternion fusedRotation;
    [SerializeField] private float fusedHingeAngle;
    [SerializeField] private float fusedHingeVelocity;
    [SerializeField] private float currentConfidence;
    [SerializeField] private bool bleActive;
    [SerializeField] private bool hasVisualLock;
    [SerializeField] private int ekfUpdateCount;
    [SerializeField] private int ekfRejectCount;
    [SerializeField] private int ekfGatedCount;
    [SerializeField] private int ekfBleSkipCount;
    [SerializeField] private int ekfNoFilterCount;
    [SerializeField] private int ekfNonFiniteCount;
    [SerializeField] private float maxGatedConf;
    [SerializeField] private float posCovDiag;
    [SerializeField] private float hingeCovDiag;

    // ── Public properties ───────────────────────────────────────

    public Vector3    FusedPosition    => fusedPosition;
    public Quaternion FusedRotation    => fusedRotation;
    public float      FusedHingeAngle  => fusedHingeAngle;
    public float      FusedHingeVelocity => fusedHingeVelocity;

    /// <summary>How far (deg) the EKF may extrapolate past the last visual measurement.
    /// Exposed for the lag A/B test; see ErrorStateEKF.MaxVisualPredictionLeadDeg.</summary>
    public float MaxVisualPredictionLeadDeg
    {
        get => _ekf.MaxVisualPredictionLeadDeg;
        set => _ekf.MaxVisualPredictionLeadDeg = value;
    }
    public float      HingeCovariance  => _ekf.IsInitialised ? _ekf.GetCovariance(6, 6) : 0f;
    public float      LastVisualHingeKalmanGain { get; private set; }
    public float      VisionBleLatencyOffsetSec => visionBleLatencyOffsetSec;
    public HingeRoutingMode RoutingMode { get; private set; } = HingeRoutingMode.BleAuthoritative;

    /// <summary>
    /// True while vision tracking is switched on — the camera, detector and EKF are
    /// running. Independent of BLE tracking, which needs none of them and is owned by
    /// <see cref="BleTrackingController"/>.
    /// </summary>
    public bool       IsVisionTracking => _visionTrackingEnabled;

    /// <summary>
    /// True when vision tracking is on and at least one valid anchor pose has seeded
    /// the fused state. A momentary anchor-validity drop does not invalidate the fused
    /// hinge: LateUpdate deliberately coasts on the last smoothed anchor pose and keeps
    /// publishing <see cref="OnFusedPoseUpdated"/> during that gap.
    /// </summary>
    public bool       IsTracking       => _visionTrackingEnabled && _anchorSmoothInit;

    /// <summary>
    /// True when the BLE sensor is connected (Ready) and has delivered a packet
    /// within the last second. While authoritative, the sensor drives the EKF
    /// hinge directly and visual hinge measurements are suppressed. If BLE stalls
    /// (&gt;1 s) authority reverts to visual tracking automatically.
    /// </summary>
    private bool IsBleAuthoritative =>
        RoutingMode != HingeRoutingMode.SoloVerify
        && RoutingMode != HingeRoutingMode.VisionOnly
        &&
        HM10BluetoothManager.Instance != null
        && HM10BluetoothManager.Instance.IsStreaming
        && (Time.time - _lastBleTimestamp) < 1.0f;

    // ── Vision Tracking Toggle ──────────────────────────────────

    [Header("Vision Tracking Toggle")]
    [Tooltip("Button that starts/stops VISION tracking (camera + detector + EKF).\n" +
             "BLE tracking has its own button, owned by BleTrackingController.")]
    [SerializeField] private UnityEngine.UI.Button trackingButton;
    [SerializeField] private TMPro.TMP_Text trackingButtonLabel;
    [SerializeField] private string startLabel = "Start Vision Tracking";
    [SerializeField] private string stopLabel = "Stop Vision Tracking";
    [SerializeField] private bool _visionTrackingEnabled;
    [Tooltip("Switch vision tracking on automatically one frame after launch (same as pressing the button).")]
    [SerializeField] private bool startVisionTrackingOnLaunch = true;

    /// <summary>Legacy name kept for existing UnityEvent wiring — toggles vision tracking.</summary>
    public void ToggleTracking() => ToggleVisionTracking();

    public void ToggleVisionTracking() => SetVisionTracking(!_visionTrackingEnabled);

    /// <summary>
    /// Starts/stops the visual pipeline. This does not touch BLE: the sensor can stream
    /// (and drive the model on its own) with vision off, and vice versa.
    /// </summary>
    public void SetVisionTracking(bool on)
    {
        _visionTrackingEnabled = on;
        Debug.Log($"[KalmanPoseFusion] Vision tracking toggled → {_visionTrackingEnabled}");

        if (trackingButtonLabel != null)
            trackingButtonLabel.text = _visionTrackingEnabled ? stopLabel : startLabel;

        // poseOptimizer (SplatPoseOptimizer) is NOT enabled here (2026-07-12): it is
        // legacy/unused in the forearm-only pipeline (OnVisualTrackingUpdate below is
        // dead code — HingeAngleEstimator.OnHingeAngleEstimated is the only hinge
        // source now) but it unconditionally runs a Gaussian-Newton + Sobel + JFA
        // GPU pass on EVERY camera frame with no throttling. On-device log
        // (headset-log.txt, 2026-07-12) showed it running alongside the new async
        // CNN detector and, combined with the 10→30Hz camera-rate change, crashing
        // the app to ~18 fps. See ForearmKeypointDetector for the actual hinge path.

        // Fresh triangulation on every tracking (re)start: the user typically
        // toggles after re-calibrating anchors or when tracking misbehaves, and
        // rays buffered before that point would keep poisoning the pivot solve.
        if (_visionTrackingEnabled && hingeEstimator != null)
            hingeEstimator.ResetTriangulator();

        // The camera provider is the single gate on the whole visual pipeline: with it
        // disabled, OnNewFrame never fires so the detector and hinge estimator go idle.
        CameraFrameProvider cfp = FindFirstObjectByType<CameraFrameProvider>();
        if (cfp != null)
            cfp.enabled = _visionTrackingEnabled
                || (forearmDetector != null && forearmDetector.CaptureEnabled);
    }

    // ── Private state ───────────────────────────────────────────

    private ErrorStateEKF _ekf = new ErrorStateEKF();

    // Anchor smoothing (provides the nominal q_ref for EKF init)
    private Vector3    _smoothAnchorPos;
    private Quaternion _smoothAnchorRot;
    private bool       _anchorSmoothInit;

    // Raw (pre-display-offset) anchor pose — the PHYSICAL arm's base. Kept
    // separate from _smoothAnchorPos, which carries the calibration offsets that
    // place the rendered avatar (deliberately offset from the real arm in the
    // current setup). Only the raw pose is valid for camera-ray geometry.
    private Vector3    _rawAnchorPos;
    private Quaternion _rawAnchorRot = Quaternion.identity;
    // True only while the anchor pose is genuinely live, not coasted-on-stale.
    private bool       _anchorPoseTrusted;
    // One-shot guard for the geometry-base wiring report (see LogGeometryBaseWiring).
    private bool       _geometryWiringLogged;

    // ── Adaptive visual-hinge measurement noise ─────────────────
    // EWMA smoothing on the squared residual. 0.02 ≈ a ~50-sample time constant:
    // at ~5–10 Hz vision that is 5–10 s, slow enough to average over a sweep rather
    // than chase one bad detection, fast enough to follow a model swap within a session.
    private const float AdaptiveHingeNoiseAlpha = 0.02f;
    // A BLE reading older than this no longer describes the same arm pose as the
    // visual measurement, so the difference would be dominated by motion, not error.
    private const float BleTruthFreshnessSec = 0.2f;
    private float _adaptiveHingeNoiseVar;
    private float _adaptiveHingeNoiseStd = 1.5f;
    private int   _adaptiveHingeNoiseSamples;

    /// <summary>Last measured capture→fuse latency of a visual hinge measurement (ms). Diagnostic.</summary>
    public float visualHingeLatencyMs { get; private set; }

    /// <summary>Current learned visual hinge measurement std (degrees). Diagnostic.</summary>
    public float adaptiveHingeNoiseStd => _adaptiveHingeNoiseStd;

    // BLE state
    private float _rawBluetoothAngle;
    private float _lastBleAngle;
    private float _lastBleTimestamp;
    private float _lastBleRealtimeTimestamp;
    private bool  _bleReceived;
    private bool  _isSubscribed;
    private const int AdaptiveBleBufferCapacity = 1024;   // ~3.4 s at the ~300 Hz every-frame BLE stream (12/11)
    private readonly float[] _adaptiveBleTimes = new float[AdaptiveBleBufferCapacity];
    private readonly float[] _adaptiveBleAngles = new float[AdaptiveBleBufferCapacity];
    private int _adaptiveBleHead;
    private int _adaptiveBleCount;

    private int _diagFrame;

    // WI-6: Focus-loss tracking state
    private bool _wasUnfocused;
    private float _focusLostTime;
    private bool _cfpEnabledBeforeFocusLoss;

    // Focus debounce: ignore events during the first few seconds (Quest startup churn)
    // and ignore lost/regained pairs shorter than the debounce threshold.
    private const float FocusStartupGracePeriod = 5f;
    private const float FocusDebounceThreshold = 0.5f;

    private int   _consecutiveLowConfFrames;
    private const int   MinConsecutiveLowConf = 15; // frames before allowing leak (was 5)

    // ── Lifecycle ───────────────────────────────────────────────

    private void Awake()
    {
        Application.focusChanged += OnApplicationFocus;
        ApplyVisualHingeSmoothing();
    }

    // Inspector edits in Play mode take effect immediately, for tuning on device/in editor.
    private void OnValidate()
    {
        if (Application.isPlaying) ApplyVisualHingeSmoothing();
    }

    private void ApplyVisualHingeSmoothing()
    {
        if (!smoothVisualHinge) { _ekf.VisualHingePrefilter = null; return; }
        if (_ekf.VisualHingePrefilter == null)
            _ekf.VisualHingePrefilter = new OneEuroFilter(
                visualHingeMinCutoffHz, visualHingeBeta, visualHingeDCutoffHz);
        _ekf.VisualHingePrefilter.MinCutoffHz = visualHingeMinCutoffHz;
        _ekf.VisualHingePrefilter.Beta = visualHingeBeta;
        _ekf.VisualHingePrefilter.DCutoffHz = visualHingeDCutoffHz;
    }

    private void Start()
    {
        if (anchorTracker == null)     anchorTracker     = FindFirstObjectByType<RobotBaseAnchorTracker>();
        if (poseOptimizer == null)     poseOptimizer     = FindFirstObjectByType<SplatPoseOptimizer>();
        if (sparsePoseSolver == null)  sparsePoseSolver  = FindFirstObjectByType<SparsePoseSolver>();
        if (keypointDetector == null)  keypointDetector  = FindFirstObjectByType<KeypointDetector2D>();
        if (forearmDetector == null)   forearmDetector   = FindFirstObjectByType<ForearmKeypointDetector>();
        if (hingeEstimator == null)    hingeEstimator    = FindFirstObjectByType<HingeAngleEstimator>();
        if (telemetryController == null) telemetryController = TelemetrySplatAvatarController.Active;
        if (robotBaseTransform == null && anchorTracker != null) robotBaseTransform = anchorTracker.transform;

        if (poseOptimizer != null)
        {
            poseOptimizer.OnPoseOptimized += OnVisualTrackingUpdate;
            // Kept disabled — see the explanatory comment in SetVisionTracking().
            poseOptimizer.enabled = false;
        }
        if (sparsePoseSolver != null)
        {
            sparsePoseSolver.OnPoseOptimized += OnVisualTrackingUpdate;
        }
        if (hingeEstimator != null)
        {
            hingeEstimator.OnHingeAngleEstimated += OnHingeAngleEstimated;
        }
        CameraFrameProvider cfp = FindFirstObjectByType<CameraFrameProvider>();
        if (cfp != null) cfp.enabled = _visionTrackingEnabled;

        if (trackingButton != null)
            trackingButton.onClick.AddListener(ToggleVisionTracking);
        if (trackingButtonLabel != null)
            trackingButtonLabel.text = _visionTrackingEnabled ? stopLabel : startLabel;

        // WI-8: IL2CPP serialized-default safety
        if (maxRotationDriftDeg < 0.5f) maxRotationDriftDeg = 5f;
        if (maxTrackingRadius < 0.001f) maxTrackingRadius = 0.15f;
        if (visualHingeNoiseStd < 0.001f) visualHingeNoiseStd = 1.5f;
        if (visualPosNoiseStd < 0.0001f) visualPosNoiseStd = 0.005f;
        if (visualRotNoiseStd < 0.01f) visualRotNoiseStd = 0.5f;
        if (minAdaptiveHingeNoiseStd < 0.001f) minAdaptiveHingeNoiseStd = 1.5f;
        if (maxAdaptiveHingeNoiseStd < minAdaptiveHingeNoiseStd) maxAdaptiveHingeNoiseStd = 45.0f;
        // Start the learned R at the hand-set value so behaviour before the first BLE
        // residual arrives is exactly the old behaviour.
        _adaptiveHingeNoiseStd = Mathf.Clamp(visualHingeNoiseStd,
            minAdaptiveHingeNoiseStd, maxAdaptiveHingeNoiseStd);
        _adaptiveHingeNoiseVar = _adaptiveHingeNoiseStd * _adaptiveHingeNoiseStd;
        _adaptiveHingeNoiseSamples = 0;

        TrySubscribeBluetooth();
        DumpState();

        if (startVisionTrackingOnLaunch) StartCoroutine(StartVisionTrackingNextFrame());
    }

    private System.Collections.IEnumerator StartVisionTrackingNextFrame()
    {
        // Same path as pressing the button, one frame later so every Start() has run.
        yield return null;
        if (!_visionTrackingEnabled) SetVisionTracking(true);
    }

    private void OnDestroy()
    {
        RoutingMode = HingeRoutingMode.BleAuthoritative;
        Application.focusChanged -= OnApplicationFocus;
        if (poseOptimizer != null)    poseOptimizer.OnPoseOptimized    -= OnVisualTrackingUpdate;
        if (sparsePoseSolver != null) sparsePoseSolver.OnPoseOptimized -= OnVisualTrackingUpdate;
        if (hingeEstimator != null)   hingeEstimator.OnHingeAngleEstimated -= OnHingeAngleEstimated;
        UnsubscribeBluetooth();
    }

    private void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; }

    private void OnDisable()
    {
        LimbRigManager.LimbChanged -= OnLimbChanged;
        RoutingMode = HingeRoutingMode.BleAuthoritative;
    }

    private bool _limbSeeded;

    /// <summary>
    /// Limb switch: the EKF state (pose + hinge covariance) belongs to the old limb, so drop it and
    /// re-seed from scratch on the first measurement of the new one. Vision tracking itself keeps
    /// running (decision: the same toggle state continues on the new limb after this clean reset).
    /// </summary>
    private void OnLimbChanged(Limb limb)
    {
        var rig = LimbRigManager.ActiveRigOrNull;
        if (rig == null) return;
        if (!_limbSeeded) { _limbSeeded = true; if (limb == Limb.Arm) return; } // startup broadcast, arm
        if (rig.telemetry != null) telemetryController = rig.telemetry;
        if (forearmDetector == null) forearmDetector = FindFirstObjectByType<ForearmKeypointDetector>();
        _ekf.Reset();
        _adaptiveHingeNoiseStd = Mathf.Clamp(visualHingeNoiseStd, minAdaptiveHingeNoiseStd, maxAdaptiveHingeNoiseStd);
        _adaptiveHingeNoiseVar = _adaptiveHingeNoiseStd * _adaptiveHingeNoiseStd;
        _adaptiveHingeNoiseSamples = 0;
        // Do not let the old limb's last fused angle drive the new limb: hold the new rig's pose.
        fusedHingeAngle = telemetryController != null ? telemetryController.CurrentAngle : 0f;
        if (hingeEstimator != null) hingeEstimator.ResetTriangulator();
        Debug.Log($"[KalmanPoseFusion] Limb -> {limb}: EKF reset, fused hinge held at {fusedHingeAngle:F1} deg, " +
                  $"vision tracking {(_visionTrackingEnabled ? "continues on the new limb" : "off")}.");
    }

    public void SetRoutingMode(HingeRoutingMode mode)
    {
        RoutingMode = mode;
        Debug.Log($"[KalmanPoseFusion] Hinge routing → {mode}");
    }

    public void SetVisionLatencyOffset(float offsetSec)
    {
        if (float.IsNaN(offsetSec) || float.IsInfinity(offsetSec))
            throw new ArgumentOutOfRangeException(nameof(offsetSec));
        visionBleLatencyOffsetSec = Mathf.Clamp(offsetSec, -0.30f, 0.30f);
    }

    public void SetVisualHingeNoise(float stdDeg)
    {
        if (float.IsNaN(stdDeg) || float.IsInfinity(stdDeg) || stdDeg <= 0f)
            throw new ArgumentOutOfRangeException(nameof(stdDeg));
        visualHingeNoiseStd = Mathf.Clamp(stdDeg,
            minAdaptiveHingeNoiseStd, maxAdaptiveHingeNoiseStd);
        _adaptiveHingeNoiseStd = visualHingeNoiseStd;
        _adaptiveHingeNoiseVar = visualHingeNoiseStd * visualHingeNoiseStd;
        _adaptiveHingeNoiseSamples = 1;
    }

    private void DumpState()
    {
        Debug.Log($"[KalmanPoseFusion] ── State ──\n" +
            $"  visionTracking      = {_visionTrackingEnabled}\n" +
            $"  IsTracking          = {IsTracking}\n" +
            $"  BLE active          = {bleActive}\n" +
            $"  EKF initialised     = {_ekf.IsInitialised}\n" +
            $"  anchorTracker       = {(anchorTracker != null ? anchorTracker.name : "NULL")}\n" +
            $"  poseOptimizer       = {(poseOptimizer != null ? poseOptimizer.name : "NULL")}\n" +
            $"  sparsePoseSolver    = {(sparsePoseSolver != null ? sparsePoseSolver.name : "NULL")}\n" +
            $"  telemetryController = {(telemetryController != null ? telemetryController.name : "NULL")}\n" +
            $"\n  Keyboard: [P] toggle vision tracking");
    }

    // ── Bluetooth ───────────────────────────────────────────────

    private void TrySubscribeBluetooth()
    {
        if (_isSubscribed) return;
        if (HM10BluetoothManager.Instance != null)
        {
            HM10BluetoothManager.Instance.OnSensorDataReceived += OnBluetoothData;
            _isSubscribed = true;
        }
    }

    private void UnsubscribeBluetooth()
    {
        if (!_isSubscribed) return;
        if (HM10BluetoothManager.Instance != null)
            HM10BluetoothManager.Instance.OnSensorDataReceived -= OnBluetoothData;
        _isSubscribed = false;
    }

    private void OnBluetoothData(ArmSensorData d)
    {
        _rawBluetoothAngle = d.flexAngle;
        _lastBleTimestamp  = Time.time;
        _lastBleRealtimeTimestamp = HM10BluetoothManager.Instance != null
            ? HM10BluetoothManager.Instance.LastMeasurementRealtime
            : Time.realtimeSinceStartup;
        BleMappingParams mapping = BleAngleMapping.FromController(telemetryController);
        BleAngleMapping.ToModelSpace(d.flexAngle, in mapping,
            out float modelUnclamped, out _);
        int write = (_adaptiveBleHead + _adaptiveBleCount) % AdaptiveBleBufferCapacity;
        if (_adaptiveBleCount == AdaptiveBleBufferCapacity)
        {
            _adaptiveBleHead = (_adaptiveBleHead + 1) % AdaptiveBleBufferCapacity;
            write = (_adaptiveBleHead + _adaptiveBleCount - 1) % AdaptiveBleBufferCapacity;
        }
        else
        {
            _adaptiveBleCount++;
        }
        _adaptiveBleTimes[write] = _lastBleRealtimeTimestamp;
        _adaptiveBleAngles[write] = modelUnclamped;
        _bleReceived       = true;
    }

    // ── Visual tracking callback ────────────────────────────────

    /// <summary>
    /// Receives hinge angle estimate from the closed-form forearm keypoint estimator.
    /// Only updates the EKF hinge (not base pose). Base stays anchor-locked.
    /// </summary>
    private void OnHingeAngleEstimated(float hingeAngleDeg, float conf, float captureTimestamp)
    {
        currentConfidence = conf;

        // Gate on the estimate's own quality, not on a conjunction of trust bits.
        //
        // HISTORY (2026-08-19): this used to require AngleAgreement AND TipMidRatio
        // AND PhysicalRange all set. Both AngleAgreement and TipMidRatio were only
        // ever raised inside the estimator's `if (tipOk && midOk)` branch, so the
        // mask silently made TWO things impossible: every single-keypoint frame was
        // discarded no matter how good it was, and any frame whose ratio check
        // cleared midOk could never afterwards raise AngleAgreement — so a frame
        // with a 4.6° tip/mid agreement was still thrown away. Combined with the
        // degenerate ray↔plane geometry that has since been replaced, the mask was
        // unsatisfiable in practice: the 2026-08-19 headset log shows updates=0
        // across a full 95 s session while the detector was producing complete
        // keypoint sets on roughly half of all frames.
        //
        // The estimator searches only inside the configured physical range and
        // emits a continuous confidence from keypoint, pivot and reprojection
        // evidence. R/A/P remain diagnostics; they are not measurement gates.
        // Weak but usable frames are fused with inflated noise and the EKF's NIS
        // innovation test remains the final outlier defence.
        // Deliberately NOT max()'d with minVisualConfidence: that field gates the
        // full visual-POSE path, whose confidence means something different. Sharing
        // one threshold across two different confidence scales is how the old gate
        // ended up mis-tuned in the first place.
        bool finiteMeasurement = !float.IsNaN(hingeAngleDeg)
            && !float.IsInfinity(hingeAngleDeg)
            && !float.IsNaN(conf) && !float.IsInfinity(conf);
        bool usable = finiteMeasurement && conf >= minVisualHingeConfidence;

        hasVisualLock = usable && conf >= visualHingeLockConfidence;

        // Split, deliberately. These four early returns used to be two lines that
        // incremented neither counter, so "no measurement ever arrived" and "every
        // measurement was gated out" both printed as updates=0 rejects=0 -- which is
        // exactly what made the 2026-08-29 session unreadable. ekfRejectCount stays
        // reserved for the EKF NIS innovation gate; it is not a confidence gate.
        if (!_ekf.IsInitialised) { ekfNoFilterCount++;  return; }
        if (!finiteMeasurement)  { ekfNonFiniteCount++; return; }
        if (!usable)
        {
            ekfGatedCount++;
            // How far below the threshold we actually are. An order of magnitude short
            // means raising minVisualHingeConfidence is not the fix.
            maxGatedConf = Mathf.Max(maxGatedConf, conf);
            return;
        }

        float noiseScale = 1f + (1f - Mathf.Max(conf, 0.1f)) * (visualNoiseMaxMultiplier - 1f);

        // Learn R from evidence whenever BLE truth is on hand — including (especially)
        // while BLE is authoritative and the visual measurement is not being fused.
        // Those are the frames where a real residual is observable.
        LearnVisualHingeNoise(hingeAngleDeg, noiseScale, captureTimestamp);

        // BLE-authoritative hinge: when the sensor is connected and streaming, the
        // EKF hinge is trusted from BLE alone and the (noisy) visual estimate is not
        // fed in. Vision still runs so keypoints continue to be logged for training —
        // it just no longer fights the sensor for the displayed angle.
        if (IsBleAuthoritative) { ekfBleSkipCount++; return; }

        float baseStd = adaptVisualHingeNoise ? _adaptiveHingeNoiseStd : visualHingeNoiseStd;
        float hingeNoiseVar = baseStd * baseStd * noiseScale * noiseScale;

        // The angle describes a camera frame captured `latency` seconds ago; the EKF
        // applies it retroactively at that instant instead of treating it as current.
        float latency = captureTimestamp > 0f
            ? Mathf.Max(0f, Time.realtimeSinceStartup - captureTimestamp
                - visionBleLatencyOffsetSec)
            : 0f;
        visualHingeLatencyMs = latency * 1000f;

        float priorVariance = _ekf.GetCovariance(6, 6);
        LastVisualHingeKalmanGain = priorVariance /
            Mathf.Max(1e-6f, priorVariance + hingeNoiseVar);
        if (_ekf.UpdateVisualHinge(hingeAngleDeg, Mathf.Sqrt(hingeNoiseVar), latency))
            ekfUpdateCount++;
        else
            ekfRejectCount++;
    }

    /// <summary>
    /// Drive the visual hinge measurement noise from the residual actually observed
    /// against BLE ground truth, instead of a hand-set constant.
    ///
    /// Why: <see cref="visualHingeNoiseStd"/> = 1.5° at the observed conf ≈ 0.44
    /// yields σ ≈ 5.7°, against a measured on-device error of ~23°. That is ~19× too
    /// small in VARIANCE, which puts the Kalman gain at essentially 1 (the filter
    /// simply copies the vision angle) and — worse — calibrates the EKF's NIS outlier
    /// gate against the same wrong R, so the gate cannot flag the bad measurements
    /// either. Both failures share one cause, so both are fixed by measuring R.
    ///
    /// The estimate is an EWMA of the squared residual with the known BLE variance
    /// subtracted (residual² ≈ R_visual + R_ble), normalised by the confidence-derived
    /// noiseScale so it estimates the base std rather than re-counting the per-frame
    /// confidence shape that is applied separately at the call site.
    ///
    /// It self-calibrates in both directions: as the model improves the residual
    /// shrinks and R follows it down, restoring filtering instead of pass-through.
    /// </summary>
    private void LearnVisualHingeNoise(float visualAngleDeg, float noiseScale,
        float captureTimestamp)
    {
        if (!adaptVisualHingeNoise) return;
        if (RoutingMode == HingeRoutingMode.CalibrationFit
            || RoutingMode == HingeRoutingMode.SoloVerify) return;

        float truthTime = captureTimestamp > 0f
            ? captureTimestamp + visionBleLatencyOffsetSec
            : Time.realtimeSinceStartup;
        if (!TryInterpolateAdaptiveBle(truthTime, out float bleTruth)) return;
        if (Time.realtimeSinceStartup - truthTime > BleTruthFreshnessSec) return;

        float residual = visualAngleDeg - bleTruth;
        float scale = Mathf.Max(noiseScale, 0.1f);
        float normalisedResidualVar = (residual * residual) / (scale * scale);

        // Debias by the BLE measurement's own variance so a perfect vision model
        // converges toward 0 rather than toward the sensor's noise floor.
        normalisedResidualVar = Mathf.Max(0f, normalisedResidualVar - bleNoiseStd * bleNoiseStd);

        _adaptiveHingeNoiseVar = _adaptiveHingeNoiseSamples == 0
            ? normalisedResidualVar
            : Mathf.Lerp(_adaptiveHingeNoiseVar, normalisedResidualVar, AdaptiveHingeNoiseAlpha);
        _adaptiveHingeNoiseSamples++;

        _adaptiveHingeNoiseStd = Mathf.Clamp(
            Mathf.Sqrt(_adaptiveHingeNoiseVar),
            minAdaptiveHingeNoiseStd,
            maxAdaptiveHingeNoiseStd);

        if (_adaptiveHingeNoiseSamples % 60 == 1)
        {
            Debug.Log($"[KalmanPoseFusion] adaptive visual hinge R: std={_adaptiveHingeNoiseStd:F2}° " +
                $"(nominal {visualHingeNoiseStd:F2}°) from n={_adaptiveHingeNoiseSamples} BLE residuals, " +
                $"latest residual={residual:F1}°");
        }
    }

    private bool TryInterpolateAdaptiveBle(float timestamp, out float angleDeg)
    {
        angleDeg = 0f;
        if (_adaptiveBleCount < 2) return false;
        for (int logical = 1; logical < _adaptiveBleCount; logical++)
        {
            int right = (_adaptiveBleHead + logical) % AdaptiveBleBufferCapacity;
            int left = (_adaptiveBleHead + logical - 1) % AdaptiveBleBufferCapacity;
            float t0 = _adaptiveBleTimes[left];
            float t1 = _adaptiveBleTimes[right];
            if (timestamp < t0 || timestamp > t1 || t1 <= t0) continue;
            float u = (timestamp - t0) / (t1 - t0);
            angleDeg = Mathf.LerpUnclamped(_adaptiveBleAngles[left], _adaptiveBleAngles[right], u);
            return t1 - t0 <= 0.05f;
        }
        return false;
    }

    /// <summary>
    /// Receives pose/hinge offsets from the full visual solver (SparsePoseSolver
    /// or SplatPoseOptimizer).  Kept for backward compatibility; the forearm-only
    /// path uses OnHingeAngleEstimated instead.
    /// </summary>
    private void OnVisualTrackingUpdate(Vector3 transOffset, Quaternion rotOffset,
        float hingeOffset, float conf)
    {
        currentConfidence = conf;
        hasVisualLock = conf >= minVisualConfidence;

        if (!hasVisualLock || !_ekf.IsInitialised) return;

        // ── Convert quaternion offset to angle-axis (degrees) ──
        // rotOffset is a small rotation relative to the prior.
        // Extract as angle-axis for the δθ innovation.
        Vector3 deltaThetaDeg;
        rotOffset.ToAngleAxis(out float angleDeg, out Vector3 axis);
        if (angleDeg > 180f) angleDeg -= 360f; // map to [-180, 180]
        deltaThetaDeg = axis.normalized * angleDeg;

        // ── Measurement noise from confidence ─────────────────
        float noiseScale = 1f + (1f - conf) * (visualNoiseMaxMultiplier - 1f);

        float basePosNoiseVar = visualPosNoiseStd * visualPosNoiseStd * noiseScale * noiseScale;
        float baseRotNoiseVar = visualRotNoiseStd * visualRotNoiseStd * noiseScale * noiseScale;
        float hingeNoiseVar   = visualHingeNoiseStd * visualHingeNoiseStd * noiseScale * noiseScale;

        // ── Update base (position + δθ) ──────────────────────
        _ekf.UpdateVisualBase(
            transOffset,
            deltaThetaDeg,
            new float[] { basePosNoiseVar, basePosNoiseVar, basePosNoiseVar },
            new float[] { baseRotNoiseVar, baseRotNoiseVar, baseRotNoiseVar });

        // ── Update hinge (suppressed while BLE is authoritative) ──
        if (!IsBleAuthoritative)
        {
            float predictedHinge = _ekf.HingeAngle;
            float hingeInnov = hingeOffset; // offset = measurement - prediction
            _ekf.UpdateVisualHinge(predictedHinge + hingeInnov, Mathf.Sqrt(hingeNoiseVar));
        }

        ekfUpdateCount++;
    }

    // ── Main Loop ───────────────────────────────────────────────

    /// <summary>
    /// WI-6: Handle focus-loss events (headset removed, app backgrounded).
    /// Pauses tracking and re-seeds the EKF on regain to prevent covariance blowups.
    ///
    /// Focus events during the first FocusStartupGracePeriod seconds and lost/regained
    /// pairs shorter than FocusDebounceThreshold are ignored to prevent Quest startup
    /// churn from repeatedly resetting the EKF.
    /// </summary>
    private void OnApplicationFocus(bool hasFocus)
    {
        // Ignore focus events during the startup grace period
        if (Time.time < FocusStartupGracePeriod)
            return;

        if (!hasFocus && !_wasUnfocused)
        {
            RoutingMode = HingeRoutingMode.BleAuthoritative;
            _wasUnfocused = true;
            _focusLostTime = Time.time;
            Debug.LogWarning($"[KalmanPoseFusion] Focus lost at t={_focusLostTime:F1}s — pausing tracking.");
            _ekf.Reset(); // force re-seed on regain

            // Stop camera frames entirely: while unfocused the passthrough
            // camera pose goes stale/garbage, and frames processed during that
            // window produce confident-but-wrong detections that poison the
            // pivot triangulator and pollute the real-capture training set
            // (observed on-device: projected bbox at (-42811,-119938)).
            CameraFrameProvider cfp = FindFirstObjectByType<CameraFrameProvider>();
            if (cfp != null)
            {
                _cfpEnabledBeforeFocusLoss = cfp.enabled;
                cfp.enabled = false;
            }
        }
        else if (hasFocus && _wasUnfocused)
        {
            float gap = Time.time - _focusLostTime;
            _wasUnfocused = false;

            // Restore camera frames regardless of debounce — they were stopped at loss
            CameraFrameProvider cfpRegain = FindFirstObjectByType<CameraFrameProvider>();
            if (cfpRegain != null && _cfpEnabledBeforeFocusLoss)
                cfpRegain.enabled = true;

            if (gap < FocusDebounceThreshold)
            {
                Debug.Log($"[KalmanPoseFusion] Focus regained after {gap:F2}s — ignoring short bounce.");
                return;
            }

            _consecutiveLowConfFrames = 0;
            Debug.Log($"[KalmanPoseFusion] Focus regained after {gap:F1}s — will re-seed EKF from anchor.");
        }
    }

    private void LateUpdate()
    {
        // Keyboard shortcut
        var kb = Keyboard.current;
        if (kb != null && kb.pKey.wasPressedThisFrame)
            ToggleVisionTracking();

        float dt = Mathf.Max(Time.deltaTime, 0.0001f);
        float now = Time.time;

        // WI-6(1): Pause tracking updates when unfocused (headset off / app backgrounded).
        // The EKF was Reset()'d in OnApplicationFocus, so Predict/Update would be no-ops,
        // but we still need to feed priors for the overlay and anchor lock.
        if (_wasUnfocused)
        {
            // Hold last known pose while unfocused
            if (anchorTracker != null && anchorTracker.IsPoseValid)
            {
                fusedPosition    = anchorTracker.TargetPosition;
                fusedRotation    = anchorTracker.TargetRotation;
                // hinge angle: keep last known value (fusedHingeAngle unchanged)
                fusedHingeVelocity = 0f;
            }
            if (robotBaseTransform != null)
                robotBaseTransform.SetPositionAndRotation(fusedPosition, fusedRotation);
            OnFusedPoseUpdated?.Invoke(fusedPosition, fusedRotation, fusedHingeAngle);
            return;
        }

        // ── 1. Get anchor pose ───────────────────────────────────
        Vector3 rawAnchorPos;
        Quaternion rawAnchorRot;

        if (anchorTracker != null && anchorTracker.IsPoseValid)
        {
            rawAnchorPos = anchorTracker.TargetPosition;
            rawAnchorRot = anchorTracker.TargetRotation;
            // Physical-arm pose, without the avatar's display offsets.
            _rawAnchorPos = anchorTracker.RawAnchorPosition;
            _rawAnchorRot = anchorTracker.RawAnchorRotation;
            _anchorPoseTrusted = true;
        }
        else if (_anchorSmoothInit)
        {
            // Coasting on the last known pose keeps the avatar placed, but this
            // pose is NOT evidence about where the physical arm is — it can be
            // minutes stale (or a pre-calibration default). Downstream geometry
            // must be told, or it silently solves against a fictional arm.
            rawAnchorPos = _smoothAnchorPos;
            rawAnchorRot = _smoothAnchorRot;
            _anchorPoseTrusted = false;
        }
        else
        {
            return; // no anchor
        }

        // Anchor EMA smoothing
        if (!_anchorSmoothInit)
        {
            _smoothAnchorPos = rawAnchorPos;
            _smoothAnchorRot = rawAnchorRot;
            _anchorSmoothInit = true;
        }
        else
        {
            float anchorAlpha = 1f - Mathf.Exp(-dt / 0.04f);
            _smoothAnchorPos = Vector3.Lerp(_smoothAnchorPos, rawAnchorPos, anchorAlpha);
            _smoothAnchorRot = Quaternion.Slerp(_smoothAnchorRot, rawAnchorRot, anchorAlpha);
        }

        // ── 2. Vision tracking off: lock to anchor ───────────────
        // The base still follows the anchor so the splat stays placed; only the EKF
        // stops. BLE tracking, if it is on, drives the hinge directly from the sensor
        // in TelemetrySplatAvatarController and does not need anything from here.
        if (!_visionTrackingEnabled)
        {
            fusedPosition    = _smoothAnchorPos;
            fusedRotation    = _smoothAnchorRot;
            fusedHingeAngle  = 0f;
            fusedHingeVelocity = 0f;

            if (robotBaseTransform != null)
                robotBaseTransform.SetPositionAndRotation(fusedPosition, fusedRotation);

            OnFusedPoseUpdated?.Invoke(fusedPosition, fusedRotation, fusedHingeAngle);
            _ekf.Reset();
            return;
        }

        // ── 3. Initialise EKF (anchor → q_ref, δθ=0) ─────────────
        if (!_ekf.IsInitialised)
        {
            _ekf.Initialize(
                _smoothAnchorPos,
                _smoothAnchorRot,
                // Seed with the last fused hinge angle so a focus-loss re-seed
                // doesn't snap the arm to 0° (visual updates are sparse, so the
                // snap used to persist for a long time). 0 on first init.
                fusedHingeAngle,
                initPosStd,
                initRotStdDeg,
                initHingeStdDeg,
                initHingeRateStd);
        }

        // ── 4. EKF Predict ───────────────────────────────────────
        _ekf.Predict(dt, sigmaPosWalk, sigmaRotWalkDeg, sigmaHingeAccelDeg);

        // ── 5. BLE measurement update ────────────────────────────
        // IsStreaming, not ConnectionState: with BLE tracking stopped the link may stay
        // connected, but the sensor must not reach the EKF or the labels.
        bleActive = HM10BluetoothManager.Instance != null
                 && HM10BluetoothManager.Instance.IsStreaming;
        if (!bleActive)
            _bleReceived = false;   // never fuse a packet left over from before the stop
        if (!bleActive && RoutingMode == HingeRoutingMode.SoloVerify)
            RoutingMode = HingeRoutingMode.BleAuthoritative;

        if (bleActive && _bleReceived)
        {
            // Sensor → model-space calibration. This is the SINGLE place the raw BLE
            // angle is converted (× angleMultiplier + angleOffset); everything
            // downstream (EKF hinge, fused angle, label ground truth) is model space.
            BleMappingParams mapping = BleAngleMapping.FromController(telemetryController);
            BleAngleMapping.ToModelSpace(_rawBluetoothAngle, in mapping,
                out float rawAngleUnclamped, out float rawAngle);

            if (RoutingMode != HingeRoutingMode.SoloVerify
                && RoutingMode != HingeRoutingMode.VisionOnly)
                _ekf.UpdateBLE(rawAngle, bleNoiseStd);

            // BLE angle doubles as ground truth for on-device auto-labeling of
            // real capture frames (kinematic keypoints from anchor pose + angle).
            // Both are recorded: the calibrated angle is the label, the true raw reading
            // lets a bad BLE calibration be re-derived offline rather than voiding the session.
            if (forearmDetector != null)
                forearmDetector.SetLabelingGroundTruth(
                    rawAngle, _rawBluetoothAngle, _lastBleRealtimeTimestamp);

            _bleReceived = false;
            _lastBleAngle = rawAngle;
        }
        else if (!bleActive && telemetryController != null && telemetryController.simulateInEditor)
        {
#if UNITY_EDITOR
            // Simulated BLE: use slider as measurement (Editor only — on device,
            // the hinge must be driven by visual tracking only when BLE is absent).
            // simulatedAngle is already model space (slider spans the min/max limits),
            // so no sensor→model calibration is applied here — see step 5 above.
            float simAngle = Mathf.Clamp(
                telemetryController.simulatedAngle,
                telemetryController.minAngleLimit, telemetryController.maxAngleLimit);

            _ekf.UpdateBLE(simAngle, bleNoiseStd);

            if (forearmDetector != null)
                forearmDetector.SetLabelingGroundTruth(simAngle);

            // Simulated BLE is still ground truth for the adaptive-R estimator, so the
            // learning path is exercisable in the Editor and not only on device.
            _lastBleAngle = simAngle;
            _lastBleTimestamp = Time.time;
#else
            // Device without BLE: leave hinge free to be driven by visual tracking.
            // The EKF constant-velocity process model will propagate the current state
            // until a visual hinge update arrives.
#endif
        }

        // ── 6. Feed priors to visual optimiser ───────────────────
        // The solver perturbs around the EKF's predicted state.
        Vector3    priorPos   = _ekf.Position;
        Quaternion priorRot   = _ekf.Rotation;
        float      priorHinge = _ekf.HingeAngle;

        // Clamp hinge prior
        if (telemetryController != null)
            priorHinge = Mathf.Clamp(priorHinge, telemetryController.minAngleLimit, telemetryController.maxAngleLimit);

        if (poseOptimizer != null)
            poseOptimizer.SetPriors(priorPos, priorRot, priorHinge);

        if (sparsePoseSolver != null)
            sparsePoseSolver.SetPriors(priorPos, priorRot, priorHinge);

        if (keypointDetector != null)
            keypointDetector.SetPriorPose(priorPos, priorRot, priorHinge);

        // The forearm detector and estimator keypoints are expressed in
        // poseOptimizer.baseTransform
        // (GaussianSplatArm) space, NOT RobotBase-root space.  The geometry child
        // has a non-identity hierarchy transform in the runtime scene (0.422 m
        // translation, 180° X rotation, 0.2 scale).  Passing the raw RobotBase
        // pose directly therefore displaced the predicted elbow by > 0.20 m and
        // rejected every otherwise-correct hinge ray (rayStreak=0,
        // triPivot=WAITING throughout the 2026-08-10 capture).
        //
        // Compose that fixed root→geometry transform onto the PHYSICAL (raw)
        // anchor pose.  This deliberately excludes display calibration offsets,
        // while still putting the estimator in the exact frame its keypoints use.
        if (!_geometryWiringLogged)
        {
            // Deferred out of Start(): SplatArmOffsetController applies its PlayerPrefs
            // offsets in its own Start(), so the live-vs-clean delta is only meaningful
            // once every Start() has run.
            _geometryWiringLogged = true;
            LogGeometryBaseWiring();
        }

        bool geometryPoseResolved = TryGetPhysicalGeometryBasePose(
            out Vector3 geometryPos, out Quaternion geometryRot);
        bool geometryPoseTrusted = _anchorPoseTrusted && geometryPoseResolved;

        if (forearmDetector != null)
        {
            if (geometryPoseTrusted)
                forearmDetector.SetPriorPose(geometryPos, geometryRot, priorHinge);
            else
                forearmDetector.InvalidatePriorPose();
        }

        if (hingeEstimator != null)
            hingeEstimator.SetBasePose(
                geometryPos, geometryRot, geometryPoseTrusted);

        // ── 7. Anchor-locked base pose ───────────────────────────
        // With forearm-only tracking, the base pose is trusted from spatial anchors.
        // Only hinge angle is updated by visual/EKF — base position/rotation stay anchored.
        _ekf.ClampPositionToAnchor(_smoothAnchorPos, maxTrackingRadius);
        _ekf.ClampRotationToAnchor(_smoothAnchorRot, maxRotationDriftDeg);

        // Clamp EKF hinge to the telemetry controller's physical limits
        if (telemetryController != null)
            _ekf.ClampHinge(telemetryController.minAngleLimit, telemetryController.maxAngleLimit);

        // WI-2(3): Slow leak q_ref toward anchor when visual confidence is low.
        // Uses a rotation-only slerp that preserves the hinge state and covariance,
        // replacing the destructive Reset()+Initialize() that wiped filter memory.
        if (!hasVisualLock || currentConfidence < 0.15f)
        {
            _consecutiveLowConfFrames++;
            if (_consecutiveLowConfFrames >= MinConsecutiveLowConf)
            {
                const float leakRate = 0.02f;
                _ekf.LeakRotationTowardAnchor(_smoothAnchorRot, leakRate);
            }
        }
        else
        {
            _consecutiveLowConfFrames = 0;
        }

        // ── 8. Extract fused pose ────────────────────────────────
        fusedPosition     = _ekf.Position;
        fusedRotation     = _ekf.Rotation;
        fusedHingeAngle   = _ekf.HingeAngle;
        fusedHingeVelocity = _ekf.HingeVelocity;

        // ── 9. Apply to transform ────────────────────────────────
        if (robotBaseTransform != null)
            robotBaseTransform.SetPositionAndRotation(fusedPosition, fusedRotation);

        OnFusedPoseUpdated?.Invoke(fusedPosition, fusedRotation, fusedHingeAngle);

        // ── 10. Diagnostics ──────────────────────────────────────
        _diagFrame++;
        posCovDiag   = _ekf.GetCovariance(0, 0);
        hingeCovDiag = _ekf.GetCovariance(6, 6);

        if (_diagFrame <= 3 || _diagFrame % 60 == 0)
        {
            Vector3 euler = fusedRotation.eulerAngles;
            Debug.Log($"[KalmanPoseFusion] #{_diagFrame} " +
                $"pos=({fusedPosition.x:F2},{fusedPosition.y:F2},{fusedPosition.z:F2}) " +
                $"rot=({euler.x:F1},{euler.y:F1},{euler.z:F1}) " +
                $"hinge={fusedHingeAngle:F1}° φ̇={fusedHingeVelocity:F1}°/s " +
                $"ble={bleActive} visLock={hasVisualLock} conf={currentConfidence:F2} " +
                $"cov: pos={posCovDiag:F6} hinge={hingeCovDiag:F3} " +
                $"updates={ekfUpdateCount} rejects={ekfRejectCount} " +
                $"gated={ekfGatedCount}(maxConf={maxGatedConf:F3}) bleSkip={ekfBleSkipCount} " +
                $"noFilter={ekfNoFilterCount} nonFinite={ekfNonFiniteCount}");
        }
    }


    /// <summary>
    /// Converts the raw physical RobotBase pose into the world pose of the child
    /// transform whose local frame owns the detector/solver keypoints.
    ///
    /// Walks the parent chain link by link rather than using
    /// <c>robotBase.worldToLocalMatrix * geometryBase.localToWorldMatrix</c>, because
    /// that product reads the transforms LIVE — including whatever a display-offset
    /// component has written into them. GaussianSplatArm (the geometry base in the
    /// current scene) carries SplatArmOffsetController, which writes the operator's
    /// PlayerPrefs pos/rot/scale calibration straight into its local TRS. Inheriting
    /// those offsets violates HingeAngleEstimator.SetBasePose's contract ("must include
    /// the RobotBase→geometry hierarchy transform but not avatar display calibration
    /// offsets") and shifts the whole reprojection frame, which is what produced
    /// hundreds-of-pixels residuals and off-screen arc-crop bboxes.
    /// </summary>
    public bool TryGetPhysicalGeometryBasePose(
        out Vector3 position, out Quaternion rotation)
    {
        position = _rawAnchorPos;
        rotation = _rawAnchorRot;

        Transform geometryBase = poseOptimizer != null ? poseOptimizer.baseTransform : null;
        if (robotBaseTransform == null || geometryBase == null
            || !geometryBase.IsChildOf(robotBaseTransform))
        {
            return false;
        }

        Matrix4x4 rootToGeometry = ComposeCleanRootToGeometry(geometryBase);
        Matrix4x4 physicalRootToWorld = Matrix4x4.TRS(
            _rawAnchorPos, _rawAnchorRot, robotBaseTransform.lossyScale);
        Matrix4x4 physicalGeometryToWorld = physicalRootToWorld * rootToGeometry;

        position = physicalGeometryToWorld.GetPosition();
        rotation = physicalGeometryToWorld.rotation;
        return true;
    }

    /// <summary>
    /// RobotBase→geometryBase as a product of per-link local matrices, substituting the
    /// pre-offset frame on any link that carries a display-offset component. Equals the
    /// naive matrix product exactly when every offset is zero.
    /// </summary>
    private Matrix4x4 ComposeCleanRootToGeometry(Transform geometryBase)
    {
        Matrix4x4 accum = Matrix4x4.identity;
        for (Transform t = geometryBase; t != null && t != robotBaseTransform; t = t.parent)
        {
            var offsets = t.GetComponent<SplatArmOffsetController>();
            Matrix4x4 local = offsets != null
                ? offsets.CleanLocalMatrix
                : Matrix4x4.TRS(t.localPosition, t.localRotation, t.localScale);
            accum = local * accum;
        }
        return accum;
    }

    /// <summary>
    /// One-shot report of the geometry-base wiring, plus a warning when a display-offset
    /// component sits on the physical-geometry chain. Absent this, a contaminated base
    /// pose is invisible in a device log.
    /// </summary>
    private void LogGeometryBaseWiring()
    {
        Transform geometryBase = poseOptimizer != null ? poseOptimizer.baseTransform : null;
        if (robotBaseTransform == null || geometryBase == null)
        {
            Debug.LogWarning("[KalmanPoseFusion] Geometry base unresolved: " +
                $"robotBaseTransform={(robotBaseTransform != null ? robotBaseTransform.name : "NULL")} " +
                $"poseOptimizer.baseTransform={(geometryBase != null ? geometryBase.name : "NULL")}. " +
                "HingeAngleEstimator will never receive a trusted base pose.");
            return;
        }

        if (!geometryBase.IsChildOf(robotBaseTransform))
        {
            Debug.LogError($"[KalmanPoseFusion] '{geometryBase.name}' is not a child of " +
                $"'{robotBaseTransform.name}'; the physical geometry base cannot be composed.");
            return;
        }

        Matrix4x4 clean = ComposeCleanRootToGeometry(geometryBase);
        Matrix4x4 live = robotBaseTransform.worldToLocalMatrix * geometryBase.localToWorldMatrix;
        Debug.Log($"[KalmanPoseFusion] geometryBase='{geometryBase.name}' " +
            $"robotBase='{robotBaseTransform.name}' rootToGeometry(clean) " +
            $"pos={clean.GetPosition()} rotEuler={clean.rotation.eulerAngles} " +
            $"scale={clean.lossyScale}");

        for (Transform t = geometryBase; t != null && t != robotBaseTransform; t = t.parent)
        {
            if (t.GetComponent<SplatArmOffsetController>() == null) continue;
            Debug.LogWarning($"[KalmanPoseFusion] '{t.name}' carries SplatArmOffsetController " +
                "on the physical-geometry chain. Its display calibration offsets are being " +
                "excluded from the base pose (SetBasePose requires the hierarchy transform " +
                "WITHOUT display offsets). Live-vs-clean delta: " +
                $"pos={(live.GetPosition() - clean.GetPosition())} " +
                $"rot={Quaternion.Angle(live.rotation, clean.rotation):F2}° " +
                $"scale={(live.lossyScale - clean.lossyScale)}");
        }
    }
}
