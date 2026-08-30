using System;
using UnityEngine;
using Unity.InferenceEngine;

/// <summary>
/// Lightweight 2D detector for 3 forearm keypoints (tip + mid + hinge) using a
/// small Sentis CNN with arc-guided crop.
///
/// Replaces KeypointDetector2D for the forearm-only pipeline.
/// Subscribes to CameraFrameProvider.OnNewFrame, runs inference on a
/// 192x192 crop guided by the projected hinge arc, and emits raw
/// pixel detections via OnForearmDetected for HingeAngleEstimator.
///
/// Inference is dispatched with one Schedule() and collected asynchronously:
/// BeginDetect() schedules the GPU compute and issues ReadbackRequest(), then
/// Update() polls IsReadbackRequestDone() and completes via BuildDetection().
///
/// This is deliberately NOT the design reverted on 2026-07-12. That rewrite
/// used ScheduleIterable to spread the *compute* over many Update ticks, and
/// each tick cost at least one display-frame period, so total latency grew.
/// Here the compute stays a single Schedule() — only the readback wait is
/// deferred — so the cost is exactly one render frame (~14 ms), while the
/// ~70 ms blocking readback no longer stalls the main thread (that stall was
/// eating ~720 ms/s and capping the app near 16 FPS).
///
/// Channel layout: 0=forearm_tip, 1=forearm_mid, 2=elbow_hinge (static).
/// The hinge channel is a base-group keypoint (no rotation applied), enabling
/// the estimator to triangulate the true pivot from multi-frame detections
/// instead of relying on the 3DGS model placement.
///
/// A collinearity gate rejects frames where tip/mid/hinge are not approximately
/// collinear in the image, catching detection mistakes early.
///
/// One-time orientation debug: drag Forearm_Orientation Debug to scene
/// GameObjects → Forearm Keypoint Detector → Save Debug Frame saves the
/// preprocess RT to Application.persistentDataPath for V-flip verification.
/// </summary>
public class ForearmKeypointDetector : MonoBehaviour
{
    public event Action<ForearmDetection> OnForearmDetected;

    // ── Sentis ──────────────────────────────────────────────────

    [Header("Sentis")]
    [SerializeField] private ModelAsset modelAsset;
    [Tooltip("Optional: model_provenance.json (next to model.onnx, written by export_onnx.py / " +
             "fine_tune.py). Logged at model load so device sessions are traceable to the exact " +
             "checkpoint that produced the deployed ONNX.")]
    [SerializeField] private TextAsset modelProvenance;

    [Tooltip("Fail model init when the provenance declares an angle head the ONNX does " +
             "not actually export. Leave off so a bad asset degrades instead of bricking " +
             "the app; turn on once the deployed export is known good.")]
    [SerializeField] private bool requireAngleOutput = false;
    [Tooltip("GPU preprocessing shader (crop+resize+normalize).")]
    [SerializeField] private Shader preprocessShader;
    [Tooltip("Flip V during GPU preprocess (bottom-left RT vs top-left convention). " +
             "Empirically resolved on-device (2026-07-07): the Meta passthrough texture " +
             "needs NO V-flip to match the training PNG orientation the model was trained " +
             "on (confSum true=0.10 vs false=0.37 over 10 probe frames). Locked to false.")]
    [SerializeField] private bool flipPreprocessV = false;
    [Tooltip("Convert linear-space passthrough samples to sRGB before normalization. " +
             "MUST be ON for device passthrough in a Linear color-space project: the model " +
             "was trained on sRGB PNG pixels, and without this the input is ~12x too dark " +
             "(flat heatmaps). ForearmDetectorSelfTest runs with this OFF because its source " +
             "PNGs are already sRGB.")]
    [SerializeField] private bool linearToSrgbPreprocess = true;
    [SerializeField] private int modelInputSize = 192;
    [SerializeField] private int heatmapSize = 48;
    [Tooltip("Minimum peak confidence for a keypoint to be considered valid.")]
    [Range(0f, 1f)] [SerializeField] private float minPeakConfidence = 0.15f;
    [Tooltip("Normalization mean (RGB).")]
    [SerializeField] private Vector3 normalizationMean = new Vector3(0.45f, 0.45f, 0.45f);
    [SerializeField] private Vector3 normalizationStd = new Vector3(0.22f, 0.22f, 0.22f);

    // ── Arc-Guided Crop ────────────────────────────────────────

    [Header("Arc-Guided Crop")]
    [Tooltip("Hinge angle range that the crop should cover (degrees). Must match the real arm's " +
             "swing and the synthetic generator's hingeAngleRange so the arc-crop envelope matches training.")]
    [SerializeField] private Vector2 hingeRangeDeg = new Vector2(-140f, 0f);
    [Tooltip("Number of arc sample points for computing the crop bbox.")]
    [Range(4, 20)] [SerializeField] private int arcSamples = 10;
    [Tooltip("Padding factor around the arc bbox.")]
    [Range(1.1f, 2.5f)] [SerializeField] private float cropPadding = 2.0f;
    [Tooltip("Random offset jitter as fraction of crop size (for training robustness). Only active in editor.")]
    [Range(0f, 0.3f)] [SerializeField] private float cropJitterFraction;

    [Header("Full-View Recovery")]
    [Tooltip("After consecutive weak detections, scan overlapping square tiles that cover the entire camera frame. This preserves the model's square input geometry while allowing peripheral reacquisition.")]
    [SerializeField] private bool enableFullViewRecovery = true;
    [Tooltip("Number of weak detections before switching from the prior-guided crop to full-view scanning.")]
    [Range(1, 10)] [SerializeField] private int missesBeforeFullViewScan = 1;
    [Tooltip("Overlap between adjacent full-view scan tiles. 0.5 covers a 4:3 Quest frame with two strongly overlapping square tiles.")]
    [Range(0f, 0.9f)] [SerializeField] private float fullViewScanOverlap = 0.5f;
    [Tooltip("Successful detections to keep using a full-view tile after reacquiring the arm. " +
             "This gives the pose prior time to recover instead of immediately returning to a bad arc crop.")]
    [Range(1, 60)] [SerializeField] private int recoveryCropHoldDetections = 12;

    // ── Dependencies ────────────────────────────────────────────

    [Header("Dependencies")]
    [SerializeField] private CameraFrameProvider cameraProvider;
    [SerializeField] private SparsePoseSolver geometrySource;

    // ── Editor Simulation ──────────────────────────────────────

    [Header("Editor Simulation")]
    [SerializeField] private bool editorSimulate;
    [Range(0f, 5f)] [SerializeField] private float editorSimNoisePx = 1.0f;

    // ── Debug / Real-Data Capture ────────────────────────────────

    [Header("Debug")]
    [SerializeField] private bool saveDebugFrame;
    [Tooltip("Automatically save the first N preprocess frames after init to persistentDataPath " +
             "(0 = off; pull via adb pull). Each frame is de-normalized so the PNG is directly " +
             "comparable to training images.")]
    [SerializeField] private int autoSaveDebugFrames = 3;

    [Header("Real-Data Capture")]
    [Tooltip("When true, saves de-normalized 192×192 preprocess crops every completed detection " +
             "cycle (~0.27-0.3 s on-device) to persistentDataPath for labeling and fine-tuning. " +
             "Pull with adb pull.")]
    [SerializeField] private bool captureRealFrames;
    [Tooltip("Minimum interval between captured frames (seconds). Set well below the detector's " +
             "own inference cycle time (~0.27-0.3s on-device) so this never gates capture rate — " +
             "the detector cycle itself becomes the real throttle, which is the fastest this can go " +
             "without touching inference (see the reverted-async note above the class).")]
    [SerializeField] private float captureRealInterval = 0.1f;

    [Header("Full-Frame Capture")]
    [Tooltip("Save the FULL passthrough frame (1280x960) instead of only the 192px crop. " +
             "The crop the model saw is recorded in the label, so any future crop policy can " +
             "be applied offline. Without this the dataset is permanently baked to whatever " +
             "framing the detector chose at capture time — which is how the previous set ended " +
             "up cropped onto furniture.")]
    [SerializeField] private bool captureFullFrames = true;

    [Tooltip("Also write the 192px crop the model actually consumed. Off by default: it is " +
             "reproducible offline from the full frame plus crop_rect. Useful for A/B checking " +
             "the offline re-crop against what the device really fed the model.")]
    [SerializeField] private bool captureAlsoSaveCrop;

    [Tooltip("JPEG quality for full frames. Artifacts are invisible after the 6.6x downscale " +
             "to 192px; PNG at this rate would be ~29 GB/hour and is not viable.")]
    [Range(70, 100)] [SerializeField] private int captureJpegQuality = 92;

    [Tooltip("Minimum interval between full-frame captures (seconds). 0.1 = 10 Hz, matching " +
             "the camera's own rate.")]
    [SerializeField] private float captureFullFrameInterval = 0.1f;

    [Tooltip("Hard byte cap for one session. At 10 Hz this writes ~2.5-3.5 GB/hour, so without " +
             "a cap an unattended session fills the headset.")]
    [SerializeField] private long captureMaxBytes = 12L * 1024 * 1024 * 1024;

    [Tooltip("Frames that may be in flight to the encoder. Beyond this, frames are dropped and " +
             "counted rather than backing up in memory.")]
    [Range(1, 16)] [SerializeField] private int captureEncodeQueueDepth = 6;

    [Tooltip("Flip rows when encoding. AsyncGPUReadback delivers bottom-up rows while JPEG " +
             "expects top-down. VERIFY against the first QA overlays: if markers appear " +
             "mirrored vertically, this is the toggle.")]
    [SerializeField] private bool captureFlipVertically = true;

    [Tooltip("Write QA overlay images showing the label keypoints, arm skeleton, crop rect and " +
             "hinge angle burned into the frame. This is how a misaligned session is caught in " +
             "the first minute rather than after thousands of frames.")]
    [SerializeField] private bool exportRealQaOverlay = true;

    [Tooltip("Write a QA overlay every Nth captured frame. 10 at 10 Hz gives one per second.")]
    [Range(1, 200)] [SerializeField] private int qaEveryNthFrame = 10;

    // ── Private state ───────────────────────────────────────────

    private Worker worker;
    private bool isInitialized;
    private Material preprocessMat;
    private RenderTexture preprocessRT;
    private bool gpuPreprocess;
    private int diagFrame;

    // World pose of the geometry transform whose local frame owns the keypoints.
    // This is not necessarily the RobotBase root pose: in the runtime scene the
    // GaussianSplatArm geometry is an offset, rotated and scaled child.
    private Vector3 priorWorldPos;
    private Quaternion priorWorldRot;
    private float priorHingeAngle;
    private bool priorsValid;

    // Arc-crop fallback state
    private RectInt? lastValidCrop;
    private int lastValidCropFrame;
    private const int LastValidCropMaxAge = 20;   // ~2 s at 10fps
    private int cropFallbackCount;

    private int consecutiveDetectionMisses;
    private int fullViewScanIndex;
    private bool pendingFullViewScan;
    private bool pendingRecoveryCrop;
    private RectInt? recoveryCrop;
    private int recoveryCropDetectionsRemaining;
    private float lastRecoveryLogTime = float.NegativeInfinity;
    private bool lastCropWasFallback;

    // ── Crop-path diagnostics ───────────────────────────────────
    // The projected arc bbox used to be recorded only on the fallback branch, and
    // logged only on the 1st and every 30th fallback — so a 90 s session produced a
    // single bbox measurement. Record it on every path instead: whether the arc crop
    // is usable is what decides if ArcCropValid can ever be set, and ArcCropValid
    // gates the direct model-angle path entirely.
    private Vector2 _lastArcBboxMin;
    private Vector2 _lastArcBboxMax;
    private Vector2 _lastArcVisible;
    private string _lastCropSource = "none";
    private int _arcCropCount;
    private int _recoveryCropCount;
    private int _fullViewScanCount;

    /// <summary>Arc bbox for logs. When no arc sample projected in front of the camera the
    /// min/max accumulators keep their float.MaxValue/MinValue seeds, which printed as
    /// 3.4e38 and read like a wild projection rather than "no samples".</summary>
    private string ArcBboxText()
    {
        if (_lastArcBboxMin.x > 1e30f || _lastArcBboxMax.x < -1e30f) return "none";
        return $"({_lastArcBboxMin.x:F0},{_lastArcBboxMin.y:F0})-({_lastArcBboxMax.x:F0},{_lastArcBboxMax.y:F0})";
    }

    // BLE-supervised auto-labeling ground truth (fed by KalmanPoseFusion)
    private float labelHingeAngleDeg;
    private float labelHingeAngleRaw;
    // Realtime clock, matching CameraFrameData.Timestamp. Keeping both on the same
    // clock lets each label record the sensor-to-camera-frame age instead of the age
    // at whichever later point the capture code happened to run.
    private float labelHingeTimestamp = float.NegativeInfinity;
    private const float LabelHingeMaxAge = 0.3f; // seconds — BLE arrives at ~20 Hz

    /// <summary>
    /// Immutable state shared by a real frame's JSON label and QA overlay. The GPU
    /// readback finishes later, so neither path may consult mutable tracking fields.
    /// </summary>
    private struct RealCaptureSnapshot
    {
        public float HingeAngleDeg;
        public float HingeAngleRaw;
        public float HingeAgeSeconds;
        public bool HingeFresh;
        public bool AlignmentConfirmed;
        public bool PriorsValid;
        public bool CropWasFallback;
        public Vector3 BasePosition;
        public Quaternion BaseRotation;
        public Vector3 ForearmRotationOffset;
        public Quaternion ForearmRotationOffsetDelta;
        public FrameTrust Trust;

        public bool CanAutoLabel => AlignmentConfirmed && PriorsValid && HingeFresh;
    }

    // Autosave debug frame counter
    private int autoSaveCount;

    // Real-data capture state
    private float lastRealCaptureTime;
    private int realCaptureCount;
    private int realLabeledCount;
    private string realCaptureDir;
    // Reused readback target for CaptureFrameForLabeling (see there).
    private Texture2D captureTex;
    private TelemetrySplatAvatarController captureTelemetry;
    private Transform captureForearmTransform;
    private Transform captureGeometryBaseTransform;
    private KalmanPoseFusion capturePoseFusion;

    // Full-frame capture state
    private string fullFrameDir;
    private float lastFullFrameCaptureTime;
    private int fullFrameCount;
    private int fullFrameLabeledCount;
    private int fullFrameInFlight;
    private Tracking.FullFrameCaptureWriter fullFrameWriter;
    private bool sessionManifestWritten;

    // ── Async inference pipeline ────────────────────────────────
    // Inference is dispatched on the camera frame that requests it and the
    // heatmap is collected on a later render frame, so the main thread never
    // blocks on the ~70 ms GPU readback. At most one is in flight.
    private bool _inferPending;
    private const string HeatmapOutputName = "heatmaps";
    private const string AngleOutputName = "angle_degrees";
    private const string KeypointsNormOutputName = "keypoints_norm";

    private Tensor<float> _pendingHeatmapOutput; // worker-owned; never disposed here
    private Tensor<float> _pendingAngleOutput;   // worker-owned; never disposed here
    private Tensor<float> _pendingKpNormOutput; // worker-owned; never disposed here
    private bool _modelHasAngleOutput;
    private float[] _kpNormScratch;
    private bool _modelHasKpNormOutput;
    // Non-null whenever the direct model-angle path is unavailable, and why. Surfaced
    // in every throttled detection log so the state is visible per frame, not only in
    // a single startup warning that scrolls away.
    private string _angleUnavailableReason;
    private string _heatmapOutputName = HeatmapOutputName;
    private CameraFrameData _pendingFrame;
    private RectInt _pendingCrop;
    private FrameTrust _pendingTrust;
    private bool _pendingFlip;
    private float _pendingStartTime;
    // Newest camera frame that arrived while an inference was in flight.
    private CameraFrameData _latestFrame;
    private bool _hasLatestFrame;

    [Header("Real-Capture Progress")]
    [Tooltip("Target number of auto-labeled real captures for this session — shown in the on-device debug HUD " +
             "so you can stop capturing when the goal is reached. 0 = no goal shown.")]
    [SerializeField] private int captureGoal = 10000;

    /// <summary>Total real frames saved this session (labeled + unlabeled images).</summary>
    public int RealCaptureCount => realCaptureCount;
    /// <summary>Auto-labeled real frames saved this session (the ones usable for fine-tune).</summary>
    public int RealLabeledCount => realLabeledCount;
    /// <summary>Target labeled-capture count shown in the HUD (0 = none).</summary>
    public int CaptureGoal => captureGoal;

    /// <summary>Runtime on/off for real-data capture. Capture does a GPU readback plus a
    /// PNG encode and disk write every <see cref="captureRealInterval"/> seconds, so leaving
    /// it on costs real frame time during normal tracking. Driven by the capture button on
    /// the CalibrationCanvas (see CaptureToggleUI); off by default.</summary>
    public bool CaptureEnabled
    {
        get => captureRealFrames;
        set
        {
            bool changed = captureRealFrames != value;
            captureRealFrames = value;
            // Start the next capture immediately rather than waiting out the interval
            // left over from the previous capturing session.
            if (value && changed)
            {
                lastRealCaptureTime = -captureRealInterval;
                lastFullFrameCaptureTime = -captureFullFrameInterval;
            }

            // Capture owns a camera use-case independent of vision tracking.
            // Turning capture off must not stop a camera still owned by vision.
            if (cameraProvider == null)
                cameraProvider = FindFirstObjectByType<CameraFrameProvider>();
            if (capturePoseFusion == null)
                capturePoseFusion = FindFirstObjectByType<KalmanPoseFusion>();
            if (cameraProvider != null)
                cameraProvider.enabled = value
                    || (capturePoseFusion != null && capturePoseFusion.IsVisionTracking);
        }
    }

    // Debug heatmap visualization state
    private Texture2D heatmapVisTex;
    private Color32[] heatmapVisPixels;
    private Texture2D cropDisplayTex;

    // Geometry config from SparsePoseSolver
    private Vector3 hingePivotLocal;
    private Vector3 hingeAxisLocal;
    private Vector3 baseScale;

    /// <summary>
    /// Live base scale. SparsePoseSolver now resolves this lazily (it can change once a
    /// display scale calibration is applied after Start), so re-read rather than trust the
    /// Start()-time snapshot — HingeAngleEstimator reads it live, and if the two disagree
    /// the arc crop and the reprojection solver disagree about how long the arm is.
    /// </summary>
    private Vector3 CurrentBaseScale
    {
        get
        {
            if (geometrySource == null) return baseScale;
            Vector3 live = geometrySource.PhysicalKeypointScale;
            if (live != Vector3.zero) baseScale = live;
            return baseScale;
        }
    }
    private Vector3 tipLocalPos;
    private Vector3 midLocalPos;
    private Vector3 elbowKpLocalPos; // the elbow_pivot KEYPOINT (what channel 2 detects)
    private bool geometryLoaded;

    // ── Public API ──────────────────────────────────────────────

    public bool IsRunning { get; private set; }

    /// <summary>The 192x192 preprocessed crop RT — the RAW model input, still in
    /// normalized tensor space (~[-2,2.5]). NOT directly displayable: binding this to a
    /// RawImage renders mostly-clipped/blown-out colors since UI shaders expect 0..1.
    /// Use <see cref="CropDisplayTexture"/> for a human-viewable de-normalized version.</summary>
    public RenderTexture PreprocessTexture => preprocessRT;

    /// <summary>De-normalized (pixel = normalized*std + mean) copy of the preprocess crop,
    /// safe to display directly. Only rebuilt when <see cref="VisualizeHeatmaps"/> is true.</summary>
    public Texture2D CropDisplayTexture => cropDisplayTex;

    /// <summary>When true, a colorized heatmap composite AND a de-normalized crop display
    /// texture are rebuilt every detection (R=hinge, G=tip, B=mid). Set by
    /// TrackingDebugVisualizer; off by default so the extra CPU texture upload costs
    /// nothing during normal tracking.</summary>
    public bool VisualizeHeatmaps { get; set; }

    /// <summary>Colorized heatmap composite (R=hinge, G=tip, B=mid). Null until
    /// VisualizeHeatmaps is enabled and a detection has run.</summary>
    public Texture2D HeatmapTexture => heatmapVisTex;

    /// <summary>Trust bitmask of the most recent completed detection (for the debug
    /// overlay and diagnostics).</summary>
    public FrameTrust LastTrust { get; private set; }

    public void SetPriorPose(Vector3 worldPos, Quaternion worldRot, float hingeAngle)
    {
        priorWorldPos = worldPos;
        priorWorldRot = worldRot;
        priorHingeAngle = hingeAngle;
        priorsValid = true;
    }

    /// <summary>
    /// Prevents the crop predictor, FK preview and auto-labeler from reusing a stale
    /// geometry pose while the physical anchor or geometry hierarchy is unresolved.
    /// </summary>
    public void InvalidatePriorPose()
    {
        priorsValid = false;
    }

    /// <summary>True once the anchor + forearm alignment has been visually confirmed this
    /// session. Set by <see cref="ForearmAlignmentVerifier"/>; captures taken before this
    /// are saved unlabeled, because FK labels derived from a bad alignment are confidently
    /// wrong rather than obviously wrong.</summary>
    public bool AlignmentConfirmed { get; set; }

    /// <summary>True when the geometry needed for forward kinematics has been loaded.</summary>
    public bool GeometryReady => geometryLoaded;

    /// <summary>
    /// Prior physical geometry-base pose the keypoints and labels are derived from.
    /// </summary>
    public bool TryGetPriorPose(out Vector3 pos, out Quaternion rot, out float hingeAngle)
    {
        pos = priorWorldPos;
        rot = priorWorldRot;
        hingeAngle = priorHingeAngle;
        return priorsValid;
    }

    /// <summary>
    /// The three label keypoints in world space at a given hinge angle.
    ///
    /// Single source of truth for the forward kinematics: the auto-labeler, the editor
    /// simulator and the on-device alignment verifier all call this, so what the operator
    /// visually confirms is exactly what gets written into the label files.
    ///
    /// Note that the hinge channel detects the elbow_pivot KEYPOINT — a base-group point
    /// with no hinge rotation — not the hinge rotation pivot, which lies ~0.39 local units
    /// away along the axis.
    /// </summary>
    public void GetKeypointsWorld(float hingeAngleDeg, out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld)
    {
        tipWorld = KeypointGeometry.ToWorld(
            new DetectorKeypoint3D { localPosition = tipLocalPos, group = KeypointGroup.Forearm },
            priorWorldPos, priorWorldRot, hingeAngleDeg,
            hingePivotLocal, hingeAxisLocal, CurrentBaseScale,
            captureTelemetry != null
                ? captureTelemetry.ForearmRotationOffsetDelta
                : Quaternion.identity);

        hingeWorld = priorWorldPos + priorWorldRot * Vector3.Scale(elbowKpLocalPos, CurrentBaseScale);

        // Must match SyntheticKeypointDataGenerator exactly: channel 1 is the
        // image-space/world-space midpoint between the static elbow channel and
        // the articulated tip. Rotating the zero-angle local midpoint is only
        // equivalent when elbowKpLocalPos == hingePivotLocal, which is not true
        // in the runtime scene and caused angle-dependent real-label drift.
        midWorld = (hingeWorld + tipWorld) * 0.5f;
    }

    /// <summary>Most recent BLE ground-truth angle and its age, for the verifier HUD.</summary>
    public bool TryGetLabelHinge(out float angleDeg, out float ageSeconds)
    {
        angleDeg = labelHingeAngleDeg;
        ageSeconds = Time.realtimeSinceStartup - labelHingeTimestamp;
        return ageSeconds <= LabelHingeMaxAge;
    }

    /// <summary>
    /// Ground-truth hinge angle for BLE-supervised auto-labeling of real captures.
    /// Updated from either KalmanPoseFusion or the BLE-only aligned-forearm capture path;
    /// captures taken while this is fresh (&lt;0.3 s) get kinematic keypoint labels
    /// projected from the current trusted physical geometry pose + this angle.
    /// </summary>
    /// <param name="hingeAngleDeg">Calibrated, model-space angle — what the label records.</param>
    /// <param name="rawSensorDeg">Uncalibrated sensor reading. Stored alongside so a bad BLE
    /// calibration can be re-derived offline instead of invalidating the session.</param>
    /// <param name="measurementTimestamp">Realtime timestamp captured when the sensor packet
    /// arrived. NaN falls back to the current realtime clock (used by Editor simulation).</param>
    public void SetLabelingGroundTruth(float hingeAngleDeg, float rawSensorDeg = float.NaN,
        float measurementTimestamp = float.NaN)
    {
        labelHingeAngleDeg = hingeAngleDeg;
        labelHingeAngleRaw = float.IsNaN(rawSensorDeg) ? hingeAngleDeg : rawSensorDeg;
        labelHingeTimestamp = float.IsNaN(measurementTimestamp)
            ? Time.realtimeSinceStartup
            : measurementTimestamp;
    }

    /// <summary>
    /// Rebuilds the FK base pose from the user-aligned forearm transform. The
    /// transform's world position is authoritative for the mechanical hinge pivot;
    /// SparsePoseSolver supplies the labeled elbow/tip geometry, and fresh BLE supplies
    /// the angle. The labeled elbow may intentionally be offset from the rotation pivot.
    /// This is the source used by the preview and real-capture labels when vision
    /// tracking is off.
    /// </summary>
    public bool RefreshKinematicPoseFromAlignedForearm()
    {
        // Vision mode owns detector priors through KalmanPoseFusion. Never overwrite
        // that working tracking path with the separate BLE capture pose.
        if (capturePoseFusion != null && capturePoseFusion.IsVisionTracking)
            return false;

        if (!geometryLoaded || captureTelemetry == null
            || !captureTelemetry.BleHingeDriveEnabled
            || !captureTelemetry.HasFreshBleData)
        {
            return false;
        }

        if (captureForearmTransform == null)
            captureForearmTransform = captureTelemetry.splatHingeTransform;
        if (captureForearmTransform == null)
            return false;

        if (captureGeometryBaseTransform == null)
            captureGeometryBaseTransform = captureForearmTransform.parent;
        if (captureGeometryBaseTransform == null)
            return false;

        float rawAngle = captureTelemetry.RawSensorAngle;
        BleMappingParams mapping = captureTelemetry.CurrentBleMapping;
        BleAngleMapping.ToModelSpace(rawAngle, in mapping,
            out float modelAngleUnclamped, out float modelAngle);

        Quaternion baseRotation = captureGeometryBaseTransform.rotation;
        Vector3 basePosition = captureForearmTransform.position
            - baseRotation * Vector3.Scale(hingePivotLocal, baseScale);

        SetPriorPose(basePosition, baseRotation, modelAngle);
        SetLabelingGroundTruth(modelAngle, rawAngle,
            captureTelemetry.LastBleRealtimeTimestamp);
        return true;
    }

    // ── Lifecycle ───────────────────────────────────────────────

    private void Start()
    {
        if (cameraProvider == null)
            cameraProvider = FindFirstObjectByType<CameraFrameProvider>();

        if (geometrySource == null)
            geometrySource = FindFirstObjectByType<SparsePoseSolver>();

        captureTelemetry = FindFirstObjectByType<TelemetrySplatAvatarController>();
        capturePoseFusion = FindFirstObjectByType<KalmanPoseFusion>();
        if (captureTelemetry != null)
            captureForearmTransform = captureTelemetry.splatHingeTransform;
        if (captureForearmTransform != null)
            captureGeometryBaseTransform = captureForearmTransform.parent;

        if (geometrySource != null && geometrySource.GetKeypoints() != null)
        {
            var kps = geometrySource.GetKeypoints();
            hingePivotLocal = geometrySource.HingeLocalPivot;
            hingeAxisLocal = geometrySource.HingeLocalAxis;
            baseScale = geometrySource.PhysicalKeypointScale;

            // Identify tip and pivot for deriving mid point
            foreach (var kp in kps)
            {
                if (kp.name.Contains("elbow_pivot"))
                    elbowKpLocalPos = kp.localPosition;
                if (kp.name.Contains("forearm_tip") || kp.name.Contains("forearm_end"))
                    tipLocalPos = kp.localPosition;
            }
            // Retained in the label metadata as the zero-angle midpoint. Runtime
            // mid projection is derived from the final hinge/tip world positions
            // to match SyntheticKeypointDataGenerator at every hinge angle.
            midLocalPos = (elbowKpLocalPos + tipLocalPos) * 0.5f;
            geometryLoaded = true;

            Debug.Log($"[ForearmKeypointDetector] Geometry loaded: pivot={elbowKpLocalPos}, tip={tipLocalPos}, mid={midLocalPos}, axis={hingeAxisLocal}");
        }

        if (modelAsset != null) InitializeModel();

        if (cameraProvider != null)
            cameraProvider.OnNewFrame += OnNewCameraFrame;

        IsRunning = true;

        // Init real-capture timer so first frame fires immediately
        lastRealCaptureTime = -captureRealInterval;

        Debug.Log($"[ForearmKeypointDetector] Ready (gpuPreprocess={gpuPreprocess}, input={modelInputSize}x{modelInputSize}).");
    }

    private void OnDestroy()
    {
        if (cameraProvider != null)
            cameraProvider.OnNewFrame -= OnNewCameraFrame;
        // Drop the in-flight readback reference before disposing the worker
        // that owns the tensor it points at.
        _inferPending = false;
        _pendingHeatmapOutput = null;
        _pendingAngleOutput = null;
        _pendingKpNormOutput = null;
        worker?.Dispose();
        if (preprocessRT != null) { preprocessRT.Release(); Destroy(preprocessRT); }
        if (preprocessMat != null) Destroy(preprocessMat);
        if (heatmapVisTex != null) Destroy(heatmapVisTex);
        if (cropDisplayTex != null) Destroy(cropDisplayTex);
        if (captureTex != null) Destroy(captureTex);

        // Drains the queue and joins the encode thread (bounded wait) so pending
        // frames still reach disk when a session ends.
        if (fullFrameWriter != null)
        {
            Debug.Log($"[ForearmKeypointDetector] Capture summary: {fullFrameWriter.Saved} frames, " +
                $"{fullFrameLabeledCount} labeled, {fullFrameWriter.Dropped} dropped, " +
                $"{fullFrameWriter.Failed} failed, " +
                $"{fullFrameWriter.BytesWritten / (1024f * 1024f):F0} MB");
            fullFrameWriter.Dispose();
            fullFrameWriter = null;
        }
    }

    // ── Full-frame capture stats (HUD) ──────────────────────────

    /// <summary>Full frames successfully written this session.</summary>
    public int FullFrameSavedCount => fullFrameWriter?.Saved ?? 0;
    /// <summary>Full frames carrying an auto-generated label.</summary>
    public int FullFrameLabeledCount => fullFrameLabeledCount;
    /// <summary>Frames dropped because the encoder could not keep up.</summary>
    public int FullFrameDroppedCount => fullFrameWriter?.Dropped ?? 0;
    /// <summary>Bytes written this session.</summary>
    public long FullFrameBytesWritten => fullFrameWriter?.BytesWritten ?? 0;
    /// <summary>True when the session byte cap stopped capture.</summary>
    public bool FullFrameBudgetExhausted => fullFrameWriter?.BudgetExhausted ?? false;
    /// <summary>True when full-frame capture is the active mode.</summary>
    public bool FullFrameCaptureEnabled => captureFullFrames;

    /// <summary>Why the model angle is unavailable, or null when it is available.</summary>
    public string AngleUnavailableReason => _angleUnavailableReason;

    /// <summary>True when the loaded graph actually exports an angle_degrees output.</summary>
    public bool ModelHasAngleOutput => _modelHasAngleOutput;
    public string ModelProvenanceJson => modelProvenance != null ? modelProvenance.text : string.Empty;
    public string CropPolicyFingerprintSource =>
        $"range={hingeRangeDeg.x:F4},{hingeRangeDeg.y:F4};samples={arcSamples};" +
        $"padding={cropPadding:F6};input={modelInputSize};floor={ArcCropHalfSideFloorFrac:F6}";

    /// <summary>
    /// Compares what the provenance file CLAIMS against what the loaded graph actually
    /// exports.
    ///
    /// On 2026-08-29 the shipped rawftmodel_provenance.json declared
    /// "predict_angle": true while rawftmodel.onnx exported only "heatmaps" — the
    /// fine-tune export path builds its model with predict_angle=False and the
    /// provenance writer echoes the training config rather than reading the graph back.
    /// The only runtime signal was one startup warning, so the device log for a 90 s
    /// session contained no evidence at all; the mismatch had to be found by grepping
    /// the .onnx. The sha256 in the provenance is honest, so hash checks pass too.
    /// </summary>
    private void CrossCheckProvenanceAgainstGraph(Model model)
    {
        _angleUnavailableReason = _modelHasAngleOutput ? null : "no angle_degrees output in ONNX";

        if (modelProvenance == null) return;

        string graphOutputs = string.Join(", ", model.outputs.ConvertAll(o => o.name));
        string text = modelProvenance.text;
        // Regex rather than a JSON parse: field names have varied across exporter
        // versions, and a malformed provenance must not break model init.
        bool claimsAngle = System.Text.RegularExpressions.Regex.IsMatch(
            text, @"""predict_angle""\s*:\s*true",
            System.Text.RegularExpressions.RegexOptions.IgnoreCase);

        if (claimsAngle && !_modelHasAngleOutput)
        {
            _angleUnavailableReason = "provenance/graph mismatch";
            Debug.LogError("[ForearmKeypointDetector] PROVENANCE/GRAPH MISMATCH. " +
                $"'{UnityEditorSafePath(modelProvenance)}' declares predict_angle=true, but the " +
                $"loaded model '{modelAsset.name}' exports only [{graphOutputs}]. " +
                "The direct model-angle path is unavailable and every angle will come from " +
                "the legacy reprojection solver. A fine-tune export drops the angle head " +
                "unless it was produced by export_onnx.py — re-export from the checkpoint.");

            if (requireAngleOutput)
            {
                Debug.LogError("[ForearmKeypointDetector] requireAngleOutput is set; " +
                    "refusing to initialise with a model that has no angle head.");
                isInitialized = false;
            }
        }
        else if (_modelHasAngleOutput)
        {
            Debug.Log($"[ForearmKeypointDetector] Provenance/graph agree: outputs=[{graphOutputs}]");
        }
    }

    private static string UnityEditorSafePath(TextAsset asset)
    {
#if UNITY_EDITOR
        return UnityEditor.AssetDatabase.GetAssetPath(asset);
#else
        return asset != null ? asset.name : "<null>";
#endif
    }

    private void InitializeModel()
    {
        try
        {
            if (modelProvenance != null)
                Debug.Log($"[ForearmKeypointDetector] Model provenance: {modelProvenance.text.Replace("\n", " ").Replace("\r", "")}");
            else
                Debug.LogWarning("[ForearmKeypointDetector] No model_provenance.json wired — " +
                    "cannot trace which checkpoint produced the deployed ONNX.");

            var model = ModelLoader.Load(modelAsset);
            bool hasNamedHeatmaps = model.outputs.Exists(o => o.name == HeatmapOutputName);
            _modelHasAngleOutput = model.outputs.Exists(o => o.name == AngleOutputName);
            _modelHasKpNormOutput = model.outputs.Exists(o => o.name == KeypointsNormOutputName);
            _heatmapOutputName = hasNamedHeatmaps ? HeatmapOutputName : model.outputs[0].name;
            if (!hasNamedHeatmaps)
            {
                Debug.LogWarning("[ForearmKeypointDetector] No output named " +
                    $"'{HeatmapOutputName}'; blind-binding the first output " +
                    $"'{_heatmapOutputName}' as heatmaps. Verify the export's output order.");
            }
            CrossCheckProvenanceAgainstGraph(model);
            worker = new Worker(model, BackendType.GPUCompute);

            using (var dummyInput = new Tensor<float>(
                new TensorShape(1, 3, modelInputSize, modelInputSize),
                new float[3 * modelInputSize * modelInputSize]))
            {
                worker.Schedule(dummyInput);
                var output = (hasNamedHeatmaps
                    ? worker.PeekOutput(HeatmapOutputName)
                    : worker.PeekOutput()) as Tensor<float>;
                if (output != null)
                {
                    var shape = output.shape;
                    Debug.Log($"[ForearmKeypointDetector] ONNX output shape: ({shape[0]},{shape[1]},{shape[2]},{shape[3]}), expected channels=3 heatmap={heatmapSize}");

                    if (shape[1] != 3)
                    {
                        Debug.LogError($"[ForearmKeypointDetector] Model output has {shape[1]} channels, expected 3. " +
                            "Channel layout must be: 0=forearm_tip, 1=forearm_mid, 2=elbow_hinge. " +
                            "Check that the ONNX model was trained with exactly 3 keypoints.");
                        isInitialized = false;
                        worker?.Dispose();
                        worker = null;
                        return;
                    }
                }

                if (_modelHasAngleOutput)
                {
                    var angleOutput = worker.PeekOutput(AngleOutputName) as Tensor<float>;
                    if (angleOutput == null || angleOutput.shape.length < 1)
                    {
                        Debug.LogError("[ForearmKeypointDetector] ONNX declares angle_degrees but its tensor is empty.");
                        isInitialized = false;
                        worker?.Dispose();
                        worker = null;
                        return;
                    }

                    Debug.Log($"[ForearmKeypointDetector] Direct angle output enabled: " +
                        $"{AngleOutputName} shape={angleOutput.shape}, already in degrees.");
                }
                else
                {
                    Debug.LogWarning("[ForearmKeypointDetector] Model has no angle_degrees output; " +
                        "only the legacy keypoint geometry path is available.");
                }
            }

            preprocessRT = new RenderTexture(modelInputSize, modelInputSize, 0, RenderTextureFormat.ARGBHalf);
            preprocessRT.Create();

            Shader shader = preprocessShader;
            if (shader == null)
                shader = Shader.Find("Hidden/KeypointPreprocess");
            if (shader != null)
            {
                preprocessMat = new Material(shader);
                gpuPreprocess = true;
            }

            isInitialized = true;
        }
        catch (Exception ex)
        {
            Debug.LogError($"[ForearmKeypointDetector] Sentis init failed: {ex.Message}");
            worker?.Dispose();
            worker = null;
        }
    }

    // ── Frame Handler ───────────────────────────────────────────

    private void OnNewCameraFrame(CameraFrameData frame)
    {
        if (!IsRunning) return;

        bool visionTracking = capturePoseFusion != null
            && capturePoseFusion.IsVisionTracking;

        // BLE capture mode deliberately runs with vision tracking off. Refresh FK
        // at the camera-frame boundary so image, sensor angle and keypoints share
        // one immutable snapshot.
        if (!visionTracking)
            RefreshKinematicPoseFromAlignedForearm();

        if (captureRealFrames && !visionTracking
            && captureFullFrames && !captureAlsoSaveCrop)
        {
            RectInt crop = ComputeArcCrop(frame);
            float now = Time.realtimeSinceStartup;
            if (now - lastFullFrameCaptureTime >= captureFullFrameInterval)
            {
                lastFullFrameCaptureTime = now;
                CaptureFullFrame(frame, crop);
            }
            return;
        }

        if (!isInitialized) return;

#if UNITY_EDITOR
        if (editorSimulate && priorsValid)
        {
            var sim = EditorSimulate(frame);
            OnForearmDetected?.Invoke(sim);
            return;
        }
#endif

        // Only one inference may be in flight: worker.PeekOutput() aliases the
        // worker's own output tensor, so scheduling again before the readback
        // lands would clobber the heatmap still being collected.
        //
        // A frame that arrives mid-flight is held rather than dropped. Dropping
        // it cost a full camera period (~100 ms) of detection rate, because the
        // next dispatch had to wait for the following camera frame — that is
        // what pushed detections from ~10/s down to ~4.5/s.
        if (_inferPending)
        {
            _latestFrame = frame;
            _hasLatestFrame = true;
            return;
        }

        BeginDetect(frame);
    }

    /// <summary>
    /// Collects a finished inference. Polled from Update() rather than from
    /// OnNewCameraFrame so the heatmap is picked up on the first render frame
    /// after the GPU finishes (~14 ms) instead of waiting for the next camera
    /// frame (~100 ms) — which would hand back most of the latency this buys.
    /// </summary>
    private void Update()
    {
        TryCompleteInference();
    }

private void TryCompleteInference()
    {
        if (!_inferPending) return;

        if (_pendingHeatmapOutput == null)
        {
            _inferPending = false;
            RecordDetectionMiss();
            return;
        }

        if (!_pendingHeatmapOutput.IsReadbackRequestDone()) return;
        if (_pendingAngleOutput != null && !_pendingAngleOutput.IsReadbackRequestDone()) return;
        if (_pendingKpNormOutput != null && !_pendingKpNormOutput.IsReadbackRequestDone()) return;

        _inferPending = false;
        var output = _pendingHeatmapOutput;
        var angleOutput = _pendingAngleOutput;
        var kpNormOutput = _pendingKpNormOutput;
        _pendingHeatmapOutput = null; // worker-owned; disposed by worker.Dispose()
        _pendingAngleOutput = null;
        _pendingKpNormOutput = null;

        float[] hmData;
        float modelAngleDeg = float.NaN;
        float[] kpNorm = null;
        try
        {
            // The async readback has already landed, so this no longer stalls.
            using (var cpu = output.ReadbackAndClone())
            {
                hmData = new float[cpu.shape.length];
                for (int i = 0; i < hmData.Length; i++) hmData[i] = cpu[i];
            }

            if (angleOutput != null)
            {
                using (var cpuAngle = angleOutput.ReadbackAndClone())
                {
                    if (cpuAngle.shape.length > 0)
                        modelAngleDeg = cpuAngle[0];
                }
            }

            if (kpNormOutput != null)
            {
                using (var cpuNorm = kpNormOutput.ReadbackAndClone())
                {
                    if (cpuNorm.shape.length >= 6)
                    {
                        if (_kpNormScratch == null) _kpNormScratch = new float[6];
                        for (int i = 0; i < 6; i++) _kpNormScratch[i] = cpuNorm[i];
                        kpNorm = _kpNormScratch;
                    }
                }
            }
        }
        catch (Exception ex)
        {
            if (diagFrame < 3)
                Debug.LogWarning($"[ForearmKeypointDetector] Readback failed: {ex.Message}");
            RecordDetectionMiss();
            return;
        }

        var result = BuildDetection(hmData, modelAngleDeg, kpNorm, _pendingFrame, _pendingCrop,
            _pendingTrust, _pendingFlip, _pendingStartTime);
        LastTrust = result.Trust;

        bool strongDetection = result.TipValid && result.MidValid && result.HingeValid
            && (result.Trust & FrameTrust.Collinear) != 0;
        if (strongDetection)
        {
            if (pendingFullViewScan)
            {
                recoveryCrop = _pendingCrop;
                recoveryCropDetectionsRemaining = Mathf.Max(1, recoveryCropHoldDetections);
                if (Time.unscaledTime - lastRecoveryLogTime >= 5f)
                {
                    lastRecoveryLogTime = Time.unscaledTime;
                    Debug.Log($"[ForearmKeypointDetector] Full-view scan reacquired the arm " +
                        $"at crop {_pendingCrop}; holding it for " +
                        $"{recoveryCropDetectionsRemaining} detections while the pose prior recovers.");
                }
            }

            consecutiveDetectionMisses = 0;
        }
        else
        {
            RecordDetectionMiss();
        }

        pendingFullViewScan = false;
        pendingRecoveryCrop = false;

        if (result.AnyValid || result.ModelAngleValid)
            OnForearmDetected?.Invoke(result);

        // Immediately dispatch the newest camera frame that arrived while this
        // one was in flight, instead of idling until the next OnNewCameraFrame.
        if (_hasLatestFrame)
        {
            _hasLatestFrame = false;
            var next = _latestFrame;
            _latestFrame = default;
            BeginDetect(next);
        }
    }

    /// <summary>
    /// Crop, preprocess and dispatch inference, then request an async readback.
    /// Does not block — the heatmap is collected later by TryCompleteInference().
    /// </summary>
private void BeginDetect(CameraFrameData frame)
    {
        try
        {
            bool useRecoveryCrop = recoveryCrop.HasValue
                && recoveryCropDetectionsRemaining > 0;
            bool scanFullView = !useRecoveryCrop && enableFullViewRecovery
                && consecutiveDetectionMisses >= missesBeforeFullViewScan;
            RectInt cropRegion;
            // lastCropWasFallback is owned by ComputeArcCrop/GetFallbackCrop and was
            // never reset on these two branches, so it carried a stale value from the
            // last arc attempt. ArcCropValid short-circuited on scanFullView/
            // useRecoveryCrop and never noticed; CropInDistribution below reads it
            // directly, so clear it explicitly here.
            if (useRecoveryCrop)
            {
                cropRegion = ComputeRecoveryCrop(frame);
                recoveryCropDetectionsRemaining--;
                _lastCropSource = "Recovery";
                _recoveryCropCount++;
                lastCropWasFallback = false;
            }
            else if (scanFullView)
            {
                cropRegion = ComputeFullViewScanCrop(frame);
                _lastCropSource = "FullView";
                _fullViewScanCount++;
                lastCropWasFallback = false;
            }
            else
            {
                // ComputeArcCrop sets _lastCropSource itself (Arc or Fallback(reason)).
                cropRegion = ComputeArcCrop(frame);
            }

            FrameTrust trust = FrameTrust.None;
            if (!lastCropWasFallback)
            {
                // Every non-fallback path produces a square min(W,H)-or-smaller crop of
                // the live frame, which is what the fine-tune set is made of.
                trust |= FrameTrust.CropInDistribution;
                if (!scanFullView && !useRecoveryCrop)
                    trust |= FrameTrust.ArcCropValid;
            }
            pendingFullViewScan = scanFullView;
            pendingRecoveryCrop = useRecoveryCrop;

            // ── GPU Preprocess ──────────────────────────────────
            float uOff = (float)cropRegion.x / frame.Width;
            float vOff = (float)cropRegion.y / frame.Height;
            float uScale = (float)cropRegion.width / frame.Width;
            float vScale = (float)cropRegion.height / frame.Height;

            preprocessMat.SetVector("_Mean", normalizationMean);
            preprocessMat.SetVector("_InvStd", new Vector3(
                1f / normalizationStd.x, 1f / normalizationStd.y, 1f / normalizationStd.z));
            preprocessMat.SetVector("_CropOffset", new Vector2(uOff, vOff));
            preprocessMat.SetVector("_CropScale", new Vector2(uScale, vScale));
            preprocessMat.SetFloat("_LinearToSrgb", linearToSrgbPreprocess ? 1f : 0f);
            // Drives the mip the shader samples, so the crop→model-input downsample
            // area-filters the way the training-time resize does.
            preprocessMat.SetFloat("_TargetSize", modelInputSize);

            RecreatePreprocessRT();

            bool usedFlip = flipPreprocessV;
            SetFlipAndBlit(frame, usedFlip);

            using (var inputTensor = new Tensor<float>(
                new TensorShape(1, 3, modelInputSize, modelInputSize)))
            {
                TextureConverter.ToTensor(preprocessRT, inputTensor, new TextureTransform());
                worker.Schedule(inputTensor);
            }

            var output = worker.PeekOutput(_heatmapOutputName) as Tensor<float>;
            if (output == null)
            {
                RecordDetectionMiss();
                return;
            }
            output.ReadbackRequest();

            Tensor<float> angleOutput = null;
            if (_modelHasAngleOutput)
            {
                angleOutput = worker.PeekOutput(AngleOutputName) as Tensor<float>;
                if (angleOutput == null)
                    throw new InvalidOperationException("angle_degrees output disappeared after model initialization.");
                angleOutput.ReadbackRequest();
            }

            // The coordinate head's own keypoint estimate. angle_degrees is DERIVED from it,
            // so its disagreement with the heatmap peaks is an internal consistency check on
            // the angle that needs no geometry, base pose or anchor — see
            // AngleKeypointDisagreementPx.
            Tensor<float> kpNormOutput = null;
            if (_modelHasKpNormOutput)
            {
                kpNormOutput = worker.PeekOutput(KeypointsNormOutputName) as Tensor<float>;
                if (kpNormOutput != null) kpNormOutput.ReadbackRequest();
            }

            // Submit the queued GPU work now instead of letting it sit until the
            // end-of-frame flush. Without this the inference does not start until
            // Unity submits the frame, so the readback completes ~2 render frames
            // later than it needs to.
            GL.Flush();

            _pendingHeatmapOutput = output;
            _pendingAngleOutput   = angleOutput;
            _pendingKpNormOutput  = kpNormOutput;
            _pendingFrame     = frame;
            _pendingCrop      = cropRegion;
            _pendingTrust     = trust;
            _pendingFlip      = usedFlip;
            _pendingStartTime = Time.realtimeSinceStartup;
            _inferPending     = true;

            // Debug save and real-capture both read preprocessRT and frame while
            // they still describe this dispatch.
            if (saveDebugFrame)
            {
                SaveDebugFrame(0);
                saveDebugFrame = false;
            }
            if (autoSaveDebugFrames > 0 && autoSaveCount < autoSaveDebugFrames)
            {
                SaveDebugFrame(autoSaveCount);
                autoSaveCount++;
            }

            if (captureRealFrames)
            {
                float now = Time.realtimeSinceStartup;

                if (captureFullFrames
                    && now - lastFullFrameCaptureTime >= captureFullFrameInterval)
                {
                    lastFullFrameCaptureTime = now;
                    CaptureFullFrame(frame, cropRegion);
                }

                if ((!captureFullFrames || captureAlsoSaveCrop)
                    && now - lastRealCaptureTime >= captureRealInterval)
                {
                    lastRealCaptureTime = now;
                    CaptureFrameForLabeling(frame, cropRegion);
                }
            }
        }
        catch (Exception ex)
        {
            if (diagFrame < 3)
                Debug.LogWarning($"[ForearmKeypointDetector] Inference dispatch failed: {ex.Message}");
            _inferPending = false;
            _pendingHeatmapOutput = null;
            _pendingAngleOutput = null;
            RecordDetectionMiss();
        }
    }

    /// <summary>
    /// Detector settings that decide how raw network output becomes a detection.
    /// Public so the offline replay harness runs the crop→peak→trust mapping with the
    /// scene's own thresholds rather than a guessed copy of them.
    /// </summary>
    public DetectionBuilder.Settings DetectionSettings => new DetectionBuilder.Settings
    {
        HeatmapSize = heatmapSize,
        ModelInputSize = modelInputSize,
        MinPeakConfidence = minPeakConfidence,
        MidOffLineFrac = DetectionBuilder.Settings.Default.MidOffLineFrac,
    };

    /// <summary>
    /// Turns a collected heatmap into a ForearmDetection. t0 is the dispatch
    /// timestamp, so DetectionTimeMs (and the diagnostic t=) now report
    /// end-to-end pipeline latency including the async wait, not just compute.
    ///
    /// The mapping itself lives in <see cref="DetectionBuilder"/> so the replay harness
    /// produces the same detections this does; what stays here is the heatmap overlay,
    /// the per-channel statistics and the diagnostic logging.
    /// </summary>
    private ForearmDetection BuildDetection(float[] hmData, float modelAngleDeg, float[] kpNorm,
        CameraFrameData frame,
        RectInt cropRegion, FrameTrust trust, bool usedFlip, float t0)
    {
        try
        {
            int hmLen = heatmapSize * heatmapSize;

            var result = DetectionBuilder.Build(
                hmData, modelAngleDeg, _modelHasAngleOutput, kpNorm,
                frame, cropRegion, trust, usedFlip, DetectionSettings,
                (Time.realtimeSinceStartup - t0) * 1000f, out var peaks);

            if (VisualizeHeatmaps)
            {
                UpdateHeatmapVisualization(hmData, hmLen);
                UpdateCropDisplayTexture();
            }

            // Per-channel heatmap stats (first 5 diag frames). Reveals whether a channel
            // is genuinely flat or merely sitting under the confidence floor.
            float tipHmMin = 1f, tipHmMax = 0f, tipHmSum = 0f;
            float midHmMin = 1f, midHmMax = 0f, midHmSum = 0f;
            float hingeHmMin = 1f, hingeHmMax = 0f, hingeHmSum = 0f;
            if (diagFrame <= 5)
            {
                ComputeHeatmapStats(hmData, 0 * hmLen, hmLen, out tipHmMin, out tipHmMax, out tipHmSum);
                ComputeHeatmapStats(hmData, 1 * hmLen, hmLen, out midHmMin, out midHmMax, out midHmSum);
                ComputeHeatmapStats(hmData, 2 * hmLen, hmLen, out hingeHmMin, out hingeHmMax, out hingeHmSum);
            }

            if (diagFrame <= 5 || diagFrame % 30 == 0)
            {
                string hmStats = "";
                if (diagFrame <= 5)
                {
                    hmStats = $" | hmStats tipMin/Max/Mean={tipHmMin:F3}/{tipHmMax:F3}/{tipHmSum/hmLen:F3} " +
                        $"mid={midHmMin:F3}/{midHmMax:F3}/{midHmSum/hmLen:F3} " +
                        $"hinge={hingeHmMin:F3}/{hingeHmMax:F3}/{hingeHmSum/hmLen:F3}";
                }

                Debug.Log($"[ForearmKeypointDetector] #{diagFrame} " +
                    $"crop=({cropRegion.x},{cropRegion.y} {cropRegion.width}x{cropRegion.height}) " +
                    $"tip=({result.TipPixel.x:F0},{result.TipPixel.y:F0}) c={result.TipConfidence:F2} (raw={peaks.RawTipConf:F3}) " +
                    $"mid=({result.MidPixel.x:F0},{result.MidPixel.y:F0}) c={result.MidConfidence:F2} (raw={peaks.RawMidConf:F3}" +
                    $"{(peaks.MidSuppressedByCollinearity ? ", off-line" : "")}) " +
                    $"hinge=({result.HingePixel.x:F0},{result.HingePixel.y:F0}) c={result.HingeConfidence:F2} (raw={peaks.RawHingeConf:F3}) " +
                    $"modelAngle={(result.ModelAngleAvailable ? modelAngleDeg.ToString("F1") + "°" : "NA[" + (_angleUnavailableReason ?? "no valid angle this frame") + "]")} " +
                    $"angleC={result.ModelAngleConfidence:F2} kpDis={result.AngleKeypointDisagreementPx:F1}px " +
                    $"trust={result.Trust} " +
                    $"t={(Time.realtimeSinceStartup - t0) * 1000f:F0}ms{hmStats}");

                // Which crop actually fed the network, and where the projected arm
                // landed. ArcCropValid gates the direct model-angle path outright, so
                // "was the arc crop usable" is the single most important thing this
                // log can say — and it previously said nothing at all.
                Debug.Log($"[ForearmKeypointDetector] #{diagFrame} crop " +
                    $"src={_lastCropSource} " +
                    $"arcBbox={ArcBboxText()} " +
                    $"visible={_lastArcVisible.x:F0}x{_lastArcVisible.y:F0} " +
                    $"frame={frame.Width}x{frame.Height} | " +
                    $"priorsValid={priorsValid} " +
                    $"priorPos=({priorWorldPos.x:F2},{priorWorldPos.y:F2},{priorWorldPos.z:F2}) " +
                    $"priorRot={priorWorldRot.eulerAngles} priorHinge={priorHingeAngle:F1}° " +
                    $"baseScale={CurrentBaseScale.ToString("F3")} | " +
                    $"arcCrops={_arcCropCount} recoveryCrops={_recoveryCropCount} " +
                    $"fullViewScans={_fullViewScanCount} fallbacks={cropFallbackCount}");
            }

            return result;
        }
        catch (Exception ex)
        {
            if (diagFrame < 3)
                Debug.LogWarning($"[ForearmKeypointDetector] Inference failed: {ex.Message}");
            return default;
        }
    }

    /// <summary>Sets _FlipV and blits the frame through the preprocess material into preprocessRT.</summary>
    private void SetFlipAndBlit(CameraFrameData frame, bool flip)
    {
        preprocessMat.SetFloat("_FlipV", flip ? 1f : 0f);
        Graphics.Blit(frame.FrameTexture, preprocessRT, preprocessMat);
    }

    /// <summary>
    /// Extract argmax + 3x3 soft-argmax from a single heatmap channel.
    /// Shared static implementation callable from editor self-tests.
    /// </summary>
    public static void ExtractPeakStatic(float[] data, int offset, int len, int hmSize,
        out float subX, out float subY, out float confidence)
    {
        // Argmax
        float peakVal = -1e12f;
        int peakX = 0, peakY = 0;
        for (int y = 0; y < hmSize; y++)
        {
            int rowStart = offset + y * hmSize;
            for (int x = 0; x < hmSize; x++)
            {
                float v = data[rowStart + x];
                if (v > peakVal) { peakVal = v; peakX = x; peakY = y; }
            }
        }

        // 3x3 soft-argmax
        int h = 1;
        int x0 = Mathf.Max(peakX - h, 0);
        int x1 = Mathf.Min(peakX + h, hmSize - 1);
        int y0 = Mathf.Max(peakY - h, 0);
        int y1 = Mathf.Min(peakY + h, hmSize - 1);

        float winMin = float.MaxValue;
        for (int y = y0; y <= y1; y++)
        {
            int rowStart = offset + y * hmSize;
            for (int x = x0; x <= x1; x++)
            {
                float v = data[rowStart + x];
                if (v < winMin) winMin = v;
            }
        }

        float wSum = 0f, wSumX = 0f, wSumY = 0f;
        for (int y = y0; y <= y1; y++)
        {
            int rowStart = offset + y * hmSize;
            for (int x = x0; x <= x1; x++)
            {
                float w = Mathf.Max(data[rowStart + x] - winMin, 0f);
                wSum += w;
                wSumX += w * x;
                wSumY += w * y;
            }
        }

        subX = (wSum > 1e-6f) ? (wSumX / wSum) : peakX;
        subY = (wSum > 1e-6f) ? (wSumY / wSum) : peakY;
        confidence = Mathf.Clamp01(peakVal);
    }

    /// <summary>Extract argmax + 3x3 soft-argmax from a single heatmap channel.</summary>
    private void ExtractPeak(float[] data, int offset, int len,
        out float subX, out float subY, out float confidence)
    {
        ExtractPeakStatic(data, offset, len, heatmapSize, out subX, out subY, out confidence);
    }

    /// <summary>
    /// Rebuild the colorized heatmap composite for the debug overlay.
    /// Channel mapping matches the overlay marker colors: R=hinge, G=tip, B=mid.
    /// Heatmap row 0 corresponds to the crop TOP; texture row 0 renders at the
    /// bottom of a RawImage, so rows are flipped during the copy.
    /// </summary>
    private void UpdateHeatmapVisualization(float[] hmData, int hmLen)
    {
        if (heatmapVisTex == null || heatmapVisTex.width != heatmapSize)
        {
            if (heatmapVisTex != null) Destroy(heatmapVisTex);
            heatmapVisTex = new Texture2D(heatmapSize, heatmapSize, TextureFormat.RGBA32, false)
            {
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
                name = "ForearmHeatmapVis"
            };
            heatmapVisPixels = new Color32[heatmapSize * heatmapSize];
        }

        for (int y = 0; y < heatmapSize; y++)
        {
            int srcRow = y * heatmapSize;
            int dstRow = (heatmapSize - 1 - y) * heatmapSize;
            for (int x = 0; x < heatmapSize; x++)
            {
                byte tip   = (byte)(Mathf.Clamp01(hmData[srcRow + x]) * 255f);
                byte mid   = (byte)(Mathf.Clamp01(hmData[hmLen + srcRow + x]) * 255f);
                byte hinge = (byte)(Mathf.Clamp01(hmData[2 * hmLen + srcRow + x]) * 255f);
                heatmapVisPixels[dstRow + x] = new Color32(hinge, tip, mid, 255);
            }
        }

        heatmapVisTex.SetPixels32(heatmapVisPixels);
        heatmapVisTex.Apply(false);
    }

    /// <summary>
    /// Compute per-channel min/max/mean heatmap statistics for diagnostics.
    /// </summary>
    private static void ComputeHeatmapStats(float[] data, int offset, int len,
        out float min, out float max, out float sum)
    {
        min = 1f; max = 0f; sum = 0f;
        for (int i = 0; i < len; i++)
        {
            float v = data[offset + i];
            if (v < min) min = v;
            if (v > max) max = v;
            sum += v;
        }
    }

    /// <summary>
    /// Compute a crop region that covers the projected arm (tip arc across the
    /// full hinge range, the mid arc, and the static elbow keypoint), so the
    /// model sees the whole forearm wherever it is.
    ///
    /// Samples only need to be in FRONT of the camera — off-screen samples still
    /// shape the bbox, and the visible portion is recovered by intersecting with
    /// the frame. Requiring on-screen samples made every close-up frame fall back
    /// to stale/degenerate crops (the tip arc leaves the frame at short range).
    ///
    /// The final crop is SQUARE: training crops are square, and anisotropic
    /// squash (e.g. 211x520 → 192x192) is out-of-distribution for the model.
    /// When the projection fails entirely, reuses the last valid crop (if recent)
    /// or falls back to a centered square.
    /// </summary>
    private RectInt ComputeArcCrop(CameraFrameData frame)
    {
        diagFrame++; // increment early so fallback logging uses the same frame counter

        if (!priorsValid)
        {
            _lastCropSource = "Fallback(priors-invalid)";
            _lastArcBboxMin = Vector2.zero;
            _lastArcBboxMax = Vector2.zero;
            _lastArcVisible = Vector2.zero;
            cropFallbackCount++;
            LogArcFallback("priors invalid", frame);
            return GetFallbackCrop(frame);
        }

        // The projection and rectangle math lives in ArcCropSolver so the offline
        // replay harness can score the SHIPPED crop policy instead of a second copy
        // of it. Everything that is detector state — the fallback chain, the
        // diagnostic counters, the logging — stays here.
        var solved = ArcCropSolver.Solve(BuildArcCropInput(frame));

        _lastArcBboxMin = solved.BboxMin;
        _lastArcBboxMax = solved.BboxMax;
        _lastArcVisible = solved.Visible;

        if (solved.Status == ArcCropSolver.Status.BehindCamera)
        {
            _lastCropSource = "Fallback(behind-camera)";
            cropFallbackCount++;
            LogArcFallback($"arc projection: only {solved.ValidSamples} sample(s) in front of camera " +
                $"(priorPos=({priorWorldPos.x:F2},{priorWorldPos.y:F2},{priorWorldPos.z:F2}) " +
                $"priorHinge={priorHingeAngle:F1}°)", frame);
            return GetFallbackCrop(frame);
        }

        // Visible portion of the projected arm bbox. If almost nothing is inside
        // the frame, the arm is effectively out of view — don't fabricate a
        // border-sliver crop from clamped coordinates.
        if (solved.Status == ArcCropSolver.Status.BboxOffscreen)
        {
            _lastCropSource = "Fallback(bbox-offscreen)";
            cropFallbackCount++;
            LogArcFallback($"projected arm bbox off-screen " +
                $"(bbox=({solved.BboxMin.x:F0},{solved.BboxMin.y:F0})–" +
                $"({solved.BboxMax.x:F0},{solved.BboxMax.y:F0}))", frame);
            return GetFallbackCrop(frame);
        }

        _lastCropSource = "Arc";
        _arcCropCount++;

        lastCropWasFallback = false;
        lastValidCrop = solved.Rect;
        lastValidCropFrame = diagFrame;
        return solved.Rect;
    }

    /// <summary>
    /// Bundles the detector state the arc crop depends on. Public so the replay
    /// harness can build the same input from a capture label and get a byte-identical
    /// crop, and so a reader can see in one place exactly what the crop is a function of.
    /// </summary>
    public ArcCropSolver.Input BuildArcCropInput(CameraFrameData frame)
    {
        return new ArcCropSolver.Input
        {
            CameraToWorld = frame.CameraToWorld,
            Intrinsics = frame.Intrinsics,
            FrameWidth = frame.Width,
            FrameHeight = frame.Height,
            PriorWorldPos = priorWorldPos,
            PriorWorldRot = priorWorldRot,
            TipLocal = tipLocalPos,
            ElbowKeypointLocal = elbowKpLocalPos,
            HingePivotLocal = hingePivotLocal,
            HingeAxisLocal = hingeAxisLocal,
            BaseScale = CurrentBaseScale,
            ForearmRotationOffsetDelta = captureTelemetry != null
                ? captureTelemetry.ForearmRotationOffsetDelta
                : Quaternion.identity,
            HingeRangeDeg = hingeRangeDeg,
            ArcSamples = arcSamples,
            CropPadding = cropPadding,
            ModelInputSize = modelInputSize,
            HalfSideFloorFrac = ArcCropHalfSideFloorFrac,
        };
    }

    /// <summary>Floor on the arc crop half-side, as a fraction of the model input size.
    /// Recorded in every capture session manifest as half_side_floor_frac.</summary>
    public const float ArcCropHalfSideFloorFrac = 0.55f;

private RectInt ComputeFullViewScanCrop(CameraFrameData frame)
    {
        diagFrame++;

        int side = Mathf.Min(frame.Width, frame.Height);
        int travelX = Mathf.Max(frame.Width - side, 0);
        int travelY = Mathf.Max(frame.Height - side, 0);
        float stride = Mathf.Max(side * (1f - fullViewScanOverlap), 1f);

        int columns = travelX > 0 ? Mathf.CeilToInt(travelX / stride) + 1 : 1;
        int rows = travelY > 0 ? Mathf.CeilToInt(travelY / stride) + 1 : 1;
        int tileCount = columns * rows;
        int tileIndex = tileCount > 0 ? fullViewScanIndex % tileCount : 0;
        int column = tileIndex % columns;
        int row = tileIndex / columns;

        int x = columns > 1
            ? Mathf.RoundToInt(travelX * (column / (float)(columns - 1)))
            : 0;
        int y = rows > 1
            ? Mathf.RoundToInt(travelY * (row / (float)(rows - 1)))
            : 0;

        return new RectInt(x, y, side, side);
    }

private void RecordDetectionMiss()
    {
        consecutiveDetectionMisses++;
        if (pendingRecoveryCrop)
        {
            // The recovered tile no longer contains a strong arm detection. Resume
            // scanning immediately rather than spending the rest of the hold window.
            recoveryCropDetectionsRemaining = 0;
            pendingRecoveryCrop = false;
        }
        if (pendingFullViewScan)
        {
            fullViewScanIndex++;
            pendingFullViewScan = false;
        }
    }

    private RectInt ComputeRecoveryCrop(CameraFrameData frame)
    {
        diagFrame++;
        RectInt crop = recoveryCrop ?? new RectInt(0, 0,
            Mathf.Min(frame.Width, frame.Height), Mathf.Min(frame.Width, frame.Height));
        int side = Mathf.Clamp(Mathf.Min(crop.width, crop.height), 1,
            Mathf.Min(frame.Width, frame.Height));
        int x = Mathf.Clamp(crop.x, 0, Mathf.Max(frame.Width - side, 0));
        int y = Mathf.Clamp(crop.y, 0, Mathf.Max(frame.Height - side, 0));
        return new RectInt(x, y, side, side);
    }


    private RectInt GetFallbackCrop(CameraFrameData frame)
    {
        lastCropWasFallback = true;

        // Reuse last valid crop if it's recent
        if (lastValidCrop.HasValue && (diagFrame - lastValidCropFrame) <= LastValidCropMaxAge)
            return lastValidCrop.Value;

        // Centered square: min(W,H) to match training aspect ratio
        int side = Mathf.Min(frame.Width, frame.Height);
        int cx = (frame.Width - side) / 2;
        int cy = (frame.Height - side) / 2;
        return new RectInt(cx, cy, side, side);
    }

    private void LogArcFallback(string reason, CameraFrameData frame)
    {
        if (cropFallbackCount == 1 || cropFallbackCount % 30 == 0)
        {
            Debug.LogWarning($"[ForearmKeypointDetector] Arc-crop fallback #{cropFallbackCount}: {reason}. " +
                $"Frame {frame.Width}x{frame.Height}, using {(lastValidCrop.HasValue ? "last valid" : "centered square")}.");
        }
    }

    private void RecreatePreprocessRT()
    {
        if (preprocessRT != null && preprocessRT.width == modelInputSize && preprocessRT.height == modelInputSize)
            return;
        if (preprocessRT != null) { preprocessRT.Release(); Destroy(preprocessRT); }
        preprocessRT = new RenderTexture(modelInputSize, modelInputSize, 0, RenderTextureFormat.ARGBHalf);
        preprocessRT.Create();
    }

    /// <summary>
    /// De-normalizes the current preprocessRT into cropDisplayTex so the debug overlay
    /// shows a human-viewable crop instead of raw normalized tensor values (which read
    /// as blown-out red/black — negative values clip to 0, and skin-tone red channels
    /// routinely normalize above 1.0 given mean=0.45/std=0.22).
    /// </summary>
    private void UpdateCropDisplayTexture()
    {
        if (cropDisplayTex == null || cropDisplayTex.width != modelInputSize)
        {
            if (cropDisplayTex != null) Destroy(cropDisplayTex);
            cropDisplayTex = new Texture2D(modelInputSize, modelInputSize, TextureFormat.RGBAHalf, false)
            {
                filterMode = FilterMode.Bilinear,
                name = "ForearmCropDisplay"
            };
        }

        RenderTexture.active = preprocessRT;
        cropDisplayTex.ReadPixels(new Rect(0, 0, modelInputSize, modelInputSize), 0, 0);
        RenderTexture.active = null;

        var pixels = cropDisplayTex.GetPixels();
        for (int i = 0; i < pixels.Length; i++)
        {
            Color c = pixels[i];
            pixels[i] = new Color(
                c.r * normalizationStd.x + normalizationMean.x,
                c.g * normalizationStd.y + normalizationMean.y,
                c.b * normalizationStd.z + normalizationMean.z,
                1f);
        }
        cropDisplayTex.SetPixels(pixels);
        cropDisplayTex.Apply(false);
    }

    private void SaveDebugFrame(int index)
    {
        // Read back the normalized GPU preprocess RT (values ≈ [−2, 2.5] clamped)
        // and de-normalize so the saved PNG is directly comparable to training images.
        RenderTexture.active = preprocessRT;
        var tex = new Texture2D(modelInputSize, modelInputSize, TextureFormat.RGBAHalf, false);
        tex.ReadPixels(new Rect(0, 0, modelInputSize, modelInputSize), 0, 0);
        tex.Apply();

        // De-normalize: training pixel = normalized * std + mean
        // GPU preprocess computes (pixel − mean) / std → de-normalize is pixel * std + mean
        var pixels = tex.GetPixels();
        for (int i = 0; i < pixels.Length; i++)
        {
            Color c = pixels[i];
            pixels[i] = new Color(
                c.r * normalizationStd.x + normalizationMean.x,
                c.g * normalizationStd.y + normalizationMean.y,
                c.b * normalizationStd.z + normalizationMean.z,
                1f);
        }
        tex.SetPixels(pixels);
        tex.Apply();

        RenderTexture.active = null;

        byte[] png = tex.EncodeToPNG();
        string path = System.IO.Path.Combine(Application.persistentDataPath,
            $"forearm_preprocess_debug_{index:D2}.png");
        System.IO.File.WriteAllBytes(path, png);
        Destroy(tex);

        Debug.Log($"[ForearmKeypointDetector] Debug frame {index} saved to: {path}");
        Debug.Log($"[ForearmKeypointDetector] flipPreprocessV={flipPreprocessV} — " +
            "inspect the PNG for vertical inversion of the crop content. " +
            "Pixels are de-normalized (×std + mean) for direct comparison with training images.");
    }

    /// <summary>
    /// Capture a de-normalized preprocess crop for real-domain fine-tuning.
    /// Saves the PNG to persistentDataPath/real_captures/images/ and — when a fresh
    /// BLE hinge angle is available — a matching label JSON (same FrameLabel schema
    /// as the synthetic generator) to real_captures/labels/, with keypoints projected
    /// from the current trusted physical geometry pose + BLE angle via forward kinematics
    /// using the capture-time camera. Every tracked session with the BLE sensor
    /// attached becomes labeled training data with no manual annotation.
    /// Pull with: adb pull /storage/emulated/0/Android/data/com.unity.mrtrainer.gs23/files/real_captures/
    /// </summary>
    private void CaptureFrameForLabeling(CameraFrameData frame, RectInt crop)
    {
        if (realCaptureDir == null)
        {
            realCaptureDir = System.IO.Path.Combine(Application.persistentDataPath, "real_captures");
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(realCaptureDir, "images"));
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(realCaptureDir, "labels"));
            Debug.Log($"[ForearmKeypointDetector] Real-capture dir: {realCaptureDir}");
        }

        // BLE-supervised auto-label. Requires: confirmed alignment, fresh BLE ground
        // truth, a valid physical geometry pose, and a non-fallback crop. Frames failing
        // these are still saved as unlabeled images for manual labeling.
        //
        // AlignmentConfirmed is first because it is the only guard against the failure
        // that silently ruined the previous capture set: FK labels derived from a
        // misaligned physical pose is confidently wrong on whatever object the crop happened
        // to frame. The others catch missing data; this one catches wrong data.
        RealCaptureSnapshot snapshot = SnapshotRealCapture(frame);
        FrameLabel label = null;
        if (snapshot.CanAutoLabel && !snapshot.CropWasFallback)
        {
            label = BuildKinematicLabel(frame, crop, snapshot);
        }
        else if (!AlignmentConfirmed && realCaptureCount % 100 == 0)
        {
            Debug.LogWarning("[ForearmKeypointDetector] Capturing UNLABELED — alignment not confirmed. " +
                "Run the BLE calibration and press Confirm Alignment to enable auto-labeling.");
        }

        // Read back normalized RT and de-normalize (same as SaveDebugFrame).
        // The Texture2D is reused across captures: at ~6 captures/s a fresh
        // alloc + Destroy each time was pure GC churn.
        if (captureTex == null)
            captureTex = new Texture2D(modelInputSize, modelInputSize, TextureFormat.RGBAHalf, false);
        var tex = captureTex;

        RenderTexture.active = preprocessRT;
        tex.ReadPixels(new Rect(0, 0, modelInputSize, modelInputSize), 0, 0);
        RenderTexture.active = null;

        var pixels = tex.GetPixels();
        for (int i = 0; i < pixels.Length; i++)
        {
            Color c = pixels[i];
            pixels[i] = new Color(
                c.r * normalizationStd.x + normalizationMean.x,
                c.g * normalizationStd.y + normalizationMean.y,
                c.b * normalizationStd.z + normalizationMean.z,
                1f);
        }
        tex.SetPixels(pixels);
        // No Apply() here: Apply() uploads the CPU copy back to the GPU, but
        // EncodeToPNG reads the CPU copy that SetPixels just wrote. The upload
        // was a full texture round-trip per capture with nothing reading it.
        // (The Apply() after ReadPixels is dropped for the same reason.)

        byte[] png = tex.EncodeToPNG();
        string stem = $"real_{realCaptureCount:D5}";
        string path = System.IO.Path.Combine(realCaptureDir, "images", stem + ".png");

        string labelPath = null, labelJson = null;
        if (label != null)
        {
            label.frame_index = realCaptureCount;
            labelPath = System.IO.Path.Combine(realCaptureDir, "labels", stem + ".json");
            labelJson = JsonUtility.ToJson(label, true);
            realLabeledCount++;
        }

        // Disk I/O off the main thread. png/labelJson are fully built above and
        // never touched again, so the write needs no synchronisation. Encoding
        // stays on the main thread deliberately — EncodeToPNG is a Texture2D
        // API and is not safe to call from a worker.
        System.Threading.Tasks.Task.Run(() =>
        {
            try
            {
                System.IO.File.WriteAllBytes(path, png);
                if (labelPath != null)
                    System.IO.File.WriteAllText(labelPath, labelJson);
            }
            catch (Exception e)
            {
                Debug.LogError($"[ForearmKeypointDetector] Capture write failed for {stem}: {e.Message}");
            }
        });

        realCaptureCount++;
        if (realCaptureCount % 20 == 0)
            Debug.Log($"[ForearmKeypointDetector] Real captures: {realCaptureCount} saved, " +
                $"{realLabeledCount} auto-labeled (latest: {path})");
    }

    /// <summary>
    /// Kinematic keypoint labels from the trusted physical geometry pose + BLE hinge angle
    /// (the same forward kinematics the synthetic generator's labels come from).
    /// Coordinates are crop-local at model-input scale, top-down — the training
    /// label convention. Returns null when any keypoint projects outside the crop:
    /// partially-visible frames would need per-keypoint visible=false curation, so
    /// they are left unlabeled rather than labeled wrong.
    /// </summary>
    /// <summary>
    /// Captures the full passthrough frame plus a fully self-describing label.
    ///
    /// The previous capture path wrote only the 192px crop and none of the geometry
    /// behind it, so when the anchor was misaligned the result was a directory of
    /// confidently-labeled photographs of the wrong object with no way to detect or
    /// repair it. Here the whole frame is kept, and the label records the intrinsics,
    /// camera pose, base pose and keypoint definitions used — enough to re-crop under a
    /// different policy, or to re-derive every label under a corrected base pose, without
    /// recapturing.
    ///
    /// Readback is async and encoding happens on a worker thread, so the main-thread cost
    /// here is the label construction and the buffer copy.
    /// Pull with: adb pull /storage/emulated/0/Android/data/&lt;package&gt;/files/real_captures_full/
    /// </summary>
    private void CaptureFullFrame(CameraFrameData frame, RectInt crop)
    {
        if (frame.FrameTexture == null) return;

        if (fullFrameDir == null)
        {
            fullFrameDir = System.IO.Path.Combine(Application.persistentDataPath, "real_captures_full");
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "images"));
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "labels"));
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "qa"));
            Debug.Log($"[ForearmKeypointDetector] Full-frame capture dir: {fullFrameDir}");
        }

        if (fullFrameWriter == null)
        {
            fullFrameWriter = new Tracking.FullFrameCaptureWriter(
                captureJpegQuality, captureEncodeQueueDepth, captureMaxBytes);
        }

        if (fullFrameWriter.BudgetExhausted) return;

        // More than a couple of readbacks outstanding means the GPU or the encoder is
        // behind; queueing more would only deepen the backlog.
        if (fullFrameInFlight >= captureEncodeQueueDepth) return;

        WriteSessionManifestOnce(frame);

        // Built NOW: the pose and intrinsics belong to this frame and are not valid by
        // the time the readback completes.
        int index = fullFrameCount++;
        string stem = $"real_{index:D5}";
        string imagePath = System.IO.Path.Combine(fullFrameDir, "images", stem + ".jpg");

        RealCaptureSnapshot snapshot = SnapshotRealCapture(frame);
        FrameLabel label = BuildFullFrameLabel(frame, crop, index, stem + ".jpg", snapshot);
        string labelPath = null, labelJson = null;
        if (label != null)
        {
            labelPath = System.IO.Path.Combine(fullFrameDir, "labels", stem + ".json");
            labelJson = JsonUtility.ToJson(label, true);
            fullFrameLabeledCount++;
        }

        // QA overlay on every Nth frame: enough to spot a misalignment while pulling the
        // set, without doubling the write load at 10 Hz.
        string qaPath = null;
        var qaInfo = default(Tracking.FullFrameCaptureWriter.QaOverlayInfo);
        if (exportRealQaOverlay && qaEveryNthFrame > 0 && index % qaEveryNthFrame == 0)
        {
            qaPath = System.IO.Path.Combine(fullFrameDir, "qa",
                $"qa_{index:D5}_a{snapshot.HingeAngleDeg:F1}.jpg");
            qaInfo = BuildQaOverlayInfo(frame, crop, index, label, snapshot);
        }

        int w = frame.Width, h = frame.Height;
        fullFrameInFlight++;

        UnityEngine.Rendering.AsyncGPUReadback.Request(
            frame.FrameTexture, 0, TextureFormat.RGBA32, request =>
        {
            fullFrameInFlight--;

            if (request.hasError)
            {
                Debug.LogWarning($"[ForearmKeypointDetector] Readback failed for {stem}.");
                return;
            }

            var src = request.GetData<byte>();
            byte[] buf = fullFrameWriter.RentBuffer(src.Length);
            src.CopyTo(buf);

            if (!fullFrameWriter.TryEnqueue(buf, w, h, imagePath, labelPath, labelJson,
                    captureFlipVertically, qaPath, qaInfo))
            {
                fullFrameWriter.ReturnBuffer(buf);
            }
        });

        if (index > 0 && index % 50 == 0)
        {
            Debug.Log($"[ForearmKeypointDetector] Full frames: {fullFrameWriter.Saved} written, " +
                $"{fullFrameLabeledCount} labeled, {fullFrameWriter.Dropped} dropped, " +
                $"{fullFrameWriter.BytesWritten / (1024f * 1024f):F0} MB");
        }
    }

    /// <summary>
    /// Full-frame label (schema v2). Unlike the crop-local path this never returns null
    /// for geometric reasons — keypoints outside the frame are marked invisible instead,
    /// because a partially-visible arm is exactly the case the model needs to learn and
    /// discarding it biases the set toward centred arms.
    ///
    /// Returns null only when the label would be untrustworthy: no confirmed alignment,
    /// no valid priors, or a stale hinge reading. Those frames are still saved as images
    /// for manual labeling.
    /// </summary>
    private RealCaptureSnapshot SnapshotRealCapture(CameraFrameData frame)
    {
        float frameTime = frame.Timestamp > 0f ? frame.Timestamp : Time.realtimeSinceStartup;
        float hingeAge = float.IsNegativeInfinity(labelHingeTimestamp)
            ? float.PositiveInfinity
            : Mathf.Abs(frameTime - labelHingeTimestamp);

        Vector3 forearmRotOffset = captureTelemetry != null
            ? captureTelemetry.RotationOffset
            : Vector3.zero;

        return new RealCaptureSnapshot
        {
            HingeAngleDeg = labelHingeAngleDeg,
            HingeAngleRaw = labelHingeAngleRaw,
            HingeAgeSeconds = hingeAge,
            HingeFresh = hingeAge <= LabelHingeMaxAge,
            AlignmentConfirmed = AlignmentConfirmed,
            PriorsValid = priorsValid,
            CropWasFallback = lastCropWasFallback,
            BasePosition = priorWorldPos,
            BaseRotation = priorWorldRot,
            ForearmRotationOffset = forearmRotOffset,
            ForearmRotationOffsetDelta = captureTelemetry != null
                ? captureTelemetry.ForearmRotationOffsetDelta
                : Quaternion.identity,
            Trust = LastTrust,
        };
    }

    private FrameLabel BuildFullFrameLabel(CameraFrameData frame, RectInt crop, int index,
        string imageFile, in RealCaptureSnapshot snapshot)
    {
        if (!snapshot.CanAutoLabel)
            return null;

        GetSnapshotKeypointsWorld(snapshot, out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld);

        var kps = new System.Collections.Generic.List<KeypointLabel>(3)
        {
            MakeFrameKeypoint("forearm_tip", tipWorld, frame),
            MakeFrameKeypoint("forearm_mid", midWorld, frame),
            MakeFrameKeypoint("elbow_hinge", hingeWorld, frame),
        };

        Matrix4x4 c2w = frame.CameraToWorld;
        var m = new float[16];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                m[r * 4 + c] = c2w[r, c];

        return new FrameLabel
        {
            schema_version = 2,
            frame_index = index,
            image_file = imageFile,
            timestamp = frame.Timestamp,

            hinge_angle_degrees = snapshot.HingeAngleDeg,
            hinge_angle_raw = snapshot.HingeAngleRaw,
            hinge_source = "ble",
            hinge_age_seconds = snapshot.HingeAgeSeconds,
            alignment_confirmed = snapshot.AlignmentConfirmed,

            camera_position = c2w.GetPosition(),
            camera_rotation = c2w.rotation,
            camera_to_world_m = m,

            intrinsics = new IntrinsicsLabel
            {
                fx = frame.Intrinsics.fx,
                fy = frame.Intrinsics.fy,
                cx = frame.Intrinsics.cx,
                cy = frame.Intrinsics.cy,
                width = frame.Intrinsics.width,
                height = frame.Intrinsics.height,
            },

            crop_rect = new RectLabel { x = crop.x, y = crop.y, width = crop.width, height = crop.height },
            crop_was_fallback = snapshot.CropWasFallback,
            priors_valid = snapshot.PriorsValid,

            base_pose = new PoseLabel { position = snapshot.BasePosition, rotation = snapshot.BaseRotation },
            base_scale = baseScale,
            hinge_pivot_local = hingePivotLocal,
            hinge_axis_local = hingeAxisLocal,
            forearm_rotation_offset = snapshot.ForearmRotationOffset,

            kp_local = new[]
            {
                new KpLocalLabel
                {
                    name = "forearm_tip", local_position = tipLocalPos,
                    group = (int)KeypointGroup.Forearm, derivation = "forearm_fk"
                },
                new KpLocalLabel
                {
                    name = "forearm_mid", local_position = midLocalPos,
                    group = (int)KeypointGroup.Forearm,
                    derivation = "world_midpoint(elbow_hinge,forearm_tip)"
                },
                new KpLocalLabel
                {
                    name = "elbow_hinge", local_position = elbowKpLocalPos,
                    group = (int)KeypointGroup.Base, derivation = "base_static"
                },
            },

            keypoints = kps,
            image_width = frame.Width,
            image_height = frame.Height,
            source = "ble_auto_full",
            trust_flags = (int)snapshot.Trust,
        };
    }

    private void GetSnapshotKeypointsWorld(in RealCaptureSnapshot snapshot,
        out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld)
    {
        tipWorld = KeypointGeometry.ToWorld(
            new DetectorKeypoint3D { localPosition = tipLocalPos, group = KeypointGroup.Forearm },
            snapshot.BasePosition, snapshot.BaseRotation, snapshot.HingeAngleDeg,
            hingePivotLocal, hingeAxisLocal, baseScale,
            snapshot.ForearmRotationOffsetDelta);

        hingeWorld = snapshot.BasePosition
            + snapshot.BaseRotation * Vector3.Scale(elbowKpLocalPos, baseScale);

        // Same definition used to train channel 1: midpoint of the final
        // articulated tip and static elbow keypoint, not an independently
        // articulated local point.
        midWorld = (hingeWorld + tipWorld) * 0.5f;
    }

    /// <summary>
    /// Snapshots the label geometry for the QA overlay. Built here on the main thread
    /// because the worker must not touch live tracking state; when the frame is unlabeled
    /// the keypoints are still projected so the overlay shows WHERE the labeler would
    /// have put them — that is exactly the picture needed to diagnose why it refused.
    /// </summary>
    private Tracking.FullFrameCaptureWriter.QaOverlayInfo BuildQaOverlayInfo(
        CameraFrameData frame, RectInt crop, int index, FrameLabel label,
        in RealCaptureSnapshot snapshot)
    {
        GetSnapshotKeypointsWorld(snapshot, out Vector3 tipW, out Vector3 midW, out Vector3 hingeW);

        Vector2 tipPx = default, midPx = default, hingePx = default;
        bool tipIn = false, midIn = false, hingeIn = false;
        bool tipProjected = snapshot.PriorsValid && ProjectToFrame(tipW, frame, out tipPx, out tipIn);
        bool midProjected = snapshot.PriorsValid && ProjectToFrame(midW, frame, out midPx, out midIn);
        bool hingeProjected = snapshot.PriorsValid && ProjectToFrame(hingeW, frame, out hingePx, out hingeIn);

        return new Tracking.FullFrameCaptureWriter.QaOverlayInfo
        {
            TipX = Mathf.RoundToInt(tipPx.x), TipY = Mathf.RoundToInt(tipPx.y),
            TipProjected = tipProjected, TipVisible = tipProjected && tipIn,
            MidX = Mathf.RoundToInt(midPx.x), MidY = Mathf.RoundToInt(midPx.y),
            MidProjected = midProjected, MidVisible = midProjected && midIn,
            HingeX = Mathf.RoundToInt(hingePx.x), HingeY = Mathf.RoundToInt(hingePx.y),
            HingeProjected = hingeProjected, HingeVisible = hingeProjected && hingeIn,

            CropX = crop.x, CropY = crop.y, CropW = crop.width, CropH = crop.height,
            CropWasFallback = snapshot.CropWasFallback,

            Labeled = label != null,
            AlignmentConfirmed = snapshot.AlignmentConfirmed,
            HingeFresh = snapshot.HingeFresh,
            PriorsValid = snapshot.PriorsValid,
            HingeAngleDeg = snapshot.HingeAngleDeg,
            HingeAngleRaw = snapshot.HingeAngleRaw,
            HingeAgeSeconds = snapshot.HingeAgeSeconds,
            HingeRangeMin = hingeRangeDeg.x,
            HingeRangeMax = hingeRangeDeg.y,
            FrameIndex = index,
            TrustFlags = (int)snapshot.Trust,
        };
    }

    /// <summary>Projects one keypoint to full-frame pixels, marking it invisible rather than
    /// dropping the frame when it falls outside.</summary>
    private KeypointLabel MakeFrameKeypoint(string kpName, Vector3 world, CameraFrameData frame)
    {
        bool ok = ProjectToFrame(world, frame, out Vector2 px, out bool inFrame);
        return new KeypointLabel
        {
            name = kpName,
            x = ok ? Mathf.RoundToInt(px.x) : 0,
            y = ok ? Mathf.RoundToInt(px.y) : 0,
            confidence = (ok && inFrame) ? 1f : 0f,
            visible = ok && inFrame,
        };
    }

    /// <summary>
    /// Projects a world point to full-frame pixel coordinates (top-down, matching the
    /// training label convention). Coordinates are deliberately NOT clamped: an
    /// out-of-frame value records how far outside the arm actually is, which offline
    /// re-cropping and diagnostics both need. <paramref name="inFrame"/> carries the
    /// visibility decision. Returns false only when the point is behind the camera.
    /// </summary>
    private bool ProjectToFrame(Vector3 world, CameraFrameData frame, out Vector2 px, out bool inFrame)
    {
        px = default;
        inFrame = false;

        Vector3 P = frame.CameraToWorld.inverse.MultiplyPoint3x4(world);
        if (P.z <= 0.001f) return false;

        float u = P.x / P.z * frame.Intrinsics.fx + frame.Intrinsics.cx;
        float v = frame.Intrinsics.height - (P.y / P.z * frame.Intrinsics.fy + frame.Intrinsics.cy);

        px = new Vector2(u, v);
        inFrame = u >= 0f && v >= 0f && u < frame.Width && v < frame.Height;
        return true;
    }

    /// <summary>
    /// One session.json per capture run, recording everything the labels depend on but do
    /// not individually carry: device intrinsics, the BLE calibration in force, the model
    /// that was running, and the crop parameters. Without it, a directory of labels cannot
    /// be traced back to the configuration that produced them.
    /// </summary>
    private void WriteSessionManifestOnce(CameraFrameData frame)
    {
        if (sessionManifestWritten || fullFrameDir == null) return;
        sessionManifestWritten = true;

        try
        {
            var telemetry = FindFirstObjectByType<TelemetrySplatAvatarController>();
            var bleCal = FindFirstObjectByType<BleRangeCalibrator>();
            var visionCal = FindFirstObjectByType<VisionBleCalibrator>();

            string json =
                "{\n" +
                $"  \"started_at\": \"{System.DateTime.UtcNow:o}\",\n" +
                $"  \"device\": \"{SystemInfo.deviceModel}\",\n" +
                $"  \"app_version\": \"{Application.version}\",\n" +
                $"  \"schema_version\": 3,\n" +
                $"  \"alignment_confirmed_at_start\": {(AlignmentConfirmed ? "true" : "false")},\n" +
                "  \"intrinsics\": {" +
                $"\"fx\":{frame.Intrinsics.fx:F6},\"fy\":{frame.Intrinsics.fy:F6}," +
                $"\"cx\":{frame.Intrinsics.cx:F6},\"cy\":{frame.Intrinsics.cy:F6}," +
                $"\"width\":{frame.Intrinsics.width},\"height\":{frame.Intrinsics.height}" + "},\n" +
                "  \"crop\": {" +
                $"\"hinge_range_deg\":[{hingeRangeDeg.x:F2},{hingeRangeDeg.y:F2}]," +
                $"\"arc_samples\":{arcSamples},\"crop_padding\":{cropPadding:F3}," +
                $"\"model_input_size\":{modelInputSize}," +
                $"\"half_side_floor_frac\":{ArcCropHalfSideFloorFrac:F2}" + "},\n" +
                "  \"capture\": {" +
                $"\"jpeg_quality\":{captureJpegQuality},\"interval_s\":{captureFullFrameInterval:F3}," +
                $"\"flip_vertically\":{(captureFlipVertically ? "true" : "false")}" + "},\n" +
                $"  \"forearm_rotation_offset\": {(telemetry != null ? FormatVec(telemetry.RotationOffset) : "null")},\n" +
                $"  \"ble_calibration\": {(bleCal != null ? bleCal.ToJson() : "null")},\n" +
                $"  \"vision_calibration\": {(visionCal != null ? visionCal.SessionProfileJson : "null")}\n" +
                "}\n";

            System.IO.File.WriteAllText(System.IO.Path.Combine(fullFrameDir, "session.json"), json);
        }
        catch (Exception e)
        {
            Debug.LogError($"[ForearmKeypointDetector] Failed to write session.json: {e.Message}");
        }
    }

    private static string FormatVec(Vector3 v) => $"{{\"x\":{v.x:F4},\"y\":{v.y:F4},\"z\":{v.z:F4}}}";

    private FrameLabel BuildKinematicLabel(CameraFrameData frame, RectInt crop,
        in RealCaptureSnapshot snapshot)
    {
        GetSnapshotKeypointsWorld(snapshot, out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld);

        if (!ProjectToCrop(tipWorld, frame, crop, out Vector2 tipPx)) return null;
        if (!ProjectToCrop(midWorld, frame, crop, out Vector2 midPx)) return null;
        if (!ProjectToCrop(hingeWorld, frame, crop, out Vector2 hingePx)) return null;

        return new FrameLabel
        {
            hinge_angle_degrees = snapshot.HingeAngleDeg,
            camera_position = frame.CameraToWorld.GetPosition(),
            camera_rotation = frame.CameraToWorld.rotation,
            keypoints = new System.Collections.Generic.List<KeypointLabel>
            {
                new KeypointLabel { name = "forearm_tip", x = Mathf.RoundToInt(tipPx.x),
                    y = Mathf.RoundToInt(tipPx.y), confidence = 1f, visible = true },
                new KeypointLabel { name = "forearm_mid", x = Mathf.RoundToInt(midPx.x),
                    y = Mathf.RoundToInt(midPx.y), confidence = 1f, visible = true },
                new KeypointLabel { name = "elbow_hinge", x = Mathf.RoundToInt(hingePx.x),
                    y = Mathf.RoundToInt(hingePx.y), confidence = 1f, visible = true },
            },
            image_width = modelInputSize,
            image_height = modelInputSize,
            source = "ble_auto",
            // Trust of the most recent COMPLETED detection — a curation hint,
            // not an exact per-capture measurement (inference lags 1-3 frames).
            trust_flags = (int)snapshot.Trust,
        };
    }

    /// <summary>Project a world point into crop-local pixel coordinates at model-input
    /// scale (top-down, matching training labels and the flipPreprocessV=false
    /// heatmap convention). False when behind the camera or outside the crop.</summary>
    private bool ProjectToCrop(Vector3 world, CameraFrameData frame, RectInt crop, out Vector2 cropPx)
    {
        cropPx = default;
        Vector3 P = frame.CameraToWorld.inverse.MultiplyPoint3x4(world);
        if (P.z <= 0.001f) return false;

        float u = P.x / P.z * frame.Intrinsics.fx + frame.Intrinsics.cx;
        float v = frame.Intrinsics.height - (P.y / P.z * frame.Intrinsics.fy + frame.Intrinsics.cy);

        float cx = (u - crop.x) * modelInputSize / crop.width;
        float cy = (v - crop.y) * modelInputSize / crop.height;
        if (cx < 0f || cy < 0f || cx >= modelInputSize || cy >= modelInputSize) return false;

        cropPx = new Vector2(cx, cy);
        return true;
    }

#if UNITY_EDITOR
    /// <summary>
    /// Generate synthetic detections from the projected prior pose.
    /// Each keypoint is projected at the current hinge angle with Gaussian noise.
    /// HingeAngleEstimator should reconstruct the angle exactly (within noise tolerance).
    /// </summary>
    private ForearmDetection EditorSimulate(CameraFrameData frame)
    {
        GetKeypointsWorld(priorHingeAngle, out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld);

        Vector2 Project(Vector3 wp)
        {
            Vector3 P = frame.CameraToWorld.inverse.MultiplyPoint3x4(wp);
            if (P.z <= 0.001f) return Vector2.negativeInfinity;
            float u = P.x / P.z * frame.Intrinsics.fx + frame.Intrinsics.cx;
            float v = frame.Intrinsics.height - (P.y / P.z * frame.Intrinsics.fy + frame.Intrinsics.cy);
            return new Vector2(u, v);
        }

        Vector2 tp = Project(tipWorld);
        Vector2 mp = Project(midWorld);
        Vector2 hp = Project(hingeWorld);

        float nx1 = (UnityEngine.Random.value - 0.5f) * 2f * editorSimNoisePx;
        float ny1 = (UnityEngine.Random.value - 0.5f) * 2f * editorSimNoisePx;
        float nx2 = (UnityEngine.Random.value - 0.5f) * 2f * editorSimNoisePx;
        float ny2 = (UnityEngine.Random.value - 0.5f) * 2f * editorSimNoisePx;
        float nx3 = (UnityEngine.Random.value - 0.5f) * 2f * editorSimNoisePx;
        float ny3 = (UnityEngine.Random.value - 0.5f) * 2f * editorSimNoisePx;

        return new ForearmDetection
        {
            TipPixel = new Vector2(tp.x + nx1, tp.y + ny1),
            TipConfidence = 0.9f,
            MidPixel = new Vector2(mp.x + nx2, mp.y + ny2),
            MidConfidence = 0.9f,
            HingePixel = new Vector2(hp.x + nx3, hp.y + ny3),
            HingeConfidence = 0.9f,
            Intrinsics = frame.Intrinsics,
            CameraToWorld = frame.CameraToWorld,
            CaptureTimestamp = frame.Timestamp,
            DetectionTimeMs = 0f,
            CropRect = new RectInt(0, 0, frame.Width, frame.Height),
            Trust = FrameTrust.ArcCropValid | FrameTrust.CropInDistribution
                  | FrameTrust.PeakTip | FrameTrust.PeakMid
                  | FrameTrust.PeakHinge | FrameTrust.Collinear,
        };
    }
#endif
}

/// <summary>
/// Raw detection from the forearm keypoint detector.
/// Pixel coordinates are in full-frame space (not crop-local).
/// </summary>
public struct ForearmDetection
{
    public Vector2 TipPixel;        // forearm_tip in full-frame pixels
    public float TipConfidence;
    public Vector2 MidPixel;         // forearm_mid in full-frame pixels
    public float MidConfidence;
    public Vector2 HingePixel;       // elbow_hinge (static) in full-frame pixels
    public float HingeConfidence;
    /// <summary>Direct joint-angle regression output from the ONNX model, in degrees.</summary>
    public bool ModelAngleAvailable;
    public float ModelAngleDeg;
    /// <summary>Soft quality derived only from the jointly-trained heatmap peak responses.</summary>
    public float ModelAngleConfidence;
    /// <summary>Mean distance in MODEL-INPUT pixels between the coordinate head's
    /// keypoints_norm (which angle_degrees is derived from) and the heatmap peaks. Low means
    /// the two heads agree; high means the angle is untrustworthy even when
    /// ModelAngleConfidence is high, since that confidence comes from the heatmap peaks and
    /// so cannot see a coordinate-head failure. NaN when the model exports no keypoints_norm
    /// or no keypoint was detected — treated as "no evidence", not as "bad".</summary>
    public float AngleKeypointDisagreementPx;
    public CameraIntrinsics Intrinsics;
    public Matrix4x4 CameraToWorld;
    /// <summary>Capture time of the source camera frame, in Time.realtimeSinceStartup
    /// seconds. NOT the same thing as DetectionTimeMs, which is a duration. Consumers
    /// fusing this detection must age the measurement by
    /// (Time.realtimeSinceStartup - CaptureTimestamp): at the ~100 deg/s sweeps in the
    /// device logs the ~179 ms end-to-end latency is ~18 deg of systematic,
    /// direction-dependent error if the measurement is stamped "now".</summary>
    public float CaptureTimestamp;
    public float DetectionTimeMs;
    public RectInt CropRect;        // model-input crop region in full-frame pixels
    public FrameTrust Trust;        // detector-stage trust flags (estimator adds its own)

    public bool TipValid   => TipConfidence   > 0f;
    public bool MidValid   => MidConfidence   > 0f;
    public bool HingeValid => HingeConfidence > 0f;
    public bool ModelAngleValid => ModelAngleAvailable
        && !float.IsNaN(ModelAngleDeg) && !float.IsInfinity(ModelAngleDeg);
    public bool AnyValid   => TipValid || MidValid || HingeValid;
}
