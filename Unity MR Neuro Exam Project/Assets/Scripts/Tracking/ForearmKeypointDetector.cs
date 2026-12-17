using System;
using System.Collections;
using System.IO;
using System.Threading.Tasks;
using QuestInference;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;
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
public partial class ForearmKeypointDetector : MonoBehaviour
{
    public event Action<ForearmDetection> OnForearmDetected;

    // ── Sentis ──────────────────────────────────────────────────

    [Header("Sentis")]
    [SerializeField] private ModelAsset modelAsset;
    [Tooltip("Sentis backend. GPUCompute is the measured default. CPU (Burst) frees the GPU, " +
             "which on Quest is shared with rendering and was saturated by inference " +
             "(app 72 → ~36 fps); Meta's own PassthroughCameraApiSamples detector defaults to " +
             "CPU. Note the CPU path reads the preprocessed crop back from the GPU synchronously. " +
             "A/B on device with TrackingPerfProbe before changing the default.")]
    [SerializeField] private BackendType inferenceBackend = BackendType.GPUCompute;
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

    // Experiment rig only (headset filming a screen): the base pose describes the physical
    // arm, not the arm on the screen, so the view input and the base-anchored arc/tracked
    // crop are wrong there. ExperimentBridge turns these on; production never sets them.
    /// <summary>Feed the model the all-zeros "no viewpoint" view vector (training's view dropout).</summary>
    [System.NonSerialized] public bool ExperimentIgnoreViewInput;
    /// <summary>Never use the prior-anchored arc/tracked crop: full-view tiles + recovery crop only.</summary>
    [System.NonSerialized] public bool ExperimentDisableArcCrop;

    [Header("Tracked Crop (BlazePose-style)")]
    [Tooltip("While tracking is locked, crop around the predicted hinge angle ± a motion margin " +
             "instead of the whole physical sweep, so the arm fills the network input. Needs a " +
             "model trained on crops of this size (augment.p_recrop in RobotKeypointTraining); " +
             "ft_014 is not and reads crop scale as an angle cue. Off by default.")]
    [SerializeField] private bool enableTrackedCrop = false;
    [Tooltip("Half-width of the hinge window when the arm is still (deg).")]
    [Range(5f, 60f)] [SerializeField] private float trackedCropMinHalfWindowDeg = 15f;
    [Tooltip("Padding around the tracked window's projected bbox (the arc crop uses Crop Padding).")]
    [Range(1.1f, 2.5f)] [SerializeField] private float trackedCropPadding = 1.5f;
    [Tooltip("How far ahead the crop must hold (s): capture-to-result latency plus one detection " +
             "period. 10/24 device: 146 ms + 110 ms.")]
    [Range(0.05f, 1f)] [SerializeField] private float trackedCropHorizonSec = 0.25f;
    [Tooltip("Safety factor on hinge rate × horizon.")]
    [Range(1f, 3f)] [SerializeField] private float trackedCropRateGain = 1.5f;
    [Tooltip("Consecutive strong detections needed before the crop is narrowed.")]
    [Range(1, 20)] [SerializeField] private int trackedCropLockDetections = 3;
    [Tooltip("Force one full-sweep arc crop this often (s), so a wrong lock cannot persist. 0 = never.")]
    [Range(0f, 10f)] [SerializeField] private float trackedCropRefreshSec = 2f;
    [Tooltip("While the tracked crop is locked and BLE is streaming, centre its hinge window on the " +
             "BLE Kalman prediction (BleHingePredictor) at the frame's timestamp instead of the " +
             "vision/EKF prior + finite-difference rate. Falls back to the old behaviour when BLE is absent or stale.")]
    [SerializeField] private bool useBlePredictionForCrop = true;
    [Tooltip("Minimum half-width of the BLE-predicted hinge window (deg).")]
    [Range(2f, 60f)] [SerializeField] private float bleCropMinHalfWindowDeg = 10f;
    [Tooltip("Half-width = this x the predictor's angle sigma (+ rate x residual).")]
    [Range(1f, 6f)] [SerializeField] private float bleCropSigmaK = 3f;
    [Tooltip("Slack (s) on the frame's capture time (receive time minus CaptureLagMs when known, " +
             "else receive time). Widens the BLE window by |rate| x this.")]
    [Range(0f, 0.2f)] [SerializeField] private float bleCropResidualSec = 0.03f;

    /// <summary>Runtime switch (session A/B). Turning it off drops the lock at once.</summary>
    public bool EnableTrackedCrop
    {
        get => enableTrackedCrop;
        set { enableTrackedCrop = value; if (!value) _consecutiveStrongDetections = 0; }
    }

    private int _consecutiveStrongDetections;
    private bool _pendingTrackedCrop;
    private float _lastFullSweepCropTime = float.NegativeInfinity;
    private float _priorHingeRateDegPerSec;
    private float _priorHingeRateTime = -1f;
    private int _trackedCropCount;

    public int MissesBeforeFullViewScan => missesBeforeFullViewScan;
    public int RecoveryCropHoldDetections => recoveryCropHoldDetections;

    /// <summary>
    /// Changes the re-acquisition policy at runtime (session A/B, see
    /// TrackingSessionConditions). Both values are read on every dispatch. A recovery hold
    /// already in progress is cut to the new length, so the old policy cannot run into the
    /// new condition's block.
    /// </summary>
    public void SetRecoveryPolicy(int missesBeforeScan, int holdDetections)
    {
        missesBeforeFullViewScan = Mathf.Clamp(missesBeforeScan, 1, 10);
        recoveryCropHoldDetections = Mathf.Clamp(holdDetections, 1, 60);
        recoveryCropDetectionsRemaining = Mathf.Min(recoveryCropDetectionsRemaining, recoveryCropHoldDetections);
    }

    // ── Dependencies ────────────────────────────────────────────

    [Header("Dependencies")]
    [SerializeField] private CameraFrameProvider cameraProvider;
    [SerializeField] private SparsePoseSolver geometrySource;

    // ── Editor Simulation ──────────────────────────────────────

    [Header("Editor Simulation")]
    [SerializeField] private bool editorSimulate;
    [Range(0f, 5f)] [SerializeField] private float editorSimNoisePx = 1.0f;
    [Tooltip("Editor simulation also emits a direct model angle = gain x prior angle + bias " +
             "+ noise, so vision calibration can be rehearsed end to end and must recover " +
             "the injected gain/bias.")]
    [SerializeField] private bool editorSimModelAngle = true;
    [SerializeField] private float editorSimAngleGain = 1f;
    [SerializeField] private float editorSimAngleBias = 0f;
    [Range(0f, 10f)] [SerializeField] private float editorSimAngleNoiseDeg = 1.5f;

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

    [Tooltip("FALLBACK ONLY — used when probeCaptureOrientation is off or the probe fails. " +
             "Whether to flip readback rows before JPEG encoding. ImageConversion.EncodeArrayToJPG " +
             "treats row 0 as the BOTTOM of the image (Unity texture convention), so a readback " +
             "that is already bottom-up must NOT be flipped. The old default (true) wrote every " +
             "full frame upside-down relative to its labels — v002 needed an offline repair for it.")]
    [SerializeField] private bool captureFlipVertically = false;

    [Tooltip("Measure the readback -> encode row order once per capture session (a marked " +
             "texture through the same blit, AsyncGPUReadback and encoder path) and choose the " +
             "flip from that, instead of trusting a hand-set flag that differs per graphics API.")]
    [SerializeField] private bool probeCaptureOrientation = true;

    [Tooltip("Write QA overlay images showing the label keypoints, arm skeleton, crop rect and " +
             "hinge angle burned into the frame. This is how a misaligned session is caught in " +
             "the first minute rather than after thousands of frames.")]
    [SerializeField] private bool exportRealQaOverlay = true;

    [Tooltip("Write a QA overlay every Nth captured frame. 10 at 10 Hz gives one per second.")]
    [Range(1, 200)] [SerializeField] private int qaEveryNthFrame = 10;

    [Tooltip("Write both hands' tracked joints (world + projected px) and the minimum " +
             "hand-to-keypoint distances into each full-frame label, so frames with the " +
             "trainee's hand on the forearm can be binned and filtered offline. Needs hand " +
             "tracking (not controllers) to record anything.")]
    [SerializeField] private bool recordHandJoints = true;

    [Tooltip("Labeled frames per coverage cell (elevation × view direction × hinge-angle bin) " +
             "before the capture panel marks it done.")]
    [Min(1)] [SerializeField] private int coverageTargetPerCell = 40;

    [Tooltip("Open the second passthrough camera while capturing and save its image with " +
             "every full frame (images_right/), plus its pose and intrinsics in the label's " +
             "stereo block. Data for the stereo pilot; costs a second camera stream only " +
             "during capture.")]
    [SerializeField] private bool captureStereoPairs = false;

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
        // Snapshotted with the pose: the live scale can change after a display scale
        // calibration, and the label must record the one its keypoints were built with.
        public Vector3 BaseScale;
        // Sensor exposure -> frame noticed, NaN when unknown. hinge_age_seconds is measured
        // between notice times, so the angle's true offset from the exposure is age + lag.
        public float CameraLagMs;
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
    private readonly Tracking.CaptureCoverage _coverage = new Tracking.CaptureCoverage();

    /// <summary>Live view × hinge-angle coverage of the current capture session (TMP rich
    /// text), for the capture panel's coverage monitor.</summary>
    public string CaptureCoverageSummary => _coverage.Summary();
    private int fullFrameInFlight;
    private Tracking.FullFrameCaptureWriter fullFrameWriter;
    private bool sessionManifestWritten;
    // One directory per capture run. Both capture roots used to be fixed paths while the
    // frame counter restarted at real_00000 on every launch, so a second run silently
    // overwrote the first run's images, labels and session.json on the headset.
    private string captureSessionId;
    // Per-session orientation decision (see ResolveCaptureFlip).
    private bool? sessionFlipVertically;
    private string sessionReadbackRows = "unprobed";

    // ── Async inference pipeline ────────────────────────────────
    // Inference is dispatched on the camera frame that requests it and the
    // heatmap is collected on a later render frame, so the main thread never
    // blocks on the ~70 ms GPU readback. At most one is in flight.
    private bool _inferPending;

    // ── qinfer engine (Android player only; Sentis stays as the instant fallback) ──
    public enum InferenceEngine { Sentis, Qinfer }
    [Header("Inference engine")]
    [Tooltip("Qinfer: own Vulkan engine, FP32 'ocbtw', frame-spread over qinferChunks frames. " +
        "Used only in Android player builds once its session is ready; the Editor and any " +
        "setup/runtime failure use Sentis.")]
    [SerializeField] private InferenceEngine inferenceEngine = InferenceEngine.Qinfer;
    [SerializeField, Range(1, 12)] private int qinferChunks = 1;
    [Tooltip("When qinfer becomes active, ask the system for the Boost CPU and GPU performance " +
        "level (OVRManager.suggestedCpuPerfLevel / suggestedGpuPerfLevel). The engine's GPU time " +
        "scales with the Adreno clock (456 MHz at the default level vs 640 max). Android player only.")]
    [SerializeField] private bool qinferBoostPerfLevel = true;
    [Tooltip("Main thread blocks up to this long on the qinfer compute task so the result is " +
        "consumed the instant it finishes. On timeout the normal Update/LateUpdate poll takes over.")]
    [SerializeField, Range(5f, 200f)] private float qinferBlockTimeoutMs = 40f;

    // The one place to change engine flags. {0} = tune.json path, {1} = " --chunks N" (empty for K=1,
    // which keeps the single cbInfer path the bench's split K=1 ran).
    private const string QinferOptionsFormat = "--variant ocbtw --precision fp32 --tune {0}{1}";
    private const string QinferUntunedOptions = "--variant ocbtw --precision fp32";

    private enum QinferStage { None, AwaitInput, Running }
    private QinferSession _qSession;
    private Task<QinferSession> _qCreating;
    private Task _qTask;
    private bool _qActive;           // session ready; new dispatches go to qinfer
    private bool _qInFlight;         // the pending inference runs on qinfer
    private QinferStage _qStage;
    // Stopwatch ticks. Written by the worker, read on the main thread only after the task completed.
    private long _qTaskStartTs, _qTaskEndTs;
    private float _qCopyMs;
    private PendingReadback _pendingInput;
    private float[] _qImage, _qView;
    private readonly QinferSession.Output _qOutput = new QinferSession.Output();

    /// <summary>Engine that serves new detections right now.</summary>
    public string ActiveEngineName => (_qActive ? $"qinfer-fp32-ocbtw-k{qinferChunks}" + (_qTuned ? "" : "-untuned") : "sentis")
        + (_selectedModelName != null ? "+" + _selectedModelName : "");
    /// <summary>The qinfer session is live and serving new detections.</summary>
    public bool QinferActive => _qActive;
    private bool _qTuned;

    // Model selection (teacher ft_016 vs the Quest 3 students ft_017 / ft_018). Each model is
    // Resources/ExperimentModels/<name>/ (model.onnx + model_provenance.json) for Sentis. A model
    // with a qinfer export also has StreamingAssets/qinfer/<data dir> (weights.bin/json written by
    // Tools/QuestInference/tools/export_qinfer_weights.py) and, once tuned on the Quest, its own
    // tune file; the engine reads the channel widths from the weights. Without a qinfer export a
    // model runs on Sentis only. Startup: persistentDataPath/model_select.txt (experiment rig),
    // else the scene's modelAsset (defaultModelName). At runtime: RequestModel (ModelSwitchUI).
    public static readonly string[] SwitchableModels = { "ft_016", "ft_017", "ft_018" };
    /// <summary>Models for the leg robot (Sentis only, no qinfer export). Accepted by RequestModel.</summary>
    public static readonly string[] LegModels = { "synth_019" };

    /// <summary>The model list for a limb (what ModelSwitchUI cycles).</summary>
    public static string[] ModelsFor(Limb limb) => limb == Limb.Leg ? LegModels : SwitchableModels;

    /// <summary>qinfer data dir and tune file under StreamingAssets/qinfer/, or null: Sentis only.</summary>
    private static (string data, string tune)? QinferFilesFor(string model)
    {
        switch (model)
        {
            case "ft_016": return ("data", "tune.json");
            case "ft_017": return ("ft_017/data", "ft_017/tune.json");
            case "ft_018": return ("ft_018/data", "ft_018/tune.json");
            case "synth_019": return ("synth_019/data", "synth_019/tune.json");
            default: return null;
        }
    }

    [Tooltip("Name of the scene's modelAsset in SwitchableModels terms (labels, logs, the switch button).")]
    [SerializeField] private string defaultModelName = "ft_016";

    private string _selectedModelName;
    private string _requestedModel;
    private Coroutine _qSetupRoutine;
    private bool _qFilesCopied;

    /// <summary>The model serving detections now (after a requested switch has completed).</summary>
    public string ActiveModelName => _selectedModelName ?? defaultModelName;
    /// <summary>A switch was requested and waits for the in-flight inference to finish.</summary>
    public string PendingModelName => _requestedModel;
    /// <summary>True when the active model has a qinfer export (it may still be on Sentis while
    /// the qinfer session is being created, or on the Editor/PC, where qinfer never runs).</summary>
    public bool ActiveModelHasQinfer => QinferFilesFor(ActiveModelName).HasValue;
    /// <summary>Raised on the main thread after a runtime model switch, and when a qinfer session
    /// for the active model becomes ready or fails.</summary>
    public static event Action<ForearmKeypointDetector> ModelChanged;

    private void ApplyModelSelection()
    {
        string selectPath = Path.Combine(Application.persistentDataPath, "model_select.txt");
        if (!File.Exists(selectPath)) return;
        string name = File.ReadAllText(selectPath).Trim();
        if (name.Length == 0) return;
        if (!LoadModelAsset(name)) return;
        Debug.Log($"[ForearmKeypointDetector] model_select.txt: using '{name}'" +
            (QinferFilesFor(name).HasValue ? "." : " on Sentis (no qinfer export)."));
    }

    private bool LoadModelAsset(string name)
    {
        var alt = Resources.Load<ModelAsset>($"ExperimentModels/{name}/model");
        if (alt == null)
        {
            Debug.LogWarning($"[ForearmKeypointDetector] Resources/ExperimentModels/{name}/model is missing; " +
                $"keeping {ActiveModelName}.");
            return false;
        }
        modelAsset = alt;
        modelProvenance = Resources.Load<TextAsset>($"ExperimentModels/{name}/model_provenance");
        _selectedModelName = name;
        return true;
    }

    /// <summary>Switches every detection to another model. Takes effect once no inference is in
    /// flight (usually the next frame). Returns false for an unknown model. In camdirect mode 3 the
    /// camera thread is detached from the old qinfer session first and attached to the new one.</summary>
    public bool RequestModel(string name)
    {
        if (Array.IndexOf(SwitchableModels, name) < 0 && Array.IndexOf(LegModels, name) < 0)
        {
            Debug.LogWarning($"[ForearmKeypointDetector] Unknown model '{name}'.");
            return false;
        }
        _requestedModel = name == ActiveModelName ? null : name;
        return true;
    }

    private void TrySwitchModel()
    {
        if (_requestedModel == null) return;
        // Mode 3: a request still waiting for a camera frame is dropped (the camera thread is detached below).
        if (CamDirect.Direct && _dirPosted && _qSession != null && _qSession.DirectState != 2)
        {
            try { _qSession.DirectCancel(); } catch { }
            _dirPosted = false;
            _inferPending = false;
        }
        // Wait for the in-flight inference of either engine and for a qinfer session being created.
        if (_inferPending || _qInFlight || _qStage != QinferStage.None || _qCreating != null
            || (_qTask != null && !_qTask.IsCompleted))
            return;
        string name = _requestedModel;
        _requestedModel = null;
        string previous = ActiveModelName;
        var previousAsset = modelAsset;
        var previousProvenance = modelProvenance;
        var previousSelected = _selectedModelName;
        if (!LoadModelAsset(name)) { ModelChanged?.Invoke(this); return; }

        // Tear down the current engines (same order as OnDestroy).
        if (_qSetupRoutine != null) { StopCoroutine(_qSetupRoutine); _qSetupRoutine = null; }
        _qActive = false;
        var oldSession = _qSession;
        _qSession = null;
        if (oldSession != null) CamDirect.UnregisterSession(oldSession);
        DisposeQinferAfter(oldSession, _qTask);
        _qTask = null;
        _pendingHeatmap = default;
        _pendingAngle = default;
        _pendingKpNorm = default;
        _pendingPresence = default;
        _pendingSigma = default;
        _pendingInput = default;
        isInitialized = false;
        worker?.Dispose();
        worker = null;
        if (preprocessRT != null) { preprocessRT.Release(); Destroy(preprocessRT); preprocessRT = null; }
        if (preprocessMat != null) { Destroy(preprocessMat); preprocessMat = null; }

        InitializeModel();
        if (!isInitialized)
        {
            Debug.LogError($"[ForearmKeypointDetector] Model switch to '{name}' failed; restoring '{previous}'.");
            modelAsset = previousAsset;
            modelProvenance = previousProvenance;
            _selectedModelName = previousSelected;
            InitializeModel();
        }
        StartQinferIfAvailable();
        Debug.Log($"[ForearmKeypointDetector] Model switched {previous} -> {ActiveModelName} " +
            $"(Sentis ready={isInitialized}, qinfer export={ActiveModelHasQinfer}). A Calibrate Vision " +
            "fit made with the previous model does not apply to this one.");
        ModelChanged?.Invoke(this);
    }

    private void StartQinferIfAvailable()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        if (isInitialized && inferenceEngine == InferenceEngine.Qinfer && QinferFilesFor(ActiveModelName).HasValue)
            _qSetupRoutine = StartCoroutine(QinferSetup(ActiveModelName));
#endif
    }

    private const string HeatmapOutputName = "heatmaps";
    private const string AngleOutputName = "angle_degrees";
    private const string KeypointsNormOutputName = "keypoints_norm";
    // Optional heads of 2026-10-14+ models (RobotKeypointTraining training_common.ExportWrapper).
    // Bound by name; older models simply lack them and everything below stays inert.
    private const string PresenceOutputName = "presence";
    private const string AngleSigmaOutputName = "angle_sigma_degrees";

    private PendingReadback _pendingHeatmap;
    private PendingReadback _pendingAngle;
    private PendingReadback _pendingKpNorm;
    private PendingReadback _pendingPresence;
    private PendingReadback _pendingSigma;
    private bool _modelHasAngleOutput;
    private bool _modelHasPresenceOutput;
    private bool _modelHasSigmaOutput;
    // Second model input "view" (ModelViewFeatures): crop ray + camera up in the arm-base
    // frame. Fed from the pose prior; all zeros ("not valid") until the prior exists.
    private bool _modelHasViewInput;
    private Tensor<float> _viewTensor;
    private readonly float[] _viewScratch = new float[ModelViewFeatures.Length];
    private bool _pendingViewValid;
    private float[] _presenceScratch;
    private float[] _sigmaScratch;
    // Reused across detections: ReadbackAndClone allocated three CPU tensors plus a
    // fresh heatmap array per detection.
    private float[] _hmScratch;
    private float[] _angleScratch;
    private float[] _kpNormScratch;

    // Persistent model input. A per-detection `new Tensor` allocated a fresh
    // ComputeBuffer on every dispatch, and disposing it queued an extra memcopy
    // dispatch plus its own AsyncGPUReadback just to learn when it could be freed.
    private Tensor<float> _inputTensor;
    private Material cropDisplayMat;

    /// <summary>
    /// One in-flight output readback. Issues its own AsyncGPUReadback on the worker's
    /// compute buffer instead of going through Tensor.ReadbackRequest, because Sentis
    /// only checks <c>request.done</c>, and that flag only refreshes when Unity's
    /// readback manager ticks once per frame. Calling <c>request.Update()</c> while
    /// polling re-checks the GPU fence right away, so a finished inference is not left
    /// sitting until the next frame. Falls back to the Sentis path for non-compute
    /// tensor data.
    /// </summary>
    private struct PendingReadback
    {
        public Tensor<float> Tensor;   // worker-owned; never disposed here
        private AsyncGPUReadbackRequest _request;
        private bool _direct;
        private int _count;

        public bool Active => Tensor != null;

        public static PendingReadback Start(Tensor<float> tensor)
        {
            var p = new PendingReadback { Tensor = tensor, _count = tensor.shape.length };
            if (tensor.dataOnBackend is ComputeTensorData ctd && ctd.buffer != null && p._count > 0)
            {
                p._request = AsyncGPUReadback.Request(ctd.buffer, p._count * sizeof(float), 0);
                p._direct = true;
            }
            else
            {
                tensor.ReadbackRequest();
            }
            return p;
        }

        /// <summary>Blocks until the GPU readback has landed (no-op for the Sentis path, whose
        /// CopyTo is synchronous anyway).</summary>
        public void WaitForCompletion()
        {
            if (_direct && !_request.done) _request.WaitForCompletion();
        }

        public bool Poll()
        {
            if (!_direct) return Tensor.IsReadbackRequestDone();
            if (!_request.done) _request.Update();
            return _request.done;
        }

        /// <summary>Copies the landed data into <paramref name="dst"/>, resizing it only
        /// when the output size changes. False when the GPU readback failed.</summary>
        public bool CopyTo(ref float[] dst)
        {
            if (dst == null || dst.Length != _count) dst = new float[_count];
            if (_direct)
            {
                if (_request.hasError) return false;
                NativeArray<float>.Copy(_request.GetData<float>(), dst, _count);
                return true;
            }
            using (var cpu = Tensor.ReadbackAndClone())
                for (int i = 0; i < _count; i++) dst[i] = cpu[i];
            return true;
        }
    }
    private bool _modelHasKpNormOutput;
    // Non-null whenever the direct model-angle path is unavailable, and why. Surfaced
    // in every throttled detection log so the state is visible per frame, not only in
    // a single startup warning that scrolls away.
    private string _angleUnavailableReason;
    private string _heatmapOutputName = HeatmapOutputName;
    // The prior may change while the GPU readback is in flight.
    private Vector3 _logBasePos, _logBaseScale;
    private Quaternion _logBaseRot;
    private bool _logPriorValid;
    private string _logCropSource, _logCondition;
    private int _logMisses, _logRecoveryRemaining;
    private CameraFrameData _pendingFrame;
    private RectInt _pendingCrop;
    private FrameTrust _pendingTrust;
    private bool _pendingFlip;
    private float _pendingStartTime;
    private int _pendingStartFrame;
    // Render frames from dispatch to collection of the last completed detection.
    // Separates "the GPU is slow" from "the pipeline is N frames deep".
    private int _completedFrames;
    // Newest camera frame that arrived while an inference was in flight.
    private CameraFrameData _latestFrame;
    private bool _hasLatestFrame;

    [Header("Rate Limit")]
    [Tooltip("Maximum inferences per second (0 = unlimited). One inference costs ~30 ms of " +
             "Quest 3 GPU — more than a whole 72 Hz frame — so running back-to-back (~13/s) " +
             "locks the app at the 36 fps half rate and doubles every latency (measured " +
             "2026-10-04 with TrackingPerfProbe). Capped, each inference also starts on a " +
             "freshly arrived camera frame instead of one that waited while the previous " +
             "inference ran, which removes the ~65 ms pre-dispatch wait. Trade-off: fewer " +
             "angle updates per second.")]
    // 12 measured best on-device (TrackingPerfProbe cap sweep, 2026-10-04): e2e 140→67 ms and
    // newest-measurement age 178→117 ms vs unlimited, for 13→10 detections/s. The win is the
    // fresh-frame dispatch (pre-dispatch wait 65→1 ms), not the lower rate.
    // 20 since 2026-12-03 (qinfer + direct camera, render scale fixed at 1.0 by
    // QuestPerformanceSettings): 70–72 fps, 18.5 det/s, sensor→result ~50 ms. Cap 25 dropped
    // the app to ~65 fps and cap 30 collapsed it to ~27 fps as the GPU clock throttled.
    [Min(0f)] [SerializeField] private float maxDetectionsPerSecond = 20f;
    private float _lastDispatchTime = float.NegativeInfinity;

    /// <summary>Runtime access to the cap (0 = unlimited). TrackingPerfProbe sweeps it.</summary>
    public float MaxDetectionsPerSecond
    {
        get => maxDetectionsPerSecond;
        set => maxDetectionsPerSecond = Mathf.Max(0f, value);
    }

    /// <summary>Monotonic counters since start. Consumers take deltas between two reads.</summary>
    public struct PerfTotals
    {
        public int Dispatches, Completions;
        public double SumWaitMs, SumInferMs, SumE2eMs, SumInferFrames;
    }
    private PerfTotals _totals;
    public PerfTotals Totals => _totals;

    /// <summary>True while the rate cap forbids starting another inference.</summary>
    private bool RateLimited =>
        maxDetectionsPerSecond > 0f
        && Time.realtimeSinceStartup - _lastDispatchTime < 1f / maxDetectionsPerSecond;

    [Header("Performance Summary")]
    [Tooltip("Seconds between [TrackingPerf] summary lines in the device log (0 = off). " +
             "Read alongside the VrApi FPS=/App= lines, which carry the GPU frame time. " +
             "Stream both with: adb logcat -v time Unity:I VrApi:I *:S")]
    [SerializeField] private float perfSummaryIntervalSec = 5f;

    /// <summary>
    /// Rolling counters for the [TrackingPerf] summary. Splits capture → result into
    /// the wait before dispatch (frame held while the previous inference was in flight)
    /// and dispatch → collect, so a regression points at one stage instead of one number.
    /// </summary>
    private struct PerfWindow
    {
        public float StartTime;
        public int StartFrame;
        public int CameraFrames;
        public int HeldOverwritten;   // camera frames replaced before they could be dispatched
        public int Dispatches;
        public int Completions;
        public int Emitted;           // completions that produced an OnForearmDetected event
        public float SumInferMs, MaxInferMs;
        public int QCount;            // qinfer completions (copy/compute/collect averages use this)
        public float SumQCopyMs, MaxQCopyMs, SumQComputeMs, MaxQComputeMs, SumQCollectMs, MaxQCollectMs;
        public int SumInferFrames, MaxInferFrames;
        public float SumWaitMs, MaxWaitMs;
        public float SumE2eMs, MaxE2eMs;
        public float SumC2rMs, MaxC2rMs;   // sensor capture -> result consumed on the main thread
        public int C2rCount;
        public float MaxFrameMs;
        public float SumCamLagMs;
        public int CamLagSamples;
        // Jitter: RMS frame-to-frame change. On a still target this is pure wobble.
        // Raw = the network's angle per detection; shown = the fused angle per render frame.
        public float PrevRaw, PrevShown;
        public bool HasPrevRaw, HasPrevShown;
        public double SumSqRawStep, SumSqShownStep;
        public int RawSteps, ShownSteps;
    }
    private PerfWindow _perf;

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
                BeginCaptureSession();
            }

            // Capture owns a camera use-case independent of vision tracking.
            // Turning capture off must not stop a camera still owned by vision.
            if (cameraProvider == null)
                cameraProvider = FindFirstObjectByType<CameraFrameProvider>();
            if (capturePoseFusion == null)
                capturePoseFusion = FindFirstObjectByType<KalmanPoseFusion>();
            if (cameraProvider != null)
            {
                cameraProvider.enabled = value
                    || (capturePoseFusion != null && capturePoseFusion.IsVisionTracking);
                cameraProvider.SetSecondaryCameraActive(value && captureStereoPairs && captureFullFrames);
            }
        }
    }

    // Debug heatmap visualization state
    private Texture2D heatmapVisTex;
    private Color32[] heatmapVisPixels;
    private RenderTexture cropDisplayTex;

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

    /// <summary>When true, camera frames still arrive (and are counted) but no inference is
    /// dispatched. Used by <see cref="Tracking.TrackingPerfProbe"/> to measure the GPU cost of
    /// inference alone while everything else in vision mode keeps running.</summary>
    public bool InferencePaused { get; set; }

    /// <summary>The 192x192 preprocessed crop RT — the RAW model input, still in
    /// normalized tensor space (~[-2,2.5]). NOT directly displayable: binding this to a
    /// RawImage renders mostly-clipped/blown-out colors since UI shaders expect 0..1.
    /// Use <see cref="CropDisplayTexture"/> for a human-viewable de-normalized version.</summary>
    public RenderTexture PreprocessTexture => preprocessRT;

    /// <summary>De-normalized (pixel = normalized*std + mean) copy of the preprocess crop,
    /// safe to display directly. Only rebuilt when <see cref="VisualizeHeatmaps"/> is true.</summary>
    public Texture CropDisplayTexture => CamDirect.Direct && _dirPreviewTex != null ? _dirPreviewTex : cropDisplayTex;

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
        // Hinge rate for the tracked crop's motion margin, from successive priors.
        float now = Time.unscaledTime;
        if (priorsValid && _priorHingeRateTime >= 0f)
            _priorHingeRateDegPerSec = TrackedCropPolicy.UpdateRate(_priorHingeRateDegPerSec,
                priorHingeAngle, hingeAngle, now - _priorHingeRateTime, 0.1f);
        else
            _priorHingeRateDegPerSec = 0f;
        _priorHingeRateTime = now;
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
            - baseRotation * Vector3.Scale(hingePivotLocal, CurrentBaseScale);

        SetPriorPose(basePosition, baseRotation, modelAngle);
        SetLabelingGroundTruth(modelAngle, rawAngle,
            captureTelemetry.LastBleRealtimeTimestamp);
        return true;
    }

    // ── Lifecycle ───────────────────────────────────────────────

    // ── Limb retargeting (arm <-> leg) ──────────────────────────

    private bool _onLeg;
    private bool _alignConfirmedArm, _alignConfirmedLeg;
    private string _armModelBeforeLeg;
    private Vector2 _armHingeRangeDeg;
    private bool _armRangeSaved;

    /// <summary>Copies the detector's arm settings into the arm rig profile (hinge range, active model).</summary>
    public void CaptureRigGeometry(LimbRig rig)
    {
        if (rig == null) return;
        rig.hingeRangeDeg = hingeRangeDeg;
        rig.modelName = ActiveModelName;
    }

    private void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; LimbRigManager.LimbChanging += OnLimbChanging; }
    private void OnDisable() { LimbRigManager.LimbChanged -= OnLimbChanged; LimbRigManager.LimbChanging -= OnLimbChanging; }

    private void OnLimbChanging(Limb from, Limb to)
    {
        // Drop in-flight crop / prior state of the old limb right away.
        ResetTrackingState();
    }

    private void ResetTrackingState()
    {
        InvalidatePriorPose();
        recoveryCrop = null;
        recoveryCropDetectionsRemaining = 0;
        pendingRecoveryCrop = false;
        consecutiveDetectionMisses = 0;
        _consecutiveStrongDetections = 0;
        _pendingTrackedCrop = false;
        _priorHingeRateTime = -1f;
        _priorHingeRateDegPerSec = 0f;
    }

    private void OnLimbChanged(Limb limb)
    {
        var rig = LimbRigManager.ActiveRigOrNull;
        if (rig == null) return;
        bool toLeg = limb == Limb.Leg;
        if (toLeg == _onLeg) return; // startup broadcast of the arm: scene already authored for it

        // The solver must hold the new rig's geometry before we read it (event order is arbitrary).
        if (geometrySource == null) geometrySource = FindFirstObjectByType<SparsePoseSolver>();
        if (geometrySource != null) geometrySource.RetargetTo(rig);

        ResetTrackingState();
        string model;
        if (toLeg)
        {
            // A pending arm switch (model button) counts as the arm model.
            _armModelBeforeLeg = PendingModelName ?? ActiveModelName;
            _armHingeRangeDeg = hingeRangeDeg;
            _armRangeSaved = true;
            hingeRangeDeg = rig.hingeRangeDeg;
            model = rig.modelName;
        }
        else
        {
            if (_armRangeSaved) hingeRangeDeg = _armHingeRangeDeg;
            else hingeRangeDeg = rig.hingeRangeDeg;
            model = !string.IsNullOrEmpty(_armModelBeforeLeg) ? _armModelBeforeLeg : rig.modelName;
        }
        // Alignment confirmation belongs to a limb: park the old limb's, restore the new limb's
        // (a leg capture is never auto-labelled on the strength of an arm alignment).
        if (_onLeg) _alignConfirmedLeg = AlignmentConfirmed; else _alignConfirmedArm = AlignmentConfirmed;
        AlignmentConfirmed = toLeg ? _alignConfirmedLeg : _alignConfirmedArm;
        _onLeg = toLeg;
        // A running capture continues in a NEW session dir (leg_ prefix / arm) so limbs never mix.
        if (fullFrameDir != null || realCaptureDir != null || captureSessionId != null) BeginCaptureSession();
        _coverage.Reset();
        // Geometry caches (pivot/axis/scale/keypoints, capture transforms) follow the new rig.
        LoadGeometry();
        // Always re-request: RequestModel(active) clears a still-pending switch (e.g. a quick
        // leg -> arm round trip would otherwise finish switching the arm to the leg model).
        if (!string.IsNullOrEmpty(model)) RequestModel(model);
        Debug.Log($"[ForearmKeypointDetector] Limb -> {limb}: hingeRange=({hingeRangeDeg.x:F1},{hingeRangeDeg.y:F1}), " +
                  $"model {ActiveModelName} -> {model}, geometryReady={geometryLoaded}." +
                  (CamDirect.Direct && !QinferFilesFor(model ?? ActiveModelName).HasValue ? " WARNING: camdirect mode 3 needs a qinfer export; this model has none, so it produces no detections in mode 3." : ""));
    }

    /// <summary>
    /// (Re)loads everything cached from the geometry source and the active rig's driver: capture
    /// transforms, hinge pivot/axis, base scale, elbow/tip keypoints. Safe to call at runtime.
    /// </summary>
    private void LoadGeometry()
    {
        captureTelemetry = TelemetrySplatAvatarController.Active;
        captureForearmTransform = captureTelemetry != null ? captureTelemetry.splatHingeTransform : null;
        captureGeometryBaseTransform = captureForearmTransform != null ? captureForearmTransform.parent : null;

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
    }

    private void Start()
    {
        if (cameraProvider == null)
            cameraProvider = FindFirstObjectByType<CameraFrameProvider>();

        if (geometrySource == null)
            geometrySource = FindFirstObjectByType<SparsePoseSolver>();

        capturePoseFusion = FindFirstObjectByType<KalmanPoseFusion>();
        LoadGeometry();

        ApplyModelSelection();
        if (modelAsset != null) InitializeModel();

        Debug.Log("[ForearmKeypointDetector] Inference engine: " +
            (inferenceEngine == InferenceEngine.Qinfer
                ? "qinfer requested (Android player only; Sentis until its session is ready)"
                : "Sentis") + $", chunks={qinferChunks}");
        StartQinferIfAvailable();

        if (cameraProvider != null)
            cameraProvider.OnNewFrame += OnNewCameraFrame;

        IsRunning = true;

        // Init real-capture timer so first frame fires immediately
        lastRealCaptureTime = -captureRealInterval;

        Debug.Log($"[ForearmKeypointDetector] Ready (gpuPreprocess={gpuPreprocess}, input={modelInputSize}x{modelInputSize}).");
    }

    private void OnDestroy()
    {
        DirectShutdown();
        if (cameraProvider != null)
            cameraProvider.OnNewFrame -= OnNewCameraFrame;
        // Drop the in-flight readback reference before disposing the worker
        // that owns the tensor it points at.
        _inferPending = false;
        _pendingHeatmap = default;
        _pendingAngle = default;
        _pendingKpNorm = default;
        _pendingPresence = default;
        _pendingSigma = default;
        _pendingInput = default;
        _qActive = false;
        _qInFlight = false;
        if (_qCreating != null)
            _ = _qCreating.ContinueWith(t =>
            {
                if (t.Status == TaskStatus.RanToCompletion) t.Result.Dispose();
                else _ = t.Exception;
            }, TaskScheduler.Default);
        // A running chunk task must finish before its session is destroyed.
        if (_qTask != null)
        {
            try { _qTask.Wait(2000); } catch (Exception) { }
        }
        DisposeQinferAfter(_qSession, _qTask);
        _qSession = null;
        _qTask = null;
        worker?.Dispose();
        _inputTensor?.Dispose();
        _inputTensor = null;
        _viewTensor?.Dispose();
        _viewTensor = null;
        if (preprocessRT != null) { preprocessRT.Release(); Destroy(preprocessRT); }
        if (preprocessMat != null) Destroy(preprocessMat);
        if (cropDisplayMat != null) Destroy(cropDisplayMat);
        if (heatmapVisTex != null) Destroy(heatmapVisTex);
        if (cropDisplayTex != null) { cropDisplayTex.Release(); Destroy(cropDisplayTex); }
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
    /// <summary>True when the loaded model takes the "view" input (ModelViewFeatures).</summary>
    public bool ModelHasViewInput => _modelHasViewInput;
    /// <summary>The view vector fed with the most recent dispatch (all zeros = not valid).
    /// Written into capture labels as view_features.</summary>
    public float[] LastViewFeatures => _viewScratch;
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
            _modelHasPresenceOutput = model.outputs.Exists(o => o.name == PresenceOutputName);
            _modelHasSigmaOutput = model.outputs.Exists(o => o.name == AngleSigmaOutputName);
            _modelHasViewInput = model.inputs.Exists(i => i.name == ModelViewFeatures.InputName);
            _heatmapOutputName = hasNamedHeatmaps ? HeatmapOutputName : model.outputs[0].name;
            Debug.Log($"[ForearmKeypointDetector] Model inputs=[{string.Join(", ", model.inputs.ConvertAll(i => i.name))}] " +
                $"outputs=[{string.Join(", ", model.outputs.ConvertAll(o => o.name))}] " +
                $"view={_modelHasViewInput} presence={_modelHasPresenceOutput} sigma={_modelHasSigmaOutput}");
            if (!hasNamedHeatmaps)
            {
                Debug.LogWarning("[ForearmKeypointDetector] No output named " +
                    $"'{HeatmapOutputName}'; blind-binding the first output " +
                    $"'{_heatmapOutputName}' as heatmaps. Verify the export's output order.");
            }
            CrossCheckProvenanceAgainstGraph(model);
            worker = new Worker(model, inferenceBackend);
            Debug.Log($"[ForearmKeypointDetector] Inference backend: {inferenceBackend}");
            if (Tracking.HeadsetSessionLog.IsRecording)
                Tracking.HeadsetSessionLog.Record("model.csv",
                    "t,model,backend,input_size,heatmap_size,provenance_json",
                    Time.realtimeSinceStartupAsDouble, ActiveModelName, inferenceBackend,
                    modelInputSize, heatmapSize, ModelProvenanceJson);

            if (_modelHasViewInput && _viewTensor == null)
                _viewTensor = new Tensor<float>(new TensorShape(1, ModelViewFeatures.Length),
                    new float[ModelViewFeatures.Length]);
            using (var dummyInput = new Tensor<float>(
                new TensorShape(1, 3, modelInputSize, modelInputSize),
                new float[3 * modelInputSize * modelInputSize]))
            {
                ScheduleModel(dummyInput);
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
        if (CamDirect.Direct) return;           // mode 3 has its own frame path (ForearmKeypointDetector.Direct.cs)
        MaybeDumpMrukFrame(frame);              // camdump.txt colour-parity dump (mode 0), see Direct.cs
        _perf.CameraFrames++;
        if (cameraProvider != null && !float.IsNaN(cameraProvider.LastCameraLagMs))
        {
            _perf.SumCamLagMs += cameraProvider.LastCameraLagMs;
            _perf.CamLagSamples++;
        }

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
            float now = Time.realtimeSinceStartup;
            if (now - lastFullFrameCaptureTime >= captureFullFrameInterval)
            {
                lastFullFrameCaptureTime = now;
                CaptureFullFrame(frame, ComputeArcCrop(frame));
            }
            return;
        }

        if (!isInitialized) return;

#if UNITY_EDITOR
        if (editorSimulate && priorsValid)
        {
            // Same detection-rate cap as real inference, so simulated runs see device-like
            // observation rates (the calibrator's buffers are sized for them).
            if (RateLimited) return;
            _lastDispatchTime = Time.realtimeSinceStartup;
            var sim = EditorSimulate(frame);
            if (Tracking.HeadsetSessionLog.IsRecording)
            {
                SnapshotDetectionContext("EditorSimulation");
                LogDetection(sim, default, null, "simulated", frame.Timestamp, sim.CropRect,
                    false, false, _lastDispatchTime, Time.frameCount);
            }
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
        if (InferencePaused) return;

        if (_inferPending)
        {
            // Capped: never queue. By the time the in-flight inference lands, the cap
            // interval usually hasn't elapsed, and a fresher frame will arrive anyway.
            if (maxDetectionsPerSecond > 0f) return;
            if (_hasLatestFrame) _perf.HeldOverwritten++;
            _latestFrame = frame;
            _hasLatestFrame = true;
            return;
        }

        // Dropped, not held: the next camera frame (~33 ms away) is fresher than this
        // one would be by the time the interval allows a dispatch.
        if (RateLimited) return;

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
        DirectTick();
        TryCompleteInference();
        TrySwitchModel();
        TickPerfSummary();
    }

    private void TickPerfSummary()
    {
        if (perfSummaryIntervalSec <= 0f) return;
        float now = Time.realtimeSinceStartup;
        if (_perf.StartTime <= 0f)
        {
            _perf = new PerfWindow { StartTime = now, StartFrame = Time.frameCount };
            return;
        }
        _perf.MaxFrameMs = Mathf.Max(_perf.MaxFrameMs, Time.unscaledDeltaTime * 1000f);
        if (capturePoseFusion != null && capturePoseFusion.IsVisionTracking)
        {
            float shown = capturePoseFusion.FusedHingeAngle;
            if (_perf.HasPrevShown)
            {
                float step = shown - _perf.PrevShown;
                _perf.SumSqShownStep += step * step;
                _perf.ShownSteps++;
            }
            _perf.PrevShown = shown;
            _perf.HasPrevShown = true;
        }

        float span = now - _perf.StartTime;
        if (span < perfSummaryIntervalSec) return;

        var p = _perf;
        float appFps = (Time.frameCount - p.StartFrame) / span;
        int c = Mathf.Max(p.Completions, 1);
        int d = Mathf.Max(p.Dispatches, 1);
        bool vision = capturePoseFusion != null && capturePoseFusion.IsVisionTracking;
        if (Tracking.HeadsetSessionLog.IsRecording)
            Tracking.HeadsetSessionLog.Record("detector_perf.csv",
                "realtime_s,span_s,app_fps,max_frame_ms,camera_frames,camera_lag_sum_ms,camera_lag_samples,held_overwritten,dispatches,completions,emitted,wait_sum_ms,wait_max_ms,infer_sum_ms,infer_max_ms,infer_frames_sum,infer_frames_max,e2e_sum_ms,e2e_max_ms,condition,backend",
                now, span, appFps, p.MaxFrameMs, p.CameraFrames, p.SumCamLagMs, p.CamLagSamples,
                p.HeldOverwritten, p.Dispatches, p.Completions, p.Emitted, p.SumWaitMs, p.MaxWaitMs,
                p.SumInferMs, p.MaxInferMs, p.SumInferFrames, p.MaxInferFrames, p.SumE2eMs, p.MaxE2eMs,
                TrackingSessionConditions.ActiveLabel, inferenceBackend);
        Debug.Log($"[TrackingPerf] engine={ActiveEngineName} {span:F1}s app={appFps:F1}fps (worst frame {p.MaxFrameMs:F0}ms) " +
            $"cam={p.CameraFrames / span:F1}fps " +
            $"camLag={(p.CamLagSamples > 0 ? (p.SumCamLagMs / p.CamLagSamples).ToString("F0") + "ms" : "n/a")} " +
            $"heldOverwritten={p.HeldOverwritten} | " +
            $"det={p.Completions / span:F1}/s emitted={p.Emitted} | " +
            $"wait avg={p.SumWaitMs / d:F0} max={p.MaxWaitMs:F0}ms | " +
            $"infer avg={p.SumInferMs / c:F0} max={p.MaxInferMs:F0}ms " +
            $"frames avg={(float)p.SumInferFrames / c:F1} max={p.MaxInferFrames} | " +
            (p.QCount > 0
                ? $"qinfer n={p.QCount} copy avg={p.SumQCopyMs / p.QCount:F1} max={p.MaxQCopyMs:F1}ms " +
                  $"compute avg={p.SumQComputeMs / p.QCount:F1} max={p.MaxQComputeMs:F1}ms " +
                  $"collect avg={p.SumQCollectMs / p.QCount:F1} max={p.MaxQCollectMs:F1}ms | "
                : "") +
            $"e2e avg={p.SumE2eMs / c:F0} max={p.MaxE2eMs:F0}ms | " +
            $"jitter raw={(p.RawSteps > 0 ? Math.Sqrt(p.SumSqRawStep / p.RawSteps).ToString("F1") + "°/det" : "n/a")} " +
            $"shown={(p.ShownSteps > 0 ? Math.Sqrt(p.SumSqShownStep / p.ShownSteps).ToString("F2") + "°/frame" : "n/a")} | " +
            $"cap={(maxDetectionsPerSecond > 0f ? maxDetectionsPerSecond.ToString("F0") + "/s" : "off")} " +
            $"vision={(vision ? "on" : "off")} overlay={(VisualizeHeatmaps ? "on" : "off")} " +
            $"capture={(captureRealFrames ? "on" : "off")} cond={TrackingSessionConditions.ActiveLabel} | " +
            $"c2r avg={(p.C2rCount > 0 ? (p.SumC2rMs / p.C2rCount).ToString("F0") : "n/a")} " +
            $"max={(p.C2rCount > 0 ? p.MaxC2rMs.ToString("F0") : "n/a")}ms n={p.C2rCount} " +
            $"src={(CamDirect.Direct ? "direct" : "mruk")}" +
            (CamDirect.Direct ? $" cfg={DirectCfgTag}" : ""));

        _perf = new PerfWindow { StartTime = now, StartFrame = Time.frameCount };
    }

    /// <summary>
    /// Second poll per frame. A readback that lands while this frame's scripts run is
    /// collected here, and the held camera frame dispatched, instead of waiting a whole
    /// frame for the next Update().
    /// </summary>
    private void LateUpdate()
    {
        DirectTick();
        TryCompleteInference();
    }

private void TryCompleteInference()
    {
        if (!_inferPending) return;
        if (CamDirect.Direct) return;   // mode 3: results come from DirectTick (qi_direct_poll)

        if (_qInFlight)
        {
            AdvanceQinfer();
            return;
        }

        if (!_pendingHeatmap.Active)
        {
            _inferPending = false;
            RecordDetectionMiss();
            return;
        }

        if (!_pendingHeatmap.Poll()) return;
        if (_pendingAngle.Active && !_pendingAngle.Poll()) return;
        if (_pendingKpNorm.Active && !_pendingKpNorm.Poll()) return;
        if (_pendingPresence.Active && !_pendingPresence.Poll()) return;
        if (_pendingSigma.Active && !_pendingSigma.Poll()) return;

        _inferPending = false;
        _completedFrames = Time.frameCount - _pendingStartFrame;
        var heatmapReadback = _pendingHeatmap;
        var angleReadback = _pendingAngle;
        var kpNormReadback = _pendingKpNorm;
        var presenceReadback = _pendingPresence;
        var sigmaReadback = _pendingSigma;
        _pendingHeatmap = default; // tensors are worker-owned; disposed by worker.Dispose()
        _pendingAngle = default;
        _pendingKpNorm = default;
        _pendingPresence = default;
        _pendingSigma = default;

        float[] hmData;
        float modelAngleDeg = float.NaN;
        float[] kpNorm = null;
        Vector3 presence = new Vector3(float.NaN, float.NaN, float.NaN);
        float angleSigmaDeg = float.NaN;
        try
        {
            if (!heatmapReadback.CopyTo(ref _hmScratch))
                throw new InvalidOperationException("heatmap GPU readback reported an error");
            hmData = _hmScratch;

            if (angleReadback.Active && angleReadback.CopyTo(ref _angleScratch)
                && _angleScratch.Length > 0)
                modelAngleDeg = _angleScratch[0];

            if (kpNormReadback.Active && kpNormReadback.CopyTo(ref _kpNormScratch)
                && _kpNormScratch.Length >= 6)
                kpNorm = _kpNormScratch;
            if (presenceReadback.Active && presenceReadback.CopyTo(ref _presenceScratch)
                && _presenceScratch.Length >= 3)
                presence = new Vector3(_presenceScratch[0], _presenceScratch[1], _presenceScratch[2]);
            if (sigmaReadback.Active && sigmaReadback.CopyTo(ref _sigmaScratch)
                && _sigmaScratch.Length > 0)
                angleSigmaDeg = _sigmaScratch[0];
        }
        catch (Exception ex)
        {
            if (diagFrame < 3)
                Debug.LogWarning($"[ForearmKeypointDetector] Readback failed: {ex.Message}");
            if (Tracking.HeadsetSessionLog.IsRecording)
                LogDetection(default, default, null, "readback_failed", _pendingFrame.Timestamp,
                    _pendingCrop, pendingFullViewScan, pendingRecoveryCrop, _pendingStartTime, _pendingStartFrame);
            RecordDetectionMiss();
            return;
        }

        FinishInference(hmData, modelAngleDeg, kpNorm, presence, angleSigmaDeg);
    }

    /// <summary>
    /// Engine-independent tail of a completed inference: heatmap/angle/keypoints/presence/
    /// sigma in, detection out. The caller has already cleared _inferPending and set
    /// _completedFrames and consumed its pending readbacks.
    /// </summary>
    private void FinishInference(float[] hmData, float modelAngleDeg, float[] kpNorm,
        Vector3 presence, float angleSigmaDeg)
    {
        var result = BuildDetection(hmData, modelAngleDeg, kpNorm, _pendingFrame, _pendingCrop,
            _pendingTrust, _pendingFlip, _pendingStartTime, out var rawPeaks);
        result.DetectionFrames = _completedFrames;
        result.KeypointPresence = presence;
        result.ModelAngleSigmaDeg = angleSigmaDeg;
        result.ViewInputValid = _modelHasViewInput && _pendingViewValid;
        result.CaptureToResultMs = _pendingFrame.Timestamp > 0f
            ? (Time.realtimeSinceStartup - _pendingFrame.Timestamp) * 1000f
            : result.DetectionTimeMs;
        RecordCaptureToResult(result.CaptureToResultMs);
        LastTrust = result.Trust;
        if (Tracking.HeadsetSessionLog.IsRecording)
            LogDetection(result, rawPeaks, kpNorm, "completed", _pendingFrame.Timestamp,
                _pendingCrop, pendingFullViewScan, pendingRecoveryCrop, _pendingStartTime, _pendingStartFrame);

        _perf.Completions++;
        _perf.SumInferMs += result.DetectionTimeMs;
        _perf.MaxInferMs = Mathf.Max(_perf.MaxInferMs, result.DetectionTimeMs);
        _perf.SumInferFrames += result.DetectionFrames;
        _perf.MaxInferFrames = Mathf.Max(_perf.MaxInferFrames, result.DetectionFrames);
        _perf.SumE2eMs += result.CaptureToResultMs;
        _perf.MaxE2eMs = Mathf.Max(_perf.MaxE2eMs, result.CaptureToResultMs);
        _totals.Completions++;
        _totals.SumInferMs += result.DetectionTimeMs;
        _totals.SumInferFrames += result.DetectionFrames;
        _totals.SumE2eMs += result.CaptureToResultMs;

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
            _consecutiveStrongDetections++;
        }
        else if (_pendingTrackedCrop)
        {
            // A miss on a tracked crop says the narrow window was wrong, not that the arm
            // is gone. Drop the lock so the next dispatch is the full-sweep arc crop, and
            // only count a miss toward the full-view scan if that one fails too.
            _consecutiveStrongDetections = 0;
        }
        else
        {
            _consecutiveStrongDetections = 0;
            RecordDetectionMiss();
        }

        _pendingTrackedCrop = false;
        pendingFullViewScan = false;
        pendingRecoveryCrop = false;

        if (result.ModelAngleValid)
        {
            if (_perf.HasPrevRaw)
            {
                float step = result.ModelAngleDeg - _perf.PrevRaw;
                _perf.SumSqRawStep += step * step;
                _perf.RawSteps++;
            }
            _perf.PrevRaw = result.ModelAngleDeg;
            _perf.HasPrevRaw = true;
        }

        if (result.AnyValid || result.ModelAngleValid)
        {
            _perf.Emitted++;
            OnForearmDetected?.Invoke(result);
        }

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

    // ── qinfer state machine ────────────────────────────────────
    // AwaitInput: preprocessed input tensor is reading back from the GPU. BeginDetect blocks on
    // that readback (frame rate is not a goal, latency is), so normally this stage is left in the
    // same call; the polling path only remains as the fallback if the blocking wait throws.
    // Running: one worker task does SetInput + all chunks back to back + GetOutput; the main
    // thread polls it in Update and LateUpdate and then feeds FinishInference.

    private void AdvanceQinfer(bool waitForInput = false)
    {
        try
        {
            if (_qStage == QinferStage.AwaitInput)
            {
                // A blocking wait right after GL.Flush is the fastest way to get the input on the
                // CPU: the readback lands as soon as the blit + ToTensor finish on the GPU, with
                // no wait for a later frame's poll. If it throws, fall through to polling.
                if (waitForInput)
                {
                    try { _pendingInput.WaitForCompletion(); }
                    catch (Exception ex) { Debug.LogWarning($"[ForearmKeypointDetector] qinfer sync input wait failed ({ex.Message}); polling."); }
                }
                if (!_pendingInput.Poll()) return;
                if (!_pendingInput.CopyTo(ref _qImage))
                    throw new InvalidOperationException("input tensor GPU readback reported an error");
                if (_qImage.Length != QinferSession.ImageLength)
                    throw new InvalidOperationException($"input tensor has {_qImage.Length} floats");
                _pendingInput = default;
                _qCopyMs = (Time.realtimeSinceStartup - _pendingStartTime) * 1000f;

                var session = _qSession;
                int chunks = qinferChunks;
                var image = _qImage;
                var view = _qView;
                var output = _qOutput;
                _qStage = QinferStage.Running;
                _qTask = Task.Run(() =>
                {
                    _qTaskStartTs = System.Diagnostics.Stopwatch.GetTimestamp();
                    if (chunks == 1)
                    {
                        // Same call as the bench's split K=1 ("ocbtw split K=1", 13.9 ms).
                        session.Run(image, view, output);
                    }
                    else
                    {
                        session.SetInput(image, view);
                        for (int i = 0; i < chunks; i++)
                        {
                            bool final = session.RunChunk(i);
                            if (final != (i == chunks - 1))
                                throw new InvalidOperationException("unexpected native chunk completion");
                        }
                        session.GetOutput(output);
                    }
                    _qTaskEndTs = System.Diagnostics.Stopwatch.GetTimestamp();
                });
                return;
            }

            if (_qTask == null || !_qTask.IsCompleted) return;
            var done = _qTask;
            _qTask = null;
            done.GetAwaiter().GetResult(); // rethrows a native failure
            CompleteQinfer();
        }
        catch (Exception ex)
        {
            DropQinfer(ex.Message);
        }
    }

    private void CompleteQinfer()
    {
        _qInFlight = false;
        _qStage = QinferStage.None;
        _inferPending = false;
        _completedFrames = Time.frameCount - _pendingStartFrame;

        // Timing breakdown; recorded before FinishInference, which may dispatch the next frame.
        float tick = 1000f / System.Diagnostics.Stopwatch.Frequency;
        float computeMs = (_qTaskEndTs - _qTaskStartTs) * tick;
        float collectMs = (System.Diagnostics.Stopwatch.GetTimestamp() - _qTaskEndTs) * tick;
        _perf.QCount++;
        _perf.SumQCopyMs += _qCopyMs;       _perf.MaxQCopyMs = Mathf.Max(_perf.MaxQCopyMs, _qCopyMs);
        _perf.SumQComputeMs += computeMs;   _perf.MaxQComputeMs = Mathf.Max(_perf.MaxQComputeMs, computeMs);
        _perf.SumQCollectMs += collectMs;   _perf.MaxQCollectMs = Mathf.Max(_perf.MaxQCollectMs, collectMs);

        var o = _qOutput;
        if (_hmScratch == null || _hmScratch.Length != o.Heatmaps.Length)
            _hmScratch = new float[o.Heatmaps.Length];
        Array.Copy(o.Heatmaps, _hmScratch, o.Heatmaps.Length);

        float modelAngleDeg = _modelHasAngleOutput ? o.AngleDegrees : float.NaN;
        float[] kpNorm = null;
        if (_modelHasKpNormOutput)
        {
            if (_kpNormScratch == null || _kpNormScratch.Length != o.Keypoints.Length)
                _kpNormScratch = new float[o.Keypoints.Length];
            Array.Copy(o.Keypoints, _kpNormScratch, o.Keypoints.Length);
            kpNorm = _kpNormScratch;
        }
        Vector3 presence = _modelHasPresenceOutput
            ? new Vector3(o.Presence[0], o.Presence[1], o.Presence[2])
            : new Vector3(float.NaN, float.NaN, float.NaN);
        float sigma = _modelHasSigmaOutput ? o.AngleSigmaDegrees : float.NaN;

        FinishInference(_hmScratch, modelAngleDeg, kpNorm, presence, sigma);
    }

    /// <summary>Abandons the in-flight qinfer inference, drops the session and stays on Sentis.</summary>
    private void DropQinfer(string reason)
    {
        Debug.LogWarning($"[ForearmKeypointDetector] qinfer failed at runtime ({reason}); " +
            "falling back to Sentis for the rest of the session.");
        _qActive = false;
        _qInFlight = false;
        _qStage = QinferStage.None;
        _pendingInput = default;
        _inferPending = false;
        var task = _qTask;
        var session = _qSession;
        _qTask = null;
        _qSession = null;
        CamDirect.UnregisterSession(session);
        DisposeQinferAfter(session, task);
        RecordDetectionMiss();
    }

    private static void DisposeQinferAfter(QinferSession session, Task task)
    {
        if (session == null) return;
        if (task == null || task.IsCompleted) { session.Dispose(); return; }
        _ = task.ContinueWith(t => { _ = t.Exception; session.Dispose(); }, TaskScheduler.Default);
    }

    /// <summary>Copies the bundled qinfer files out of the APK, then creates the session on a
    /// worker thread. Any failure leaves Sentis in charge.</summary>
    private IEnumerator QinferSetup(string model)
    {
        string source = Application.streamingAssetsPath + "/qinfer/";
        string target = Path.Combine(Application.persistentDataPath, "qinfer");
        // The bundled files of every model are copied once per run (a model switch reuses them).
        string[] files = Array.Empty<string>();
        if (!_qFilesCopied)
        {
        using (var request = UnityWebRequest.Get(source + "files.txt"))
        {
            yield return request.SendWebRequest();
            if (request.result != UnityWebRequest.Result.Success)
            {
                QinferSetupFailed("files.txt " + request.error);
                yield break;
            }
            files = request.downloadHandler.text.Split('\n');
        }
        foreach (var line in files)
        {
            string path = line.Trim();
            if (path.Length == 0) continue;
            using (var request = UnityWebRequest.Get(source + path))
            {
                yield return request.SendWebRequest();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    QinferSetupFailed(path + " " + request.error);
                    yield break;
                }
                try
                {
                    var destination = Path.Combine(target, path);
                    Directory.CreateDirectory(Path.GetDirectoryName(destination));
                    File.WriteAllBytes(destination, request.downloadHandler.data);
                }
                catch (Exception ex)
                {
                    QinferSetupFailed(path + " " + ex.Message);
                    yield break;
                }
            }
        }
        _qFilesCopied = true;
        }

        // Device-side A/B without a rebuild (like camdirect.txt): extra engine flags from
        // persistentDataPath/qinfer_args.txt, e.g. "--queue-priority default" or "--chunks 3".
        // A "--chunks K" there overrides qinferChunks for this session (both engine paths).
        string extra = "";
        string extraArgsPath = Path.Combine(Application.persistentDataPath, "qinfer_args.txt");
        if (File.Exists(extraArgsPath))
        {
            extra = File.ReadAllText(extraArgsPath).Trim();
            var chunkArg = System.Text.RegularExpressions.Regex.Match(extra, @"--chunks\s+(\d+)");
            if (chunkArg.Success)
            {
                qinferChunks = Mathf.Clamp(int.Parse(chunkArg.Groups[1].Value), 1, 12);
                extra = System.Text.RegularExpressions.Regex.Replace(extra, @"--chunks\s+\d+", "").Trim();
            }
            Debug.Log($"[ForearmKeypointDetector] qinfer_args.txt: chunks={qinferChunks} extra='{extra}'");
        }

        int chunks = qinferChunks;
        var modelFiles = QinferFilesFor(model).Value;
        string tunePath = Path.Combine(target, modelFiles.tune);
        bool tuned = File.Exists(tunePath);
        // K=1 omits --chunks (the single cbInfer path, as the bench's split K=1 ran it). A model
        // without a Quest tune file runs the engine's built-in default tiles (slower, same results).
        string chunkOption = chunks > 1 ? " --chunks " + chunks : "";
        // "--split tune" is fatal when the tune file has no split plan (ft_017: every layer is under the
        // 1 ms split target), so pass it only when some layer carries a non-empty "split".
        bool hasSplitPlan = tuned && System.Text.RegularExpressions.Regex.IsMatch(
            File.ReadAllText(tunePath), "\"split\"\\s*:\\s*\"[^\"]+\"");
        string options = tuned
            ? string.Format(QinferOptionsFormat, tunePath, (hasSplitPlan ? " --split tune" : "") + chunkOption)
            : QinferUntunedOptions + chunkOption;
        if (!tuned)
            Debug.LogWarning($"[ForearmKeypointDetector] qinfer: no tune file for {model} ({modelFiles.tune}); " +
                "running untuned default tiles.");
        if (extra.Length > 0) options += " " + extra;
        string data = Path.Combine(target, modelFiles.data), shaders = Path.Combine(target, "shaders");
        _qCreating = Task.Run(() => new QinferSession(data, shaders, options));
        while (!_qCreating.IsCompleted) yield return null;
        try
        {
            var session = _qCreating.GetAwaiter().GetResult();
            _qCreating = null;
            if (session.ChunkCount != chunks)
            {
                session.Dispose();
                throw new InvalidOperationException("native chunk count differs from requested");
            }
            if (ModelViewFeatures.Length != QinferSession.ViewLength)
            {
                session.Dispose();
                throw new InvalidOperationException("view feature length differs from qinfer");
            }
            _qSession = session;
            _qImage = new float[QinferSession.ImageLength];
            _qView = new float[QinferSession.ViewLength];
            _qActive = true;
            _qTuned = tuned;
            _qSetupRoutine = null;
            CamDirect.RegisterSession(session);   // camdirect mode 3 waits for this
            RequestBoostPerfLevel();
            Debug.Log($"[ForearmKeypointDetector] Inference engine: qinfer fp32 ocbtw, model={model} " +
                $"({modelFiles.data}, {(tuned ? "tuned" : "UNTUNED")}), chunks={chunks}, " +
                $"{session.Describe()} (Sentis kept as fallback)");
            ModelChanged?.Invoke(this);
        }
        catch (Exception ex)
        {
            _qCreating = null;
            _qSetupRoutine = null;
            QinferSetupFailed(ex.Message);
            ModelChanged?.Invoke(this);
        }
    }

    /// <summary>Asks the Meta runtime for the highest CPU/GPU level. Nothing else in the project
    /// sets these (OVRModeParms, the only other writer, is not in any scene/prefab). The runtime
    /// may still override the hint (thermal/power management), hence the log of the read-back.</summary>
    private void RequestBoostPerfLevel()
    {
        if (!qinferBoostPerfLevel) return;
#if UNITY_ANDROID && !UNITY_EDITOR
        try
        {
            OVRManager.suggestedGpuPerfLevel = OVRManager.ProcessorPerformanceLevel.Boost;
            OVRManager.suggestedCpuPerfLevel = OVRManager.ProcessorPerformanceLevel.Boost;
            Debug.Log($"[ForearmKeypointDetector] Requested perf levels: GPU=Boost CPU=Boost " +
                $"(read back GPU={OVRManager.suggestedGpuPerfLevel} CPU={OVRManager.suggestedCpuPerfLevel})");
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[ForearmKeypointDetector] Perf level request failed: {ex.Message}");
        }
#endif
    }

    /// <summary>
    /// Consumes the qinfer result the moment the compute task finishes. Called at the very end of
    /// BeginDetect, after the debug/capture work, so that work overlaps the worker's GPU time instead
    /// of delaying it; the task runs on its own Vulkan device/queue and does not care what the main
    /// thread does meanwhile. Blocking here (rather than in LateUpdate) removes the up-to-a-frame
    /// poll gap and keeps the dispatch cheap to reason about. Not called earlier because
    /// FinishInference can re-enter BeginDetect with a held frame, which would overwrite
    /// preprocessRT before the debug/capture code above has read it.
    /// </summary>
    private void BlockForQinferResult()
    {
        var task = _qTask;
        if (task == null || _qStage != QinferStage.Running) return;
        try { task.Wait(Mathf.CeilToInt(qinferBlockTimeoutMs)); }
        catch (Exception) { /* faulted: AdvanceQinfer rethrows it via GetResult and drops to Sentis */ }
        AdvanceQinfer(); // completes if the task finished; otherwise returns and the poll continues
    }

    private void QinferSetupFailed(string reason)
    {
        _qSetupRoutine = null;
        Debug.LogWarning($"[ForearmKeypointDetector] qinfer setup failed ({reason}); using Sentis.");
        ModelChanged?.Invoke(this);
    }

    /// <summary>
    /// Crop selection of BeginDetect (recovery hold, full-view tile scan, arc/tracked/fallback crop),
    /// plus the trust bits and the per-dispatch crop state it owns. Extracted unchanged so the
    /// MRUK path (BeginDetect) and the direct-camera path (camdirect mode 3, which posts the crop
    /// before the frame exists) run the same code, with the same counter side effects.
    /// </summary>
    private RectInt ChooseCrop(CameraFrameData frame, out FrameTrust trust)
    {
        bool useRecoveryCrop = recoveryCrop.HasValue
            && recoveryCropDetectionsRemaining > 0;
        // While the pose prior is valid, alternate full-view tiles with the arc crop
        // instead of scanning full-view exclusively. Exiting full-view required a STRONG
        // detection inside a full-view tile; when the arm is too small there for the
        // network (no elbow peak), that never happened and tracking was locked out of the
        // prior-guided crop for the rest of the session even with a perfect prior.
        bool retryArc = priorsValid && (consecutiveDetectionMisses & 1) == 0;
        bool scanFullView = !useRecoveryCrop && enableFullViewRecovery
            && consecutiveDetectionMisses >= missesBeforeFullViewScan
            && !retryArc;
        if (ExperimentDisableArcCrop && !useRecoveryCrop)
            scanFullView = true;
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

        trust = FrameTrust.None;
        if (!lastCropWasFallback)
        {
            // Every non-fallback path produces a square min(W,H)-or-smaller crop of
            // the live frame, which is what the fine-tune set is made of.
            trust |= FrameTrust.CropInDistribution;
            if (!scanFullView && !useRecoveryCrop)
                trust |= FrameTrust.ArcCropValid;
        }
        if (Tracking.HeadsetSessionLog.IsRecording)
            SnapshotDetectionContext(_lastCropSource);
        pendingFullViewScan = scanFullView;
        pendingRecoveryCrop = useRecoveryCrop;

        return cropRegion;
    }

    /// <summary>Sets the preprocess material's crop/normalisation parameters (shared by BeginDetect and the
    /// camdirect parity check so both use the live settings).</summary>
    private void ConfigurePreprocessMat(RectInt cropRegion, int frameWidth, int frameHeight)
    {
        float uOff = (float)cropRegion.x / frameWidth;
        float vOff = (float)cropRegion.y / frameHeight;
        float uScale = (float)cropRegion.width / frameWidth;
        float vScale = (float)cropRegion.height / frameHeight;

        preprocessMat.SetVector("_Mean", normalizationMean);
        preprocessMat.SetVector("_InvStd", new Vector3(
            1f / normalizationStd.x, 1f / normalizationStd.y, 1f / normalizationStd.z));
        preprocessMat.SetVector("_CropOffset", new Vector2(uOff, vOff));
        preprocessMat.SetVector("_CropScale", new Vector2(uScale, vScale));
        preprocessMat.SetFloat("_LinearToSrgb", linearToSrgbPreprocess ? 1f : 0f);
        // Drives the mip the shader samples, so the crop→model-input downsample
        // area-filters the way the training-time resize does.
        preprocessMat.SetFloat("_TargetSize", modelInputSize);
    }

    /// <summary>
    /// Crop, preprocess and dispatch inference, then request an async readback.
    /// Does not block — the heatmap is collected later by TryCompleteInference().
    /// </summary>
private void BeginDetect(CameraFrameData frame)
    {
        try
        {
            RectInt cropRegion = ChooseCrop(frame, out FrameTrust trust);

            // ── GPU Preprocess ──────────────────────────────────
            ConfigurePreprocessMat(cropRegion, frame.Width, frame.Height);

            RecreatePreprocessRT();

            bool usedFlip = flipPreprocessV;
            SetFlipAndBlit(frame, usedFlip);

            // Safe to overwrite while the previous inference's readback is still landing:
            // only one inference is ever in flight, and GPU commands execute in order.
            if (_inputTensor == null)
                _inputTensor = new Tensor<float>(new TensorShape(1, 3, modelInputSize, modelInputSize));
            TextureConverter.ToTensor(preprocessRT, _inputTensor, new TextureTransform());
            if (_modelHasViewInput)
            {
                // Same base pose the arc crop and FK use. Unknown pose -> all zeros, which
                // is what the model saw for "no viewpoint" in training (view dropout).
                _pendingViewValid = priorsValid && !ExperimentIgnoreViewInput && ModelViewFeatures.Compute(
                    frame.CameraToWorld, frame.Intrinsics, cropRegion, priorWorldRot, _viewScratch);
                if (!_pendingViewValid)
                    System.Array.Clear(_viewScratch, 0, _viewScratch.Length);
                _viewTensor.Upload(_viewScratch);
            }
            PendingReadback heatmapReadback = default, angleReadback = default, kpNormReadback = default;
            PendingReadback presenceReadback = default, sigmaReadback = default;
            bool useQinfer = _qActive && _qSession != null;
            if (useQinfer)
            {
                // The same preprocessed tensor Sentis would get, read back to the CPU; the
                // state machine in AdvanceQinfer takes it from there.
                if (_modelHasViewInput)
                    Array.Copy(_viewScratch, _qView, _qView.Length);
                else
                    Array.Clear(_qView, 0, _qView.Length);
                _pendingInput = PendingReadback.Start(_inputTensor);
            }
            else
            {
            ScheduleModel(_inputTensor);

            var output = worker.PeekOutput(_heatmapOutputName) as Tensor<float>;
            if (output == null)
            {
                RecordDetectionMiss();
                return;
            }
            heatmapReadback = PendingReadback.Start(output);

            if (_modelHasAngleOutput)
            {
                var angleOutput = worker.PeekOutput(AngleOutputName) as Tensor<float>;
                if (angleOutput == null)
                    throw new InvalidOperationException("angle_degrees output disappeared after model initialization.");
                angleReadback = PendingReadback.Start(angleOutput);
            }

            // The coordinate head's own keypoint estimate. angle_degrees is DERIVED from it,
            // so its disagreement with the heatmap peaks is an internal consistency check on
            // the angle that needs no geometry, base pose or anchor — see
            // AngleKeypointDisagreementPx.
            if (_modelHasKpNormOutput)
            {
                var kpNormOutput = worker.PeekOutput(KeypointsNormOutputName) as Tensor<float>;
                if (kpNormOutput != null) kpNormReadback = PendingReadback.Start(kpNormOutput);
            }
            if (_modelHasPresenceOutput && worker.PeekOutput(PresenceOutputName) is Tensor<float> presOut)
                presenceReadback = PendingReadback.Start(presOut);
            if (_modelHasSigmaOutput && worker.PeekOutput(AngleSigmaOutputName) is Tensor<float> sigOut)
                sigmaReadback = PendingReadback.Start(sigOut);
            }

            // Submit the queued GPU work now instead of letting it sit until the
            // end-of-frame flush. Without this the inference does not start until
            // Unity submits the frame, so the readback completes ~2 render frames
            // later than it needs to.
            GL.Flush();

            _pendingHeatmap   = heatmapReadback;
            _pendingAngle     = angleReadback;
            _pendingKpNorm    = kpNormReadback;
            _pendingPresence  = presenceReadback;
            _pendingSigma     = sigmaReadback;
            _pendingFrame     = frame;
            _pendingCrop      = cropRegion;
            _pendingTrust     = trust;
            _pendingFlip      = usedFlip;
            _pendingStartTime = Time.realtimeSinceStartup;
            _pendingStartFrame = Time.frameCount;
            _lastDispatchTime = _pendingStartTime;
            _inferPending     = true;
            _qInFlight        = useQinfer;
            _qStage           = useQinfer ? QinferStage.AwaitInput : QinferStage.None;
            if (useQinfer)
                AdvanceQinfer(waitForInput: true); // input copy blocks; the compute task starts right here

            _perf.Dispatches++;
            _totals.Dispatches++;
            if (frame.Timestamp > 0f)
            {
                float waitMs = (_pendingStartTime - frame.Timestamp) * 1000f;
                _perf.SumWaitMs += waitMs;
                _perf.MaxWaitMs = Mathf.Max(_perf.MaxWaitMs, waitMs);
                _totals.SumWaitMs += waitMs;
            }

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

            if (useQinfer) BlockForQinferResult();
        }
        catch (Exception ex)
        {
            if (diagFrame < 3)
                Debug.LogWarning($"[ForearmKeypointDetector] Inference dispatch failed: {ex.Message}");
            _inferPending = false;
            _qInFlight = false;
            _qStage = QinferStage.None;
            _pendingInput = default;
            _pendingHeatmap = default;
            _pendingAngle = default;
            _pendingKpNorm = default;
            _pendingPresence = default;
            _pendingSigma = default;
            RecordDetectionMiss();
        }
    }

    /// <summary>Runs the model on <paramref name="image"/>, feeding the "view" input too
    /// when the model has one (inputs are bound by name, never by position).</summary>
    private void ScheduleModel(Tensor<float> image)
    {
        if (!_modelHasViewInput)
        {
            worker.Schedule(image);
            return;
        }
        worker.SetInput("image", image);
        worker.SetInput(ModelViewFeatures.InputName, _viewTensor);
        worker.Schedule();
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
        RectInt cropRegion, FrameTrust trust, bool usedFlip, float t0, out DetectionBuilder.Peaks peaks)
    {
        peaks = default;
        try
        {
            int hmLen = heatmapSize * heatmapSize;

            var result = DetectionBuilder.Build(
                hmData, modelAngleDeg, _modelHasAngleOutput, kpNorm,
                frame, cropRegion, trust, usedFlip, DetectionSettings,
                (Time.realtimeSinceStartup - t0) * 1000f, out peaks);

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
                    $"t={(Time.realtimeSinceStartup - t0) * 1000f:F0}ms/{_completedFrames}f " +
                    $"age={(frame.Timestamp > 0f ? (Time.realtimeSinceStartup - frame.Timestamp) * 1000f : 0f):F0}ms{hmStats} " +
                    $"cond={TrackingSessionConditions.ActiveLabel}");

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
                    $"arcCrops={_arcCropCount} trackedCrops={_trackedCropCount} recoveryCrops={_recoveryCropCount} " +
                    $"fullViewScans={_fullViewScanCount} fallbacks={cropFallbackCount} " +
                    $"recovery={missesBeforeFullViewScan}/{recoveryCropHoldDetections} cond={TrackingSessionConditions.ActiveLabel}");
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

    private void SnapshotDetectionContext(string cropSource)
    {
        _logBasePos = priorWorldPos;
        _logBaseRot = priorWorldRot;
        _logBaseScale = CurrentBaseScale;
        _logPriorValid = priorsValid;
        _logCropSource = cropSource;
        _logCondition = TrackingSessionConditions.ActiveLabel;
        _logMisses = consecutiveDetectionMisses;
        _logRecoveryRemaining = recoveryCropDetectionsRemaining;
    }

    private void LogDetection(ForearmDetection r, DetectionBuilder.Peaks peaks, float[] kpNorm, string status,
        float captureTime, RectInt crop, bool fullView, bool recovery, float dispatchTime, int dispatchFrame)
    {
        // Heatmap peaks are in heatmap pixels; result points are full-frame pixels.
        bool hasView = _modelHasViewInput && status != "simulated";
        Tracking.HeadsetSessionLog.Record("detections.csv",
            "capture_notice_realtime_s,dispatch_realtime_s,dispatch_frame,emit_realtime_s,app_frame,status,emitted,crop_x,crop_y,crop_w,crop_h,crop_source,full_view,recovery,misses_at_dispatch,recovery_remaining_at_dispatch,tip_x,tip_y,tip_conf,mid_x,mid_y,mid_conf,hinge_x,hinge_y,hinge_conf,raw_tip_hm_x,raw_tip_hm_y,raw_tip_conf,raw_mid_hm_x,raw_mid_hm_y,raw_mid_conf,raw_hinge_hm_x,raw_hinge_hm_y,raw_hinge_conf,kp_norm_0,kp_norm_1,kp_norm_2,kp_norm_3,kp_norm_4,kp_norm_5,angle_available,angle_deg,angle_conf,angle_sigma_deg,presence_tip,presence_mid,presence_hinge,agreement_px,detection_ms,detection_frames,capture_to_result_ms,condition,backend,view_valid,view_0,view_1,view_2,view_3,view_4,view_5,view_6,view_7,prior_valid,base_x,base_y,base_z,base_qx,base_qy,base_qz,base_qw,base_scale_x,base_scale_y,base_scale_z,trust",
            captureTime, dispatchTime, dispatchFrame, Time.realtimeSinceStartup, Time.frameCount, status,
            status == "simulated" || r.AnyValid || r.ModelAngleValid,
            crop.x, crop.y, crop.width, crop.height, _logCropSource,
            fullView, recovery, _logMisses, _logRecoveryRemaining,
            r.TipPixel.x, r.TipPixel.y, r.TipConfidence, r.MidPixel.x, r.MidPixel.y, r.MidConfidence,
            r.HingePixel.x, r.HingePixel.y, r.HingeConfidence,
            peaks.TipX, peaks.TipY, peaks.RawTipConf, peaks.MidX, peaks.MidY, peaks.RawMidConf,
            peaks.HingeX, peaks.HingeY, peaks.RawHingeConf,
            kpNorm != null ? kpNorm[0] : float.NaN, kpNorm != null ? kpNorm[1] : float.NaN,
            kpNorm != null ? kpNorm[2] : float.NaN, kpNorm != null ? kpNorm[3] : float.NaN,
            kpNorm != null ? kpNorm[4] : float.NaN, kpNorm != null ? kpNorm[5] : float.NaN,
            r.ModelAngleAvailable, r.ModelAngleDeg, r.ModelAngleConfidence, r.ModelAngleSigmaDeg,
            r.KeypointPresence.x, r.KeypointPresence.y, r.KeypointPresence.z, r.AngleKeypointDisagreementPx,
            r.DetectionTimeMs, r.DetectionFrames, r.CaptureToResultMs, _logCondition,
            inferenceBackend, hasView && _pendingViewValid,
            hasView ? _viewScratch[0] : float.NaN, hasView ? _viewScratch[1] : float.NaN,
            hasView ? _viewScratch[2] : float.NaN, hasView ? _viewScratch[3] : float.NaN,
            hasView ? _viewScratch[4] : float.NaN, hasView ? _viewScratch[5] : float.NaN,
            hasView ? _viewScratch[6] : float.NaN, hasView ? _viewScratch[7] : float.NaN,
            _logPriorValid, _logBasePos.x, _logBasePos.y, _logBasePos.z,
            _logBaseRot.x, _logBaseRot.y, _logBaseRot.z, _logBaseRot.w,
            _logBaseScale.x, _logBaseScale.y, _logBaseScale.z, (int)r.Trust);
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
        ArcCropSolver.Input input = BuildArcCropInput(frame);
        bool locked = TrackedCropPolicy.IsLocked(enableTrackedCrop, priorsValid,
            _consecutiveStrongDetections, trackedCropLockDetections,
            Time.unscaledTime - _lastFullSweepCropTime, trackedCropRefreshSec);
        Vector2 window = hingeRangeDeg;
        bool bleWindow = false;
        if (locked)
        {
            var blePred = BleHingePredictor.Instance;
            // The image shows the arm at SENSOR capture, ~55-60 ms before frame.Timestamp
            // (receive time) on Quest; ask BLE for that instant when the lag is known.
            float lagSec = frame.CaptureLagMs > 0f && frame.CaptureLagMs < 300f ? frame.CaptureLagMs * 0.001f : 0f;
            if (useBlePredictionForCrop && blePred != null
                && blePred.TryPredictAt(frame.Timestamp - lagSec, out float bleAngle, out float bleRate, out float bleSigma))
            {
                window = TrackedCropPolicy.HingeWindowFromPrediction(bleAngle, bleSigma, bleRate,
                    bleCropMinHalfWindowDeg, bleCropSigmaK, bleCropResidualSec, hingeRangeDeg);
                bleWindow = true;
            }
            else
            {
                window = TrackedCropPolicy.HingeWindow(priorHingeAngle, _priorHingeRateDegPerSec,
                    trackedCropMinHalfWindowDeg, trackedCropHorizonSec, trackedCropRateGain, hingeRangeDeg);
            }
        }
        // A failed narrow window falls back to the full sweep in this frame, not to the
        // last crop rect (see TrackedCropPolicy.Solve).
        var solved = TrackedCropPolicy.Solve(input, locked, window, trackedCropPadding,
            out bool tracked, out bool trackedFailed);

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

        if (tracked)
        {
            _lastCropSource = bleWindow ? "Tracked(BLE)" : "Tracked";
            _trackedCropCount++;
        }
        else
        {
            _lastCropSource = trackedFailed ? "Arc(tracked-failed)" : "Arc";
            _arcCropCount++;
            _lastFullSweepCropTime = Time.unscaledTime;
        }
        _pendingTrackedCrop = tracked;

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
    ///
    /// Done on the GPU. This used to ReadPixels + GetPixels/SetPixels + Apply on every
    /// detection, and ReadPixels blocks the main thread until the GPU has drained, so
    /// opening the debug overlay stalled every detection cycle it was meant to observe.
    /// The preprocess shader computes (x - mean) * invStd, so feeding it
    /// mean' = -mean/std and invStd' = std over the full preprocessRT yields
    /// x * std + mean.
    /// </summary>
    private void UpdateCropDisplayTexture()
    {
        if (preprocessMat == null || preprocessRT == null) return;

        if (cropDisplayTex == null || cropDisplayTex.width != modelInputSize)
        {
            if (cropDisplayTex != null) { cropDisplayTex.Release(); Destroy(cropDisplayTex); }
            cropDisplayTex = new RenderTexture(modelInputSize, modelInputSize, 0, RenderTextureFormat.ARGBHalf)
            {
                filterMode = FilterMode.Bilinear,
                name = "ForearmCropDisplay"
            };
            cropDisplayTex.Create();
        }
        if (cropDisplayMat == null)
            cropDisplayMat = new Material(preprocessMat.shader);

        cropDisplayMat.SetVector("_Mean", new Vector3(
            -normalizationMean.x / normalizationStd.x,
            -normalizationMean.y / normalizationStd.y,
            -normalizationMean.z / normalizationStd.z));
        cropDisplayMat.SetVector("_InvStd", normalizationStd);
        cropDisplayMat.SetVector("_CropOffset", Vector2.zero);
        cropDisplayMat.SetVector("_CropScale", Vector2.one);
        cropDisplayMat.SetFloat("_LinearToSrgb", 0f);
        cropDisplayMat.SetFloat("_FlipV", 0f);
        cropDisplayMat.SetFloat("_TargetSize", modelInputSize); // same size → mip 0
        Graphics.Blit(preprocessRT, cropDisplayTex, cropDisplayMat);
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
    /// Starts a new capture session directory on the next captured frame. Called each time
    /// capture is switched on, so every run gets its own session.json describing the
    /// calibration in force for it (a recalibration between runs would otherwise leave the
    /// first run's manifest describing frames it never saw). Frame counters keep running
    /// for the HUD; stems only need to be unique within a session directory.
    /// </summary>
    private void BeginCaptureSession()
    {
        captureSessionId = null;
        fullFrameDir = null;
        realCaptureDir = null;
        sessionManifestWritten = false;
        sessionFlipVertically = null;
        sessionReadbackRows = "unprobed";
    }

    /// <summary>
    /// Decides whether full-frame readbacks must be row-flipped before JPEG encoding, by
    /// measurement. A small texture whose TOP half is white (Unity rows are bottom-up, so
    /// the high rows) goes through the same Graphics.Blit into a render texture of the
    /// frame's format and the same AsyncGPUReadback. EncodeArrayToJPG writes buffer row 0
    /// as the image BOTTOM, so the readback needs a flip only if it comes back top-down.
    ///
    /// Why measure: the hand-set flag was true, which inverted every frame against its
    /// labels on Quest (v002 needed an offline "repair") and on the Editor's D3D12 path
    /// (measured 2026-10-13: label y=312, pixel y=648 = 960-312). And the QA overlay could
    /// not reveal it — it was drawn into the same inverted buffer, so its markers still sat
    /// on the arm; only its upside-down text gave it away.
    ///
    /// What it cannot see: a source texture that is itself stored upside-down in Unity UV.
    /// The QA overlay (now drawn in final-image orientation) is the check for that.
    /// Blocks the main thread once per session for one tiny readback.
    /// </summary>
    private bool ResolveCaptureFlip(Texture frameTexture)
    {
        if (sessionFlipVertically.HasValue) return sessionFlipVertically.Value;
        sessionFlipVertically = captureFlipVertically;
        if (!probeCaptureOrientation)
        {
            sessionReadbackRows = "not_probed";
            return captureFlipVertically;
        }

        const int size = 16;
        Texture2D marked = null;
        RenderTexture rt = null;
        try
        {
            marked = new Texture2D(size, size, TextureFormat.RGBA32, false);
            var px = new Color32[size * size];
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    px[y * size + x] = y >= size / 2
                        ? new Color32(255, 255, 255, 255)
                        : new Color32(0, 0, 0, 255);
            marked.SetPixels32(px);
            marked.Apply(false);

            var desc = frameTexture is RenderTexture frameRt
                ? frameRt.descriptor
                : new RenderTextureDescriptor(size, size, RenderTextureFormat.ARGB32, 0);
            desc.width = size;
            desc.height = size;
            desc.useMipMap = false;
            desc.autoGenerateMips = false;
            desc.mipCount = 1;
            desc.depthBufferBits = 0;
            desc.msaaSamples = 1;
            rt = RenderTexture.GetTemporary(desc);
            Graphics.Blit(marked, rt);

            var request = AsyncGPUReadback.Request(rt, 0, TextureFormat.RGBA32);
            request.WaitForCompletion();
            if (request.hasError)
            {
                sessionReadbackRows = "probe_failed";
            }
            else
            {
                var data = request.GetData<byte>();
                int firstRow = data[(size / 2) * 4];                       // row 0, mid column, R
                int lastRow = data[((size - 1) * size + size / 2) * 4];     // last row
                if (firstRow < 64 && lastRow > 192)
                {
                    sessionReadbackRows = "bottom_up";
                    sessionFlipVertically = false;
                }
                else if (firstRow > 192 && lastRow < 64)
                {
                    sessionReadbackRows = "top_down";
                    sessionFlipVertically = true;
                }
                else
                {
                    sessionReadbackRows = $"inconclusive({firstRow},{lastRow})";
                }
            }
        }
        catch (Exception e)
        {
            sessionReadbackRows = "probe_failed";
            Debug.LogWarning($"[ForearmKeypointDetector] Capture orientation probe failed: {e.Message}");
        }
        finally
        {
            if (rt != null) RenderTexture.ReleaseTemporary(rt);
            if (marked != null) Destroy(marked);
        }

        bool flip = sessionFlipVertically.Value;
        string msg = $"[ForearmKeypointDetector] Capture orientation: readback rows {sessionReadbackRows} " +
            $"on {SystemInfo.graphicsDeviceType} -> flip_vertically={flip}" +
            (flip != captureFlipVertically ? $" (overrides serialized {captureFlipVertically})" : "");
        if (sessionReadbackRows == "bottom_up" || sessionReadbackRows == "top_down") Debug.Log(msg);
        else Debug.LogWarning(msg + " — using the serialized fallback; check the QA overlays.");
        return flip;
    }

    /// <summary>"arm" or "leg": the limb the pipeline is retargeted to (labels, session names).</summary>
    private string CurrentLimbTag => _onLeg ? "leg" : "arm";

    // Leg runs get a "leg_" prefix so the training-side ingest (which scans session_* dirs) can
    // never mix limbs; arm names are unchanged.
    private string CaptureSessionId =>
        captureSessionId ??= $"{(_onLeg ? "leg_" : "")}session_{DateTime.Now:yyyyMMdd_HHmmss}";

    private string SessionCaptureDir(string root) =>
        System.IO.Path.Combine(Application.persistentDataPath, root, CaptureSessionId);

    /// <summary>
    /// Capture a de-normalized preprocess crop for real-domain fine-tuning.
    /// Saves the PNG to persistentDataPath/real_captures/images/ and — when a fresh
    /// BLE hinge angle is available — a matching label JSON (same FrameLabel schema
    /// as the synthetic generator) to real_captures/labels/, with keypoints projected
    /// from the current trusted physical geometry pose + BLE angle via forward kinematics
    /// using the capture-time camera. Every tracked session with the BLE sensor
    /// attached becomes labeled training data with no manual annotation.
    /// Pull with: adb pull /storage/emulated/0/Android/data/com.unity.anon.mrneuroarm/files/real_captures/  (one session_yyyyMMdd_HHmmss/ per capture run)
    /// </summary>
    private void CaptureFrameForLabeling(CameraFrameData frame, RectInt crop)
    {
        if (realCaptureDir == null)
        {
            realCaptureDir = SessionCaptureDir("real_captures");
            Tracking.HeadsetSessionLog.RecordArtifact("capture_crops", realCaptureDir);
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
            label.capture_session = CaptureSessionId;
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
    /// Pull with: adb pull /storage/emulated/0/Android/data/&lt;package&gt;/files/real_captures_full/  (one session_yyyyMMdd_HHmmss/ per capture run)
    /// </summary>
    private void CaptureFullFrame(CameraFrameData frame, RectInt crop)
    {
        if (frame.FrameTexture == null) return;

        if (fullFrameDir == null)
        {
            fullFrameDir = SessionCaptureDir("real_captures_full");
            Tracking.HeadsetSessionLog.RecordArtifact("capture", fullFrameDir);
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "images"));
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "labels"));
            System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "qa"));
            if (captureStereoPairs)
                System.IO.Directory.CreateDirectory(System.IO.Path.Combine(fullFrameDir, "images_right"));
            Debug.Log($"[ForearmKeypointDetector] Full-frame capture dir: {fullFrameDir}");
            _coverage.Reset();
            _coverage.TargetPerCell = coverageTargetPerCell;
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

        bool flipRows = ResolveCaptureFlip(frame.FrameTexture);
        WriteSessionManifestOnce(frame);

        // Built NOW: the pose and intrinsics belong to this frame and are not valid by
        // the time the readback completes.
        int index = fullFrameCount++;
        string stem = $"real_{index:D5}";
        string imagePath = System.IO.Path.Combine(fullFrameDir, "images", stem + ".jpg");

        RealCaptureSnapshot snapshot = SnapshotRealCapture(frame);
        FrameLabel label = BuildFullFrameLabel(frame, crop, index, stem + ".jpg", snapshot);
        if (label != null && recordHandJoints)
            AttachHandJoints(label, frame, snapshot);
        if (label != null)
        {
            GetSnapshotKeypointsWorld(snapshot, out _, out _, out Vector3 elbowW);
            _coverage.Add(frame.CameraToWorld.GetPosition(), elbowW,
                snapshot.BaseRotation * Vector3.Scale(hingeAxisLocal, snapshot.BaseScale),
                snapshot.HingeAngleDeg, hingeRangeDeg, label.min_hand_dist_forearm_m);
        }
        // Second camera: decide now, while its RT still holds the frame paired with this one.
        bool stereo = captureStereoPairs && cameraProvider != null && cameraProvider.SecondaryReady
            && cameraProvider.SecondaryFrameRT != null;
        string rightRel = stereo ? "images_right/" + stem + ".jpg" : null;
        if (label != null)
            label.stereo = stereo ? BuildStereoLabel(frame, rightRel) : new StereoLabel { valid = false };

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
                    flipRows, qaPath, qaInfo))
            {
                fullFrameWriter.ReturnBuffer(buf);
            }
        });

        if (stereo)
        {
            RenderTexture rightRT = cameraProvider.SecondaryFrameRT;
            int rw = rightRT.width, rh = rightRT.height;
            string rightPath = System.IO.Path.Combine(fullFrameDir, rightRel);
            fullFrameInFlight++;
            UnityEngine.Rendering.AsyncGPUReadback.Request(rightRT, 0, TextureFormat.RGBA32, request =>
            {
                fullFrameInFlight--;
                if (request.hasError) return;
                var src = request.GetData<byte>();
                byte[] rbuf = fullFrameWriter.RentBuffer(src.Length);
                src.CopyTo(rbuf);
                // Same readback/encode path as the primary, so the same row order.
                if (!fullFrameWriter.TryEnqueue(rbuf, rw, rh, rightPath, null, null, flipRows))
                    fullFrameWriter.ReturnBuffer(rbuf);
            });
        }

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
            BaseScale = CurrentBaseScale,
            CameraLagMs = cameraProvider != null ? cameraProvider.LastCameraLagMs : float.NaN,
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
            limb = CurrentLimbTag,
            model_name = ActiveModelName,
            schema_version = 2,
            capture_session = CaptureSessionId,
            frame_index = index,
            image_file = imageFile,
            timestamp = frame.Timestamp,

            hinge_angle_degrees = snapshot.HingeAngleDeg,
            hinge_angle_raw = snapshot.HingeAngleRaw,
            hinge_source = "ble",
            hinge_age_seconds = snapshot.HingeAgeSeconds,
            camera_lag_ms = float.IsNaN(snapshot.CameraLagMs) ? -1f : snapshot.CameraLagMs,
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
            view_features = BuildViewFeaturesLabel(frame, crop, snapshot),
            base_scale = snapshot.BaseScale,
            hinge_pivot_local = hingePivotLocal,
            hinge_axis_local = hingeAxisLocal,
            forearm_rotation_offset = snapshot.ForearmRotationOffset,
            forearm_rotation_offset_delta = snapshot.ForearmRotationOffsetDelta,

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
            hingePivotLocal, hingeAxisLocal, snapshot.BaseScale,
            snapshot.ForearmRotationOffsetDelta);

        hingeWorld = snapshot.BasePosition
            + snapshot.BaseRotation * Vector3.Scale(elbowKpLocalPos, snapshot.BaseScale);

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
    /// <summary>
    /// Records both hands' joints into the label and summarises how close they are to each
    /// labelled keypoint — the occlusion evidence the label otherwise lacks.
    /// </summary>
    private void AttachHandJoints(FrameLabel label, CameraFrameData frame, in RealCaptureSnapshot snapshot)
    {
        var hands = Tracking.HandJointSampler.Sample();
        label.hands = new HandJointsLabel[hands.Count];
        label.hands_timing = "sampled_at_frame_notice_after_camera_lag";

        GetSnapshotKeypointsWorld(snapshot, out Vector3 tipW, out _, out Vector3 hingeW);
        Vector2 tipPx = new Vector2(label.keypoints[0].x, label.keypoints[0].y);
        Vector2 midPx = new Vector2(label.keypoints[1].x, label.keypoints[1].y);
        Vector2 hingePx = new Vector2(label.keypoints[2].x, label.keypoints[2].y);

        float dTip = float.PositiveInfinity, dMid = float.PositiveInfinity;
        float dHinge = float.PositiveInfinity, dForearm = float.PositiveInfinity;
        for (int h = 0; h < hands.Count; h++)
        {
            var src = hands[h];
            var dst = new HandJointsLabel
            {
                hand = src.IsLeft ? "left" : "right",
                tracked = src.Tracked,
                high_confidence = src.HighConfidence,
                joints_world = src.Joints ?? System.Array.Empty<Vector3>(),
            };
            dst.joints_px = new Vector2[dst.joints_world.Length];
            for (int j = 0; j < dst.joints_world.Length; j++)
            {
                bool ok = ProjectToFrame(dst.joints_world[j], frame, out Vector2 px, out _);
                dst.joints_px[j] = ok ? px : new Vector2(-1f, -1f);
                if (!ok) continue;
                dTip = Mathf.Min(dTip, Vector2.Distance(px, tipPx));
                dMid = Mathf.Min(dMid, Vector2.Distance(px, midPx));
                dHinge = Mathf.Min(dHinge, Vector2.Distance(px, hingePx));
            }
            if (src.Tracked)
                dForearm = Mathf.Min(dForearm,
                    Tracking.HandJointSampler.MinDistanceToSegment(src.Joints, hingeW, tipW));
            label.hands[h] = dst;
        }

        label.min_hand_dist_tip_px = float.IsInfinity(dTip) ? -1f : dTip;
        label.min_hand_dist_mid_px = float.IsInfinity(dMid) ? -1f : dMid;
        label.min_hand_dist_hinge_px = float.IsInfinity(dHinge) ? -1f : dHinge;
        label.min_hand_dist_forearm_m = float.IsInfinity(dForearm) ? -1f : dForearm;
    }

    private StereoLabel BuildStereoLabel(CameraFrameData frame, string imageRel)
    {
        Matrix4x4 rel = cameraProvider.PrimaryToSecondary;
        Matrix4x4 c2w = frame.CameraToWorld * rel;
        CameraIntrinsics si = cameraProvider.SecondaryIntrinsics;
        return new StereoLabel
        {
            valid = true,
            camera = cameraProvider.SecondaryCameraName,
            image_file = imageRel,
            camera_to_world_m = RowMajor(c2w),
            primary_to_secondary_m = RowMajor(rel),
            extrinsic_samples = cameraProvider.StereoRelSamples,
            baseline_m = cameraProvider.StereoBaselineM,
            intrinsics = new IntrinsicsLabel
            {
                fx = si.fx, fy = si.fy, cx = si.cx, cy = si.cy, width = si.width, height = si.height,
            },
            timestamp_offset_ms = cameraProvider.SecondaryTimeOffsetMs,
        };
    }

    /// <summary>The model view vector for this label (parity copy for view_features.py).</summary>
    private static float[] BuildViewFeaturesLabel(CameraFrameData frame, RectInt crop,
        in RealCaptureSnapshot snapshot)
    {
        var v = new float[ModelViewFeatures.Length];
        return snapshot.PriorsValid && ModelViewFeatures.Compute(
            frame.CameraToWorld, frame.Intrinsics, crop, snapshot.BaseRotation, v)
            ? v : System.Array.Empty<float>();
    }

    private static float[] RowMajor(Matrix4x4 m)
    {
        var a = new float[16];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                a[r * 4 + c] = m[r, c];
        return a;
    }

    private KeypointLabel MakeFrameKeypoint(string kpName, Vector3 world, CameraFrameData frame)
    {
        bool ok = ProjectToFrame(world, frame, out Vector2 px, out bool inFrame);
        return new KeypointLabel
        {
            name = kpName,
            x = ok ? px.x : 0f,
            y = ok ? px.y : 0f,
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
            var telemetry = TelemetrySplatAvatarController.Active;
            var bleCal = FindFirstObjectByType<BleRangeCalibrator>();
            var visionCal = FindFirstObjectByType<VisionBleCalibrator>();

            string json =
                "{\n" +
                $"  \"started_at\": \"{System.DateTime.UtcNow:o}\",\n" +
                $"  \"capture_session\": \"{CaptureSessionId}\",\n" +
                $"  \"limb\": \"{CurrentLimbTag}\",\n" +
                $"  \"model_name\": \"{ActiveModelName}\",\n" +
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
                $"\"flip_vertically\":{(sessionFlipVertically ?? captureFlipVertically ? "true" : "false")}," +
                $"\"readback_rows\":\"{sessionReadbackRows}\"," +
                // Readback row order depends on the API and on the source texture: the
                // flip is verified for the Quest passthrough path (Vulkan), and is measured
                // to INVERT the image against its labels for Editor frames on D3D. Recorded
                // so offline tooling can refuse a session from an unverified chain.
                $"\"graphics_api\":\"{SystemInfo.graphicsDeviceType}\"," +
                $"\"uv_starts_at_top\":{(SystemInfo.graphicsUVStartsAtTop ? "true" : "false")}," +
                $"\"editor\":{(Application.isEditor ? "true" : "false")}" + "},\n" +
                $"  \"forearm_rotation_offset\": {(telemetry != null ? FormatVec(telemetry.RotationOffset) : "null")},\n" +
                $"  \"arm_geometry\": {ArmGeometryJson(telemetry)},\n" +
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

    // The space before the closing "}}" is load-bearing. Without it Mono/IL2CPP's
    // composite-format parser reads "{v.z:F4}}}" as format "F4}" and emits the literal
    // text `"z":F4}`, which made every session.json invalid JSON (rebuild_real_dataset.py
    // json.loads failed; v002's file had to be repaired by hand). .NET Core parses it
    // correctly, so the bug only shows on device.
    private static string FormatVec(Vector3 v) => $"{{\"x\":{v.x:F4},\"y\":{v.y:F4},\"z\":{v.z:F4} }}";

    /// <summary>
    /// Which arm the labels were derived from. Keypoint definitions differ per splat scan
    /// (the final_robot scan's tip is (0.06,-1.66,0.45) with an identity base; the older
    /// forearm2 scan's was (0,1.27,-0.24) under a 180° base), and a model is only trained
    /// on one of them, so a session must say which it belongs to.
    /// </summary>
    private string ArmGeometryJson(TelemetrySplatAvatarController telemetry)
    {
        Transform hinge = telemetry != null ? telemetry.splatHingeTransform : null;
        var renderer = hinge != null
            ? hinge.GetComponentInChildren<GaussianSplatting.Runtime.GaussianSplatRenderer>(true)
            : null;
        string asset = renderer != null && renderer.m_Asset != null ? renderer.m_Asset.name : "";
        return "{" +
            $"\"forearm_splat_asset\":\"{asset}\"," +
            $"\"hinge_transform\":\"{(hinge != null ? hinge.name : "")}\"," +
            $"\"tip_local\":{FormatVec(tipLocalPos)},\"elbow_local\":{FormatVec(elbowKpLocalPos)}," +
            $"\"hinge_pivot_local\":{FormatVec(hingePivotLocal)},\"hinge_axis_local\":{FormatVec(hingeAxisLocal)}," +
            $"\"base_scale\":{FormatVec(CurrentBaseScale)} }}";
    }

    private FrameLabel BuildKinematicLabel(CameraFrameData frame, RectInt crop,
        in RealCaptureSnapshot snapshot)
    {
        GetSnapshotKeypointsWorld(snapshot, out Vector3 tipWorld, out Vector3 midWorld, out Vector3 hingeWorld);

        if (!ProjectToCrop(tipWorld, frame, crop, out Vector2 tipPx)) return null;
        if (!ProjectToCrop(midWorld, frame, crop, out Vector2 midPx)) return null;
        if (!ProjectToCrop(hingeWorld, frame, crop, out Vector2 hingePx)) return null;

        return new FrameLabel
        {
            limb = CurrentLimbTag,
            model_name = ActiveModelName,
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
            ModelAngleAvailable = editorSimModelAngle,
            ModelAngleDeg = editorSimAngleGain
                * (TryGetLabelHinge(out float simTruth, out _) ? simTruth : priorHingeAngle)
                + editorSimAngleBias
                + (UnityEngine.Random.value + UnityEngine.Random.value - 1f) * editorSimAngleNoiseDeg,
            ModelAngleConfidence = 0.9f,
            AngleKeypointDisagreementPx = 0.5f,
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
    /// <summary>Learned 1-sigma of ModelAngleDeg (degrees) from the model's
    /// angle_sigma_degrees output; NaN when the model has no uncertainty head.</summary>
    public float ModelAngleSigmaDeg;
    /// <summary>Per-keypoint probability (tip, mid, hinge) that the keypoint is inside the
    /// crop, from the model's presence output; NaN components when it has none.</summary>
    public Vector3 KeypointPresence;
    /// <summary>The model received a valid view vector for this detection.</summary>
    public bool ViewInputValid;
    public CameraIntrinsics Intrinsics;
    public Matrix4x4 CameraToWorld;
    /// <summary>Capture time of the source camera frame, in Time.realtimeSinceStartup
    /// seconds. NOT the same thing as DetectionTimeMs, which is a duration. Consumers
    /// fusing this detection must age the measurement by
    /// (Time.realtimeSinceStartup - CaptureTimestamp): at the ~100 deg/s sweeps in the
    /// device logs the ~179 ms end-to-end latency is ~18 deg of systematic,
    /// direction-dependent error if the measurement is stamped "now".</summary>
    public float CaptureTimestamp;
    /// <summary>Dispatch → result collected (ms). What the debug HUD's first number shows.
    /// Excludes how long the camera frame waited before dispatch.</summary>
    public float DetectionTimeMs;
    /// <summary>Render frames between dispatch and collection. ms / frames ≈ frame time,
    /// so this says whether the cost is GPU work or pipeline depth.</summary>
    public int DetectionFrames;
    /// <summary>Camera capture → result collected (ms): DetectionTimeMs plus the time the
    /// frame waited for the previous inference. This is the tracking lag the EKF sees.</summary>
    public float CaptureToResultMs;
    public RectInt CropRect;        // model-input crop region in full-frame pixels
    public FrameTrust Trust;        // detector-stage trust flags (estimator adds its own)

    public bool TipValid   => TipConfidence   > 0f;
    public bool MidValid   => MidConfidence   > 0f;
    public bool HingeValid => HingeConfidence > 0f;
    public bool ModelAngleValid => ModelAngleAvailable
        && !float.IsNaN(ModelAngleDeg) && !float.IsInfinity(ModelAngleDeg);
    public bool AnyValid   => TipValid || MidValid || HingeValid;
}
