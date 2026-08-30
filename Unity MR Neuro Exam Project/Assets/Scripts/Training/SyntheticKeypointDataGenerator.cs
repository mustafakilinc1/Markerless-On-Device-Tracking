// ──────────────────────────────────────────────────────────────
// SyntheticKeypointDataGenerator.cs
// Editor window that renders the robot arm Gaussian splats from
// thousands of randomized poses, camera viewpoints, lighting,
// and backgrounds. Produces the training dataset for Stage 1.
//
// Labels are sourced from SparsePoseSolver.GetKeypoints() and filtered
// to the 2 forearm-only keypoints that match ForearmKeypointDetector:
//   - forearm_tip  (channel 0) — read from solver keypoint "forearm_tip"
//   - forearm_mid  (channel 1) — computed as midpoint between elbow_pivot and tip
// Non-forearm solver keypoints (e.g. elbow_pivot) are used internally for
// mid-point derivation but excluded from exported labels.
//
// How to use:
//   1. Open Window > MR Trainer > Generate Keypoint Dataset
//   2. Assign the references (arm transforms, backgrounds)
//   3. Set dataset size and output path
//   4. Enter Play Mode
//   5. Click "Start Generating"
//
// Output:
//   data/images/00000.png ... NNNNN.png  (192x192 cropped)
//   data/labels/00000.json ... NNNNN.json (2 forearm keypoints, crop-local coords)
//   data/qa/00000.png ... NNNNN.png (optional QA overlay)
// ──────────────────────────────────────────────────────────────

using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Unity.Collections;
using UnityEngine;
using GaussianSplatting.Runtime;

#if UNITY_EDITOR
using UnityEditor;
#endif

// KeypointLabel / FrameLabel now live in Assets/Scripts/Tracking/FrameLabel.cs —
// the on-device detector is the primary writer, and the schema is shared by both
// the synthetic generator and real capture.

/// <summary>
/// MonoBehaviour that runs the synthetic data generation loop.
/// Attach to a GameObject in the scene or let the Editor Window manage it.
/// </summary>
public class SyntheticKeypointDataGenerator : MonoBehaviour
{
    [Header("Arm References")]
    [Tooltip("The base GaussianSplatRenderer (on GaussianSplatArm).")]
    public GaussianSplatRenderer baseRenderer;
    [Tooltip("The forearm GaussianSplatRenderer (on Forearm child).")]
    public GaussianSplatRenderer forearmRenderer;
    [Tooltip("The base arm transform (GaussianSplatArm).")]
    public Transform baseTransform;
    [Tooltip("The forearm transform (child of base).")]
    public Transform forearmTransform;
    [Tooltip("The TelemetrySplatAvatarController on the Forearm (for setting hinge angle).")]
    public TelemetrySplatAvatarController hingeController;

    [Header("Keypoint Source (Solver)")]
    [Tooltip("The SparsePoseSolver in the scene — authoritative source of 6 keypoints and hinge math.")]
    public SparsePoseSolver sparseSolver;
    [Tooltip("(Legacy) TrackingRig fallback. Prefer solver as the single source of truth.")]
    public TrackingRig trackingRig; // kept for inspector compatibility, solver is preferred

    [Header("Resolution (Supersampling)")]
    [Tooltip("Render at this resolution for anti-aliased edges, then downsample to outputResolution.")]
    public Vector2Int renderResolution = new Vector2Int(1280, 960);
    [Tooltip("Final output resolution (labels + PNG saved at this size).")]
    public Vector2Int outputResolution = new Vector2Int(192, 192);

    [Header("Camera Settings")]
    [Tooltip("Camera used for rendering. If null, a dedicated camera is created automatically.")]
    public Camera renderCamera;

    [Tooltip("Use the recorded Quest capture projection instead of the scene camera defaults.")]
    public bool useQuestCaptureProjection = true;
    [Tooltip("Quest capture vertical FOV derived from fy=649.2075 at 960 px.")]
    public float questVerticalFovDeg = 72.9557f;
    [Tooltip("The recorded passthrough intrinsics have equal normalized fx and fy, so the projection aspect is 1 even though the stored frame is 4:3.")]
    public float questProjectionAspect = 1f;
    [Tooltip("Distance range from the arm (meters). Close participant views are intentionally included.")]
    public Vector2 cameraDistance = new Vector2(0.35211188f, 0.52816784f);
    [Tooltip("Fraction of frames forced into the close-range band (cameraDistance.x .. " +
             "closeRangeMax). Close-up framings were out-of-distribution on device — the " +
             "projected arc leaves the frame and crops degenerate — so uniform distance " +
             "sampling under-represents exactly the crops that fail.")]
    [Range(0f, 1f)] public float closeRangeBias = 0.45f;
    [Tooltip("Upper bound of the close-range band (meters).")]
    public float closeRangeMax = 0.35f;
    [Tooltip("Legacy/full-sphere-tail elevation range (degrees above horizontal).")]
    public Vector2 cameraElevation = new Vector2(40.50097f, 60.75146f);
    [Tooltip("Legacy/full-sphere-tail azimuth range (degrees around the arm).")]
    public Vector2 cameraAzimuth = new Vector2(10.88683f, 16.33025f);

    [Header("Participant View Sector")]
    [Tooltip("Scene camera placed at the physical participant-front reference. Used by Derive Front From Camera.")]
    public Transform frontReferenceTransform;
    [Tooltip("World-space azimuth of the participant-front direction around the arm.")]
    public float frontAzimuthDeg = 13.60854f;
    [Tooltip("Elevation of the participant-front reference camera. The sampled sector adds elevationOffsetRange.")]
    public float referenceElevationDeg = 50.62621f;
    [Tooltip("Horizontal offsets from front. -90..90 covers the front half only (right through front to left).")]
    public Vector2 azimuthOffsetRange = new Vector2(-2.72171f, 2.72171f);
    [Tooltip("Vertical offsets from the front camera. 0..90 covers front through top-down.")]
    public Vector2 elevationOffsetRange = new Vector2(-10.12524f, 10.12524f);
    [Tooltip("Small legacy-view tail retained for recovery from mild viewpoint mismatch. Set 0 for a strict quarter sphere.")]
    [Range(0f, 0.25f)] public float fullSphereTailProbability = 0f;
    [Tooltip("Maximum uncontrolled target jitter in meters. Peripheral placement is handled explicitly below.")]
    [Range(0f, 0.03f)] public float lookAtJitterMeters = 0f;

    [Header("Empirical Real Pose Prior")]
    [Tooltip("Folder containing full-frame real JSON labels. Camera poses are replayed relative to each label's recorded base pose.")]
    public string empiricalLabelFolder = "";
    [Tooltip("Optional comma-separated label stems to replay, in the requested order. Empty keeps the normal bounded random prior.")]
    public string empiricalPoseStems = "";
    [Tooltip("Replay the filtered empirical samples exactly once in order instead of sampling them with replacement.")]
    public bool replayEmpiricalSequence = false;
    [Tooltip("Use each empirical label's recorded crop rectangle instead of recomputing an arm-relative crop.")]
    public bool replayEmpiricalCrop = false;
    [Range(0f, 1f)] public float empiricalPoseProbability = 1f;
    [Range(1, 10000)] public int maxEmpiricalSamples = 10000;
    [Range(0f, 0.03f)] public float empiricalTranslationJitterMeters = 0f;
    [Range(0f, 5f)] public float empiricalRotationJitterDeg = 0f;
    [Header("Empirical Production Augmentation")]
    [Tooltip("Orbit each replayed real camera around the robot while preserving its relative look direction.")]
    public bool augmentEmpiricalCamera = true;
    [Tooltip("Azimuth perturbation in degrees, applied around the replayed real camera. Widen this deliberately past the real span - matching it exactly is what collapsed v003 coverage. Production (v004) uses +/-28 deg.")]
    public Vector2 empiricalAzimuthDeltaDeg = new Vector2(-2.72171f, 2.72171f);
    [Tooltip("Elevation perturbation in degrees. Production (v004) uses +/-22 deg to span seated-to-standing viewpoints.")]
    public Vector2 empiricalElevationDeltaDeg = new Vector2(-10.12524f, 10.12524f);
    [Tooltip("Multiplicative camera-distance range around the selected real reference. Must be widened together with empiricalDistanceClampMeters, which otherwise cancels most of it.")]
    public Vector2 empiricalDistanceScaleRange = new Vector2(0.8f, 1.2f);
    [Tooltip("Clamp perturbed camera distance to the observed v002 support.")]
    public Vector2 empiricalDistanceClampMeters = new Vector2(0.35211188f, 0.52816784f);
    [Tooltip("Sample hinge uniformly from hingeAngleRange instead of reproducing the reference distribution.")]
    public bool randomizeEmpiricalHinge = false;
    [Tooltip("Composite the real source frame paired with the replayed pose. Intended for calibration/ablation batches; use empty-scene captures for production data.")]
    public bool pairEmpiricalBackground = false;
    [Tooltip("Transfer low-frequency luminance from an aligned empirical frame onto the synthetic splat. Gaussian splats do not participate in Unity's Lit/shadow passes, so this is the controlled relighting path.")]
    [Range(0f, 1f)] public float referenceRelightingStrength = 0f;
    [Tooltip("Transfer a bounded amount of low-frequency reference chroma after luminance relighting.")]
    [Range(0f, 0.5f)] public float referenceChromaStrength = 0f;
    [Tooltip("Radius, in full-resolution source pixels, used to isolate reference shadows and highlights from texture detail.")]
    [Range(0f, 32f)] public float referenceRelightingBlurPixels = 12f;
    [Tooltip("Minimum and maximum multiplicative luminance gain applied to the splat.")]
    public Vector2 referenceRelightingGainRange = new Vector2(0.55f, 1.8f);

    [Header("Peripheral Image Placement")]
    [Tooltip("Probability that the arm target is deliberately placed outside the centered band.")]
    [Range(0f, 1f)] public float offAxisProbability = 0f;
    [Tooltip("Radial target range as a fraction of the image half-size. Values above 1 create genuinely truncated views.")]
    public Vector2 offAxisRadiusFraction = Vector2.zero;
    [Tooltip("Centered examples occupy this fraction of the image half-size; off-axis examples begin outside it.")]
    [Range(0f, 0.5f)] public float centeredBandFraction = 0.15f;

    [Header("Hinge Angle")]
    [Tooltip("Min/max hinge angle in degrees (matches TelemetrySplatAvatarController limits).")]
    public Vector2 hingeAngleRange = new Vector2(-103.21194f, -68.80796f);

    [Header("Domain Randomization")]
    [Tooltip("Folder containing background images (PNG/JPG). If empty, a solid color is used.")]
    public string backgroundFolder = "";
    [Tooltip("Solid background color when no background images are available.")]
    public Color defaultBackgroundColor = new Color(0.2f, 0.2f, 0.2f, 1f);
    [Tooltip("Use defaultBackgroundColor exactly when no image background is selected. Disabled preserves normal randomized solid colors.")]
    public bool useFixedSolidBackground = false;
    [Tooltip("Probability of using a random background vs solid color.")]
    [Range(0f, 1f)] public float backgroundProbability = 1f;

    [Header("Output")]
    [Tooltip("Root output directory (should be outside Assets/ to avoid Unity import).")]
    public string outputRoot = @"D:\Unity\RobotKeypointTraining\data";

    [Tooltip("All random streams are derived from this seed for repeatable batches.")]
    public int generationSeed = 20260815;
    [Tooltip("Refuse to mix a new run into an existing images/labels directory.")]
    public bool requireEmptyOutput = true;
    public bool writeGenerationManifest = true;
    [Tooltip("Number of frames to generate.")]
    public int totalFrames = 2000;
    [Tooltip("Mirror horizontally. Set FALSE — training images MUST match un-mirrored runtime passthrough. Only enable if passthrough is mirrored.")]
    public bool mirrorHorizontally = false;
    [Tooltip("Flip vertically. On Direct3D (Windows), ReadPixels captures top-down; enable this to correct to bottom-up memory so labels and pixels share the same coordinate space. " +
             "Disabled by default now that the splat composite's Y-flip bug is fixed — VERIFY with a small QA-overlay batch: if keypoint markers land off the arm (vertically mirrored), re-enable this.")]
    public bool flipVertically = false;
    [Tooltip("Export QA overlay images (label dots drawn on frame) to a parallel qa/ folder. NOT used for training.")]
    public bool exportQaOverlay = false;
    [Tooltip("Export an aligned grayscale splat-alpha mask for foreground-aware photometric calibration.")]
    public bool exportForegroundMask = true;
    [Tooltip("When true, the camera orbits smoothly around the model instead of picking random viewpoints.")]
    public bool orbitCamera = false;

    [Header("Crop Output (Forearm-Only Model)")]
    [Tooltip("Output resolution for training crops (runtime model input size).")]
    public Vector2Int cropOutputSize = new Vector2Int(192, 192);
    [Tooltip("Folder containing real passthrough background images for compositing.")]
    public string realBackgroundFolder = "";
    [Tooltip("Probability of using a real background vs synthetic/color background.")]
    [Range(0f, 1f)] public float realBackgroundProbability = 0.8f;

    [Header("Photometric Domain Randomization")]
    [Tooltip("Gaussian blur sigma applied to the composite (simulates passthrough softness).")]
    [Range(0f, 3f)] public float blurSigma = 0.39f;
    [Tooltip("Additive Gaussian noise std (0-1 range, applied to RGB).")]
    [Range(0f, 0.05f)] public float noiseStd = 0f;
    [Tooltip("Random color shift per channel (added after noise).")]
    [Range(0f, 0.05f)] public float colorShiftAmount = 0f;
    [Tooltip("Saturation multiplier around image luma (1 = unchanged).")]
    [Range(0.5f, 1.5f)] public float saturationMultiplier = 1.105f;
    [Tooltip("Session-level gamma range (1.0 = no change). Re-sampled every photometricSessionFrames, not every image.")]
    public Vector2 gammaRange = Vector2.one;
    [Tooltip("Session-level brightness multiplier range (1.0 = no change).")]
    public Vector2 brightnessRange = new Vector2(0.808f, 1.212f);
    [Tooltip("Session-level contrast range (1.0 = no change).")]
    public Vector2 contrastRange = new Vector2(0.95f, 0.95f);
    [Tooltip("Frames sharing one stable lab-lighting state before the session base is re-sampled.")]
    [Min(1)] public int photometricSessionFrames = 250;
    [Tooltip("Small frame-to-frame auto-exposure gamma wobble around the session base.")]
    [Range(0f, 0.15f)] public float perFrameGammaJitter = 0f;
    [Tooltip("Small frame-to-frame auto-exposure brightness wobble around the session base.")]
    [Range(0f, 0.15f)] public float perFrameBrightnessJitter = 0f;
    [Tooltip("Small frame-to-frame contrast wobble around the session base.")]
    [Range(0f, 0.15f)] public float perFrameContrastJitter = 0f;
    [Tooltip("Stable red-channel tint multiplier range for a photometric session.")]
    public Vector2 sessionTintRRange = new Vector2(1.0025f, 1.0025f);
    [Tooltip("Stable blue-channel tint multiplier range for a photometric session.")]
    public Vector2 sessionTintBRange = new Vector2(0.972f, 0.972f);

    [Header("Legacy Flat Occluders")]
    [Tooltip("Legacy 2D cutouts painted directly onto the image. Keep at 0: flat random-color " +
             "rectangles/ellipses do not resemble lab occlusion and create an exploitable artifact.")]
    [Range(0, 5)] public int occluderCount = 0;
    [Tooltip("Legacy cutout color mix. Ignored while Occluder Count is 0.")]
    [Range(0f, 1f)] public float skinColorProbability = 0.4f;

    [Header("Label Quality")]
    [Tooltip("When true, validates each projected keypoint against the splat render alpha. " +
             "A visible keypoint must overlap non-transparent splat pixels. Failed points " +
             "are demoted to invisible; the frame is skipped only when no target remains.")]
    public bool splatAlphaValidation = true;
    [Tooltip("Minimum alpha (0-1) at a projected keypoint pixel for it to be considered valid. " +
             "Splat render output; 0.05 = any non-black pixel.")]
    [Range(0f, 1f)] public float splatAlphaThreshold = 0.05f;

    [Header("Crop")]
    [Tooltip("When true, the crop is ARM-RELATIVE: it replicates the on-device ForearmKeypointDetector.ComputeArcCrop " +
             "(project the keypoint arc-envelope over the full hinge range, pad by cropPadding, square). This makes the " +
             "arm's apparent size in the 192 crop match the device (arm ~half the crop) regardless of camera distance. " +
             "When false, falls back to the legacy fixed-fraction centered crop.")]
    public bool armRelativeCrop = true;
    [Tooltip("Padding multiplier on the projected arm bbox — MUST match ForearmKeypointDetector.cropPadding (2.0) so " +
             "synthetic framing matches the device arc-crop. Only used when armRelativeCrop is true.")]
    [Range(1.1f, 2.5f)] public float cropPadding = 2.0f;
    [Tooltip("Number of hinge samples swept to build the arc-envelope bbox (matches the device arcSamples). " +
             "Only used when armRelativeCrop is true.")]
    [Range(4, 20)] public int arcCropSamples = 10;
    [Tooltip("Fraction of the render image to keep as the centered crop (legacy path, armRelativeCrop=false). The camera always looks at the arm midpoint, so a centered crop reliably contains it.")]
    [Range(0.2f, 1f)] public float centeredCropFraction = 0.65f;
    [Tooltip("Random padding/offset jitter as a fraction of crop size.")]
    [Range(0f, 0.3f)] public float cropJitterFraction = 0f;

    [Header("GPU Pipeline (Phase 2)")]
    [Tooltip("When enabled, composite + crop + resize run in a single GPU blit. When disabled, uses the old CPU path for A/B verification.")]
    public bool useGpuPipeline = true;

    [Header("Long-Run IO Safety")]
    [Tooltip("Pause capture when the asynchronous PNG writer exceeds this bounded queue size.")]
    [Range(16, 2048)] public int maxPendingPngWrites = 256;

    [Header("Progress (Read-Only)")]
    [SerializeField] private int currentFrame = 0;
    [SerializeField] private bool isGenerating = false;

    private List<Texture2D> _backgroundTextures = new List<Texture2D>();
    private List<string> _backgroundFiles = new List<string>();
    private List<string> _realBgFiles = new List<string>();
    private List<Texture2D> _realBgTextures = new List<Texture2D>();
    private readonly List<EmpiricalPoseSample> _empiricalSamples = new List<EmpiricalPoseSample>();
    private int _diagFrame = 0; // diagnostics counter for projection debugging
    private RenderTexture _renderRT;
    private Texture2D _captureTex;

    // Preallocated reusable buffers (Phase 1)
    private RenderTexture _gpuCompositeRT; // 192x192, ARGBHalf (GPU path)
    private Material _dataGenCompositeMat;
    private Texture2D _outputCaptureTex; // 192x192 (GPU path ReadPixels destination)
    private Texture2D _foregroundMaskTex; // 192x192 aligned splat-alpha mask
    private Texture2D _reusableBgResized; // for one-off background resizes
    private Color32[] _reusableCompositeBuf1024; // reuse for composite
    private Color32[] _reusableOccluderPixels; // reuse for occluders
    private Texture2D _reusableModelInputTex; // preallocated 192×192 model input
    private Texture2D _alphaProbeTex; // 1×1 reusable readback for keypoint-alpha probing
    // Preallocated blur separable-pass buffers + shared RNG (avoids per-frame GC churn).
    private float[] _blurTmpR, _blurTmpG, _blurTmpB;
    private System.Random _photoRand;
    private int _photometricSessionIndex = -1;
    private float _sessionGamma = 1f;
    private float _sessionBrightness = 1f;
    private float _sessionContrast = 1f;
    private float _sessionTintR = 1f;
    private float _sessionTintB = 1f;
    private float _lastAppliedGamma = 1f;
    private float _lastAppliedBrightness = 1f;
    private float _lastAppliedContrast = 1f;
    private float _lastAppliedTintR = 1f;
    private float _lastAppliedTintB = 1f;
    private float _lastEmpiricalAzimuthDeltaDeg;
    private float _lastEmpiricalElevationDeltaDeg;
    private float _lastEmpiricalDistanceScale = 1f;
    private float _lastEmpiricalReferenceDistanceMeters;
    private float _lastEmpiricalOutputDistanceMeters;
    private int _alphaDemotedCount;
    private int _zeroVisibleDropCount;

    private sealed class EmpiricalPoseSample
    {
        public Vector3 cameraPositionInBase;
        public Quaternion cameraRotationInBase;
        public float hingeAngle;
        public Vector3 forearmRotationOffset;
        public Texture2D pairedBackground;
        public string sourceStem;
        public RectInt recordedCrop;
        public bool hasRecordedCrop;
    }

    [Serializable]
    private sealed class GenerationManifest
    {
        public string schema = "synthetic-generation@1";
        public string state;
        public string written_at_utc;
        public string unity_version;
        public int seed;
        public int requested_frames;
        public int processed_frame_slots;
        public int image_count;
        public int label_count;
        public Vector2Int render_resolution;
        public Vector2Int crop_resolution;
        public bool quest_projection;
        public float quest_vertical_fov_deg;
        public float quest_projection_aspect;
        public string empirical_label_folder;
        public float empirical_pose_probability;
        public int empirical_sample_limit;
        public bool empirical_camera_augmentation;
        public Vector2 empirical_azimuth_delta_deg;
        public Vector2 empirical_elevation_delta_deg;
        public Vector2 empirical_distance_scale_range;
        public Vector2 empirical_distance_clamp_meters;
        public bool randomized_empirical_hinge;
        public Vector2 hinge_angle_range;
        public bool paired_empirical_background;
        public float reference_relighting_strength;
        public float reference_chroma_strength;
        public float reference_relighting_blur_pixels;
        public Vector2 reference_relighting_gain_range;
        public string background_folder;
        public float background_probability;
        public string real_background_folder;
        public float real_background_probability;
        public bool foreground_masks;
        public int foreground_mask_count;
        public bool vertical_flip;
        public int alpha_demoted_keypoints;
        public int zero_visible_drops;
        public float blur_sigma;
        public float saturation_multiplier;
        public Vector2 gamma_range;
        public Vector2 brightness_range;
        public Vector2 contrast_range;
        public Vector2 tint_r_range;
        public Vector2 tint_b_range;
        public int max_pending_png_writes;
    }

    private void WriteGenerationManifest(string state)
    {
        if (!writeGenerationManifest || string.IsNullOrEmpty(outputRoot)) return;
        try
        {
            string imagesDir = Path.Combine(outputRoot, "images");
            string labelsDir = Path.Combine(outputRoot, "labels");
            var manifest = new GenerationManifest
            {
                state = state,
                written_at_utc = DateTime.UtcNow.ToString("o"),
                unity_version = Application.unityVersion,
                seed = generationSeed,
                requested_frames = totalFrames,
                processed_frame_slots = Mathf.Max(0, currentFrame - 1),
                image_count = Directory.Exists(imagesDir) ? Directory.GetFiles(imagesDir, "*.png").Length : 0,
                label_count = Directory.Exists(labelsDir) ? Directory.GetFiles(labelsDir, "*.json").Length : 0,
                render_resolution = renderResolution,
                crop_resolution = cropOutputSize,
                quest_projection = useQuestCaptureProjection,
                quest_vertical_fov_deg = questVerticalFovDeg,
                quest_projection_aspect = questProjectionAspect,
                empirical_label_folder = empiricalLabelFolder,
                empirical_pose_probability = empiricalPoseProbability,
                empirical_sample_limit = maxEmpiricalSamples,
                empirical_camera_augmentation = augmentEmpiricalCamera,
                empirical_azimuth_delta_deg = empiricalAzimuthDeltaDeg,
                empirical_elevation_delta_deg = empiricalElevationDeltaDeg,
                empirical_distance_scale_range = empiricalDistanceScaleRange,
                empirical_distance_clamp_meters = empiricalDistanceClampMeters,
                randomized_empirical_hinge = randomizeEmpiricalHinge,
                hinge_angle_range = hingeAngleRange,
                paired_empirical_background = pairEmpiricalBackground,
                reference_relighting_strength = referenceRelightingStrength,
                reference_chroma_strength = referenceChromaStrength,
                reference_relighting_blur_pixels = referenceRelightingBlurPixels,
                reference_relighting_gain_range = referenceRelightingGainRange,
                background_folder = backgroundFolder,
                background_probability = backgroundProbability,
                real_background_folder = realBackgroundFolder,
                real_background_probability = realBackgroundProbability,
                foreground_masks = exportForegroundMask,
                foreground_mask_count = Directory.Exists(Path.Combine(outputRoot, "masks"))
                    ? Directory.GetFiles(Path.Combine(outputRoot, "masks"), "*.png").Length : 0,
                vertical_flip = flipVertically,
                alpha_demoted_keypoints = _alphaDemotedCount,
                zero_visible_drops = _zeroVisibleDropCount,
                blur_sigma = blurSigma,
                saturation_multiplier = saturationMultiplier,
                gamma_range = gammaRange,
                brightness_range = brightnessRange,
                contrast_range = contrastRange,
                tint_r_range = sessionTintRRange,
                tint_b_range = sessionTintBRange,
                max_pending_png_writes = maxPendingPngWrites
            };
            Directory.CreateDirectory(outputRoot);
            File.WriteAllText(Path.Combine(outputRoot, "generation_manifest.json"),
                JsonUtility.ToJson(manifest, true));
        }
        catch (System.Exception ex)
        {
            Debug.LogError($"[DataGen] Failed to write generation manifest: {ex}");
        }
    }

    // Async IO queue (Phase 1)
    private ConcurrentQueue<(byte[] pngData, string path)> _writeQueue;
    private Task _writeWorker;
    private volatile bool _writeWorkerRunning;
    private volatile string _writeWorkerError;

    // Stored camera state for restoration
    private Vector3 _storedCameraPos;
    private Quaternion _storedCameraRot;
    private CameraClearFlags _storedClearFlags;
    private Color _storedBgColor;
    private RenderTexture _storedTargetTexture;
    private string _storedCameraTag;
    private float _storedCameraFov;
    private float _storedCameraAspect;
    private Vector2 _storedCameraLensShift;
    private UnityEngine.InputSystem.XR.TrackedPoseDriver _poseDriver;

    // Live-tracking components we temporarily disable during a run. The dataset scene
    // hosts the full runtime pipeline (CameraFrameProvider at 10 Hz → ForearmKeypointDetector's
    // synchronous inference → estimator/fusion). Synthetic generation projects keypoints
    // geometrically from SparsePoseSolver and does NOT need any of it — but if left enabled
    // it fires a blocking GPU inference every ~5-6 capture frames, stalling generation.
    private readonly List<Behaviour> _pausedTrackingBehaviours = new List<Behaviour>();

    public int CurrentFrame => currentFrame;
    public bool IsGenerating => isGenerating;
    public event Action<int, int> OnProgress; // (current, total)

    /// <summary>
    /// Applies the validated v002-reference 100k production settings.
    ///
    /// This is the NARROW arm (dataset v003). Every value here was progressively
    /// tightened to hug the empirical v002 distribution; individually each looked like
    /// a fidelity improvement, and together they collapsed the training support to a
    /// near-delta function — 34° of hinge coverage against a 132° real operating range,
    /// ±2.7° of azimuth, and zero translation jitter. Do NOT "fix" it: it is retained
    /// deliberately as the control arm of the pose-coverage 2x2. The production preset
    /// is <see cref="ApplyWideCoveragePreset"/>.
    /// </summary>
    public void ApplyReferenceBank100kPreset()
    {
        empiricalLabelFolder = @"D:\Unity\RobotKeypointTraining\datasets\real\v002\labels";
        empiricalPoseStems = "";
        replayEmpiricalSequence = false;
        replayEmpiricalCrop = false;
        empiricalPoseProbability = 1f;
        maxEmpiricalSamples = 10000;
        empiricalTranslationJitterMeters = 0f;
        empiricalRotationJitterDeg = 0f;
        augmentEmpiricalCamera = true;
        empiricalAzimuthDeltaDeg = new Vector2(-2.72171f, 2.72171f);
        empiricalElevationDeltaDeg = new Vector2(-10.12524f, 10.12524f);
        empiricalDistanceScaleRange = new Vector2(0.8f, 1.2f);
        empiricalDistanceClampMeters = new Vector2(0.35211188f, 0.52816784f);
        randomizeEmpiricalHinge = false;
        hingeAngleRange = new Vector2(-103.21194f, -68.80796f);
        pairEmpiricalBackground = false;
        referenceRelightingStrength = 0f;
        referenceChromaStrength = 0f;

        backgroundFolder = @"D:\Unity\RobotKeypointTraining\datasets\synthetic\synthetic-v001\backgrounds";
        backgroundProbability = 1f;
        realBackgroundFolder = "";
        realBackgroundProbability = 0f;
        useFixedSolidBackground = false;

        outputRoot = @"D:\Unity\RobotKeypointTraining\datasets\synthetic\synthetic-v002-100k-raw";
        generationSeed = 20260816;
        requireEmptyOutput = true;
        writeGenerationManifest = true;
        totalFrames = 100000;
        mirrorHorizontally = false;
        flipVertically = false;
        exportQaOverlay = false;
        exportForegroundMask = true;
        orbitCamera = false;

        renderResolution = new Vector2Int(1280, 960);
        outputResolution = new Vector2Int(192, 192);
        cropOutputSize = new Vector2Int(192, 192);
        useQuestCaptureProjection = true;
        questVerticalFovDeg = 72.9557f;
        questProjectionAspect = 1f;
        cameraDistance = new Vector2(0.35211188f, 0.52816784f);
        cameraElevation = new Vector2(40.50097f, 60.75146f);
        cameraAzimuth = new Vector2(10.88683f, 16.33025f);
        frontAzimuthDeg = 13.60854f;
        referenceElevationDeg = 50.62621f;
        azimuthOffsetRange = new Vector2(-2.72171f, 2.72171f);
        elevationOffsetRange = new Vector2(-10.12524f, 10.12524f);
        fullSphereTailProbability = 0f;
        lookAtJitterMeters = 0f;
        offAxisProbability = 0f;
        offAxisRadiusFraction = Vector2.zero;

        blurSigma = 0.39f;
        noiseStd = 0f;
        colorShiftAmount = 0f;
        saturationMultiplier = 1.105f;
        gammaRange = Vector2.one;
        brightnessRange = new Vector2(0.808f, 1.212f);
        contrastRange = new Vector2(0.95f, 0.95f);
        photometricSessionFrames = 250;
        perFrameGammaJitter = 0f;
        perFrameBrightnessJitter = 0f;
        perFrameContrastJitter = 0f;
        sessionTintRRange = new Vector2(1.0025f, 1.0025f);
        sessionTintBRange = new Vector2(0.972f, 0.972f);
        occluderCount = 0;

        armRelativeCrop = true;
        cropPadding = 2f;
        arcCropSamples = 10;
        cropJitterFraction = 0f;
        splatAlphaValidation = true;
        splatAlphaThreshold = 0.05f;
        useGpuPipeline = true;
        maxPendingPngWrites = 256;
    }

    /// <summary>
    /// Applies the WIDE-coverage production settings (dataset v004-wide).
    ///
    /// Starts from the v003 narrow preset — same splat, same photometrics, same output
    /// geometry, same background bank — and changes only the pose/coverage axis. That
    /// is the point: v003 and v004 differ on ONE axis so the 2x2 can attribute the
    /// result to pose coverage rather than to an incidental photometric change.
    ///
    /// The governing measurement: the real arm operates across 0 deg to -132.4 deg
    /// (v002, n=3,230), the generator sampled -103.2 deg to -68.8 deg, and the median
    /// real frame at -63.3 deg falls OUTSIDE the trained window entirely. The whole
    /// extension half of the range — every straight-arm pose — was absent from
    /// training, not merely under-sampled, and a regressor asked to extrapolate ~4x
    /// beyond its support returns compressed output: the measured retained gain is
    /// 0.308 with a 41.5 deg extension bias.
    ///
    /// The principle behind every value below: anchor on the real statistics as the
    /// CENTRE, then deliberately overshoot the SPREAD. Photometric fidelity should be
    /// matched to the real domain; geometric and pose coverage should exceed it.
    /// </summary>
    public void ApplyWideCoveragePreset()
    {
        ApplyReferenceBank100kPreset();

        // ── Coverage: the change that matters most ──────────────
        // Full operating range with margin at both ends (a few degrees past 0 so the
        // straight-arm limit is interior to the support, not on its boundary).
        hingeAngleRange = new Vector2(-145f, 5f);
        // Sample the hinge UNIFORMLY rather than reproducing the reference marginal.
        // Replaying the empirical hinge distribution inherits its narrowness — and the
        // goal is calibration ACROSS the range, not a copy of the real histogram.
        randomizeEmpiricalHinge = true;

        // ── Viewpoint: restore the diversity that was tuned away ──
        // The +/-2.72 deg values below came from tightening toward the v002 centre; the
        // surviving tooltip on empiricalAzimuthDeltaDeg still claims "+/-15 deg
        // approximates 20% of the central v002 azimuth span", i.e. the shipped value
        // was 5.5x tighter than its own documentation.
        azimuthOffsetRange = new Vector2(-28f, 28f);        // front-sector sweep
        elevationOffsetRange = new Vector2(-22f, 22f);      // seated-to-standing span
        empiricalAzimuthDeltaDeg = new Vector2(-28f, 28f);
        empiricalElevationDeltaDeg = new Vector2(-22f, 22f);

        // Apparent-scale robustness. The clamp has to open with the scale range or it
        // simply cancels most of it, which is what the 0.352-0.528 m clamp was doing.
        empiricalDistanceScaleRange = new Vector2(0.6f, 1.6f);
        empiricalDistanceClampMeters = new Vector2(0.28f, 0.75f);

        // The arm was perfectly centred in every single frame. It will not be on device.
        lookAtJitterMeters = 0.02f;

        // Break pose near-duplication. With these at 0, two renders sharing a reference
        // pose differed only by photometrics — which is what made the frame-level val
        // split meaningless.
        empiricalTranslationJitterMeters = 0.02f;
        empiricalRotationJitterDeg = 4f;

        // The only defence the model has against framing shift at inference time.
        cropJitterFraction = 0.20f;

        // Recovery tail for viewpoint mismatch.
        fullSphereTailProbability = 0.08f;

        // Let 40% of frames come from the bounded random prior instead of replaying one
        // of at most 10,000 reference poses. This also raises the number of distinct
        // pose groups per batch, which the group-wise val split depends on.
        empiricalPoseProbability = 0.6f;

        outputRoot = @"D:\Unity\RobotKeypointTraining\datasets\synthetic\synthetic-v004-wide-raw";
        generationSeed = 20260826;
    }

#if UNITY_EDITOR
    private readonly List<Vector3> _previewCameraPositions = new List<Vector3>();
    private readonly List<Vector3> _previewTargets = new List<Vector3>();

    /// <summary>Builds a deterministic Scene-view preview of the configured participant sector.</summary>
    public void PreviewSampledPoses(int sampleCount = 200)
    {
        _previewCameraPositions.Clear();
        _previewTargets.Clear();

        UnityEngine.Random.State previousState = UnityEngine.Random.state;
        UnityEngine.Random.InitState(20260808);
        int count = Mathf.Clamp(sampleCount, 1, 1000);
        for (int i = 0; i < count; i++)
        {
            float hinge = UnityEngine.Random.Range(hingeAngleRange.x, hingeAngleRange.y);
            float distance = UnityEngine.Random.value < closeRangeBias
                ? UnityEngine.Random.Range(cameraDistance.x, Mathf.Min(closeRangeMax, cameraDistance.y))
                : UnityEngine.Random.Range(cameraDistance.x, cameraDistance.y);
            SampleCameraAngles(out float elevation, out float azimuth);

            float elevRad = elevation * Mathf.Deg2Rad;
            float azimRad = azimuth * Mathf.Deg2Rad;
            Vector3 direction = new Vector3(
                Mathf.Cos(elevRad) * Mathf.Sin(azimRad),
                Mathf.Sin(elevRad),
                Mathf.Cos(elevRad) * Mathf.Cos(azimRad));
            Vector3 target = ArmTargetWorld(hinge);
            _previewTargets.Add(target);
            _previewCameraPositions.Add(target + direction * distance);
        }
        UnityEngine.Random.state = previousState;

        Selection.activeGameObject = gameObject;
        SceneView.RepaintAll();
        Debug.Log($"[DataGen] Previewing {count} sampled camera positions. " +
            "Blue=front/top sector, orange=legacy full-sphere tail.");
    }

    private void OnDrawGizmosSelected()
    {
        if (_previewCameraPositions.Count == 0) return;
        for (int i = 0; i < _previewCameraPositions.Count; i++)
        {
            Vector3 position = _previewCameraPositions[i];
            Vector3 target = _previewTargets[i];
            Vector3 direction = (position - target).normalized;
            float elevation = Mathf.Asin(Mathf.Clamp(direction.y, -1f, 1f)) * Mathf.Rad2Deg;
            float azimuth = Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg;
            float azimuthOffset = Mathf.DeltaAngle(frontAzimuthDeg, azimuth);
            float elevationOffset = elevation - referenceElevationDeg;
            float azMin = Mathf.Min(azimuthOffsetRange.x, azimuthOffsetRange.y);
            float azMax = Mathf.Max(azimuthOffsetRange.x, azimuthOffsetRange.y);
            float elMin = Mathf.Min(elevationOffsetRange.x, elevationOffsetRange.y);
            float elMax = Mathf.Max(elevationOffsetRange.x, elevationOffsetRange.y);
            bool tail = azimuthOffset < azMin || azimuthOffset > azMax ||
                        elevationOffset < elMin || elevationOffset > elMax;
            Gizmos.color = tail
                ? new Color(1f, 0.45f, 0.1f, 0.55f)
                : new Color(0.1f, 0.65f, 1f, 0.45f);
            Gizmos.DrawSphere(position, 0.006f);
            Gizmos.DrawLine(position, target);
        }
    }
#endif

    private void OnEnable()
    {
        if (sparseSolver == null)
        {
            sparseSolver = FindFirstObjectByType<SparsePoseSolver>();
            if (sparseSolver != null)
                Debug.Log($"[DataGen] Auto-detected SparsePoseSolver: {sparseSolver.name}");
        }
    }

    /// <summary>
    /// Load background images from the specified folder.
    /// Supports .png, .jpg, .jpeg files.
    /// </summary>
    private void LoadBackgroundImages()
    {
        _backgroundTextures.Clear();
        _backgroundFiles.Clear();

        if (string.IsNullOrEmpty(backgroundFolder))
        {
            Debug.LogWarning("[DataGen] backgroundFolder is empty. All frames will use randomized solid colors.");
            return;
        }

        if (!Directory.Exists(backgroundFolder))
        {
            Debug.LogWarning($"[DataGen] Background folder does not exist: '{backgroundFolder}'. All frames will use randomized solid colors.");
            return;
        }

        // Only load a subset for memory efficiency (max 100 images)
        string[] files = Directory.GetFiles(backgroundFolder, "*.png", SearchOption.TopDirectoryOnly);
        var jpgs = Directory.GetFiles(backgroundFolder, "*.jpg", SearchOption.TopDirectoryOnly);
        var jpegs = Directory.GetFiles(backgroundFolder, "*.jpeg", SearchOption.TopDirectoryOnly);
        
        var allFiles = new List<string>();
        allFiles.AddRange(files);
        allFiles.AddRange(jpgs);
        allFiles.AddRange(jpegs);

        Debug.Log($"[DataGen] Background folder '{backgroundFolder}': found {files.Length} png, {jpgs.Length} jpg, {jpegs.Length} jpeg");

        if (allFiles.Count == 0)
        {
            Debug.LogWarning("[DataGen] No image files found in background folder. Using randomized solid colors.");
            return;
        }

        // Shuffle and cap
        for (int i = allFiles.Count - 1; i > 0; i--)
        {
            int j = UnityEngine.Random.Range(0, i + 1);
            (allFiles[i], allFiles[j]) = (allFiles[j], allFiles[i]);
        }

        int count = Mathf.Min(allFiles.Count, 100);
        for (int i = 0; i < count; i++)
        {
            _backgroundFiles.Add(allFiles[i]);
        }

        // Preload + pre-resize ALL selected backgrounds up front (same strategy as
        // LoadRealBackgrounds). The previous lazy 20-texture cache thrashed when the
        // folder held more than 20 images: most frames paid disk read + PNG decode +
        // 1024² CPU bilinear resize on the main thread (100-300 ms stalls + GC churn).
        // One-time cost here instead; ~4 MB RAM per texture at 1024².
        float t0 = Time.realtimeSinceStartup;
        foreach (var filePath in _backgroundFiles)
        {
            try
            {
                byte[] data = File.ReadAllBytes(filePath);
                var tex = new Texture2D(2, 2);
                tex.LoadImage(data);
                var resized = CenterSquareResize(tex, renderResolution.x);
                resized.name = filePath;
                _backgroundTextures.Add(resized);
                Destroy(tex);
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[DataGen] Failed to preload background {filePath}: {ex.Message}");
            }
        }

        Debug.Log($"[DataGen] Preloaded {_backgroundTextures.Count}/{allFiles.Count} background " +
            $"textures in {Time.realtimeSinceStartup - t0:F1}s " +
            $"(~{_backgroundTextures.Count * renderResolution.x * renderResolution.y * 4 / (1024 * 1024)} MB).");
    }

    /// <summary>
    /// Loads real passthrough background images from a separate folder.
    /// These are used with higher priority for domain-matching compositing.
    /// </summary>
    private void LoadRealBackgrounds()
    {
        _realBgTextures.Clear();
        _realBgFiles.Clear();

        if (string.IsNullOrEmpty(realBackgroundFolder))
        {
            Debug.Log("[DataGen] realBackgroundFolder is empty — using synthetic backgrounds only.");
            return;
        }

        if (!Directory.Exists(realBackgroundFolder))
        {
            Debug.LogWarning($"[DataGen] Real background folder does not exist: '{realBackgroundFolder}'.");
            return;
        }

        string[] files = Directory.GetFiles(realBackgroundFolder, "*.png", SearchOption.TopDirectoryOnly);
        var jpgs = Directory.GetFiles(realBackgroundFolder, "*.jpg", SearchOption.TopDirectoryOnly);
        var jpegs = Directory.GetFiles(realBackgroundFolder, "*.jpeg", SearchOption.TopDirectoryOnly);

        var allFiles = new List<string>();
        allFiles.AddRange(files);
        allFiles.AddRange(jpgs);
        allFiles.AddRange(jpegs);

        if (allFiles.Count == 0)
        {
            Debug.LogWarning($"[DataGen] Real background folder '{realBackgroundFolder}' contains no images.");
            return;
        }

        // Load and downsample immediately (real BG images may be high-res from video)
        int maxCount = Mathf.Min(allFiles.Count, 200);
        for (int i = 0; i < maxCount; i++)
        {
            try
            {
                byte[] data = File.ReadAllBytes(allFiles[i]);
                var tex = new Texture2D(2, 2);
                tex.LoadImage(data);
                // Center-crop to square + CPU-resize: no hidden flip, preserves aspect ratio
                var resized = CenterSquareResize(tex, renderResolution.x);
                _realBgTextures.Add(resized);
                Destroy(tex);
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[DataGen] Failed to load real background {allFiles[i]}: {ex.Message}");
            }
        }

        Debug.Log($"[DataGen] Loaded {_realBgTextures.Count} real background textures from '{realBackgroundFolder}'.");
    }

    /// <summary>Loads a bounded, deterministic replay prior from real full-frame labels.</summary>
    private void LoadEmpiricalPoseSamples()
    {
        _empiricalSamples.Clear();
        if (string.IsNullOrEmpty(empiricalLabelFolder) || !Directory.Exists(empiricalLabelFolder))
        {
            Debug.Log("[DataGen] Empirical pose prior disabled.");
            return;
        }

        var labelFiles = new List<string>(Directory.GetFiles(empiricalLabelFolder, "*.json", SearchOption.TopDirectoryOnly));
        string[] requestedStems = empiricalPoseStems.Split(
            new[] { ',', ';', '\r', '\n' }, System.StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < requestedStems.Length; i++)
            requestedStems[i] = requestedStems[i].Trim();

        if (requestedStems.Length > 0)
        {
            var requestedOrder = new Dictionary<string, int>(System.StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < requestedStems.Length; i++)
                if (!requestedOrder.ContainsKey(requestedStems[i]))
                    requestedOrder.Add(requestedStems[i], i);
            labelFiles.RemoveAll(path => !requestedOrder.ContainsKey(Path.GetFileNameWithoutExtension(path)));
            labelFiles.Sort((a, b) => requestedOrder[Path.GetFileNameWithoutExtension(a)]
                .CompareTo(requestedOrder[Path.GetFileNameWithoutExtension(b)]));
        }
        else
        {
            for (int i = labelFiles.Count - 1; i > 0; i--)
            {
                int j = UnityEngine.Random.Range(0, i + 1);
                (labelFiles[i], labelFiles[j]) = (labelFiles[j], labelFiles[i]);
            }
        }

        string datasetRoot = Directory.GetParent(empiricalLabelFolder)?.FullName;
        string imagesFolder = datasetRoot != null ? Path.Combine(datasetRoot, "images") : "";
        int limit = Mathf.Min(maxEmpiricalSamples, labelFiles.Count);
        for (int i = 0; i < limit; i++)
        {
            try
            {
                FrameLabel label = JsonUtility.FromJson<FrameLabel>(File.ReadAllText(labelFiles[i]));
                if (label == null || label.base_pose == null || label.schema_version < 2)
                    continue;

                Quaternion inverseBase = Quaternion.Inverse(label.base_pose.rotation);
                var sample = new EmpiricalPoseSample
                {
                    cameraPositionInBase = inverseBase * (label.camera_position - label.base_pose.position),
                    cameraRotationInBase = inverseBase * label.camera_rotation,
                    hingeAngle = label.hinge_angle_degrees,
                    forearmRotationOffset = label.forearm_rotation_offset,
                    sourceStem = Path.GetFileNameWithoutExtension(labelFiles[i]),
                    recordedCrop = label.crop_rect != null
                        ? new RectInt(label.crop_rect.x,
                            label.image_height - label.crop_rect.y - label.crop_rect.height,
                            label.crop_rect.width, label.crop_rect.height)
                        : default,
                    hasRecordedCrop = label.crop_rect != null &&
                        label.crop_rect.width > 0 && label.crop_rect.height > 0
                };

                if (pairEmpiricalBackground && !string.IsNullOrEmpty(label.image_file))
                {
                    string imagePath = Path.Combine(imagesFolder, label.image_file);
                    if (File.Exists(imagePath))
                    {
                        var loaded = new Texture2D(2, 2, TextureFormat.RGB24, false);
                        loaded.LoadImage(File.ReadAllBytes(imagePath));
                        sample.pairedBackground = ResizeTextureCPU(
                            loaded, renderResolution.x, renderResolution.y);
                        sample.pairedBackground.name = sample.sourceStem;
                        Destroy(loaded);
                    }
                }
                _empiricalSamples.Add(sample);
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[DataGen] Failed empirical label '{labelFiles[i]}': {ex.Message}");
            }
        }

        Debug.Log($"[DataGen] Loaded {_empiricalSamples.Count} empirical pose samples from " +
            $"'{empiricalLabelFolder}' (paired backgrounds={pairEmpiricalBackground}).");
    }

    /// <summary>
    /// Returns a random preloaded background texture (all are loaded and resized
    /// once in LoadBackgroundImages — no per-frame disk I/O or CPU resize).
    /// </summary>
    private Texture2D GetRandomBackground()
    {
        if (_backgroundTextures.Count == 0)
            return null;

        return _backgroundTextures[UnityEngine.Random.Range(0, _backgroundTextures.Count)];
    }

    /// <summary>
    /// Sets up the rendering pipeline. Tags camera as MainCamera (required by
    /// GaussianSplatRenderSystem).
    /// </summary>
    private void SetupCamera()
    {
        // Uncap editor frame rate for maximum generation speed
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        Application.runInBackground = true;

        // Use the main camera first, fall back to any camera
        renderCamera = Camera.main;
        if (renderCamera == null)
        {
            renderCamera = FindFirstObjectByType<Camera>();
        }

        if (renderCamera == null)
        {
            Debug.LogError("[DataGen] No camera found in the scene!");
            return;
        }

        // CRITICAL: GaussianSplatRenderSystem.GatherSplatsForCamera() requires
        // the camera to be tagged "MainCamera" (it checks cam.CompareTag("MainCamera")).
        // Without this, Gaussian splats will not render through this camera.
        _storedCameraTag = renderCamera.tag;
        if (renderCamera.tag != "MainCamera")
        {
            renderCamera.tag = "MainCamera";
            Debug.Log($"[DataGen] Tagged camera '{renderCamera.name}' as MainCamera (was '{_storedCameraTag}').");
        }

        Debug.Log($"[DataGen] Using camera: {renderCamera.name} (tag: {renderCamera.tag})");

        // Store original camera state
        _storedCameraPos = renderCamera.transform.position;
        _storedCameraRot = renderCamera.transform.rotation;
        _storedClearFlags = renderCamera.clearFlags;
        _storedBgColor = renderCamera.backgroundColor;
        _storedTargetTexture = renderCamera.targetTexture;
        _storedCameraFov = renderCamera.fieldOfView;
        _storedCameraAspect = renderCamera.aspect;
        _storedCameraLensShift = renderCamera.lensShift;

        // Disable XR pose driver temporarily during generation
        _poseDriver = renderCamera.GetComponent<UnityEngine.InputSystem.XR.TrackedPoseDriver>();
        if (_poseDriver != null)
            _poseDriver.enabled = false;

        // Create render texture at supersample resolution
        if (_renderRT != null) _renderRT.Release();
        _renderRT = new RenderTexture(renderResolution.x, renderResolution.y, 24, RenderTextureFormat.ARGB32)
        {
            name = "DataGenRT",
            enableRandomWrite = false
        };
        _renderRT.Create();

        // Configure camera for offscreen rendering once for the whole run
        renderCamera.targetTexture = _renderRT;
        renderCamera.clearFlags = CameraClearFlags.SolidColor;
        renderCamera.backgroundColor = new Color(0, 0, 0, 0);
        if (useQuestCaptureProjection)
        {
            renderCamera.fieldOfView = questVerticalFovDeg;
            renderCamera.aspect = questProjectionAspect;
            renderCamera.lensShift = Vector2.zero;
        }

        if (_captureTex != null) Destroy(_captureTex);
        _captureTex = new Texture2D(renderResolution.x, renderResolution.y, TextureFormat.RGBA32, false);

        // ── Preallocate reusable buffers ──────────────────
        // GPU composite RT (192×192 for model input)
        if (_gpuCompositeRT != null) { _gpuCompositeRT.Release(); Destroy(_gpuCompositeRT); }
        _gpuCompositeRT = new RenderTexture(cropOutputSize.x, cropOutputSize.y, 0, RenderTextureFormat.ARGB32)
        {
            name = "DataGenCompositeRT",
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        _gpuCompositeRT.Create();

        if (_outputCaptureTex != null) Destroy(_outputCaptureTex);
        _outputCaptureTex = new Texture2D(cropOutputSize.x, cropOutputSize.y, TextureFormat.RGBA32, false);

        if (_foregroundMaskTex != null) Destroy(_foregroundMaskTex);
        _foregroundMaskTex = new Texture2D(cropOutputSize.x, cropOutputSize.y, TextureFormat.RGBA32, false);

        if (_reusableModelInputTex != null) Destroy(_reusableModelInputTex);
        _reusableModelInputTex = new Texture2D(cropOutputSize.x, cropOutputSize.y, TextureFormat.RGBA32, false);

        _reusableCompositeBuf1024 = new Color32[renderResolution.x * renderResolution.y];
        _reusableOccluderPixels = new Color32[cropOutputSize.x * cropOutputSize.y];

        int outPixelCount = cropOutputSize.x * cropOutputSize.y;
        _blurTmpR = new float[outPixelCount];
        _blurTmpG = new float[outPixelCount];
        _blurTmpB = new float[outPixelCount];
        _photoRand = new System.Random(generationSeed ^ 0x41C64E6D);

        // Load GPU composite shader from file (created separately)
        if (_dataGenCompositeMat == null)
        {
            var compShader = Shader.Find("Hidden/DataGenComposite");
            if (compShader != null)
                _dataGenCompositeMat = new Material(compShader);
        }

        // Async write worker
        _writeQueue = new ConcurrentQueue<(byte[] pngData, string path)>();
        var writeQueue = _writeQueue;
        _writeWorkerError = null;
        _writeWorkerRunning = true;
        _writeWorker = Task.Run(() =>
        {
            while ((_writeWorkerRunning || !writeQueue.IsEmpty) &&
                   string.IsNullOrEmpty(_writeWorkerError))
            {
                if (writeQueue.TryDequeue(out var item))
                {
                    try
                    {
                        File.WriteAllBytes(item.path, item.pngData);
                    }
                    catch (System.Exception ex)
                    {
                        _writeWorkerError = $"{item.path}: {ex.Message}";
                    }
                }
                else
                {
                    Task.Delay(1).Wait();
                }
            }
        });


        // Gaussian splats are shaded from their stored spherical harmonics and do not
        // consume Unity scene lighting. Appearance variation is therefore handled by
        // the session-coherent photometric pass after compositing.
    }

    /// <summary>
    /// Disables the live-tracking pipeline components for the duration of a generation
    /// run. SparsePoseSolver is intentionally left enabled — the generator reads its
    /// keypoints. Everything driven by the 10 Hz editor-simulated camera (frame provider,
    /// detector inference, hinge estimator, fusion, occlusion mask) is paused so it can't
    /// stall the capture loop, then restored in CleanupCamera.
    /// </summary>
    private void PauseLiveTracking()
    {
        _pausedTrackingBehaviours.Clear();

        void PauseAll<T>() where T : Behaviour
        {
            foreach (var b in FindObjectsByType<T>(FindObjectsSortMode.None))
            {
                if (b != null && b.enabled)
                {
                    b.enabled = false;
                    _pausedTrackingBehaviours.Add(b);
                }
            }
        }

        PauseAll<CameraFrameProvider>();
        PauseAll<ForearmKeypointDetector>();
        PauseAll<HingeAngleEstimator>();
        PauseAll<KalmanPoseFusion>();
        PauseAll<OcclusionMaskGenerator>();

        if (_pausedTrackingBehaviours.Count > 0)
            Debug.Log($"[DataGen] Paused {_pausedTrackingBehaviours.Count} live-tracking " +
                "component(s) during generation (avoids per-frame inference stalls).");
    }

    /// <summary>Re-enables the tracking components paused by PauseLiveTracking.</summary>
    private void ResumeLiveTracking()
    {
        foreach (var b in _pausedTrackingBehaviours)
            if (b != null) b.enabled = true;
        _pausedTrackingBehaviours.Clear();
    }

    private void CleanupCamera()
    {
        ResumeLiveTracking();

        // ── Drain async writer ────────────────────────────
        _writeWorkerRunning = false;
        if (_writeWorker != null)
        {
            bool drained = _writeWorker.Wait(TimeSpan.FromMinutes(2));
            if (!drained)
                Debug.LogError("[DataGen] PNG writer did not drain within two minutes.");
            _writeWorker = null;
        }
        if (!string.IsNullOrEmpty(_writeWorkerError))
            Debug.LogError($"[DataGen] PNG writer failed: {_writeWorkerError}");
        _writeQueue = null;

        if (_renderRT != null) { _renderRT.Release(); Destroy(_renderRT); _renderRT = null; }
        if (_captureTex != null) { Destroy(_captureTex); _captureTex = null; }
        if (_gpuCompositeRT != null) { _gpuCompositeRT.Release(); Destroy(_gpuCompositeRT); _gpuCompositeRT = null; }
        if (_outputCaptureTex != null) { Destroy(_outputCaptureTex); _outputCaptureTex = null; }
        if (_foregroundMaskTex != null) { Destroy(_foregroundMaskTex); _foregroundMaskTex = null; }
        if (_reusableModelInputTex != null) { Destroy(_reusableModelInputTex); _reusableModelInputTex = null; }
        if (_alphaProbeTex != null) { Destroy(_alphaProbeTex); _alphaProbeTex = null; }
        if (_dataGenCompositeMat != null) { Destroy(_dataGenCompositeMat); _dataGenCompositeMat = null; }
        _reusableCompositeBuf1024 = null;
        _reusableOccluderPixels = null;
        _blurTmpR = null;
        _blurTmpG = null;
        _blurTmpB = null;
        _photoRand = null;
        if (_reusableBgResized != null) { Destroy(_reusableBgResized); _reusableBgResized = null; }

        // Restore editor frame rate (no persistent effects)
        QualitySettings.vSyncCount = 1;
        Application.targetFrameRate = 60;


        // Restore camera
        if (renderCamera != null)
        {
            renderCamera.transform.SetPositionAndRotation(_storedCameraPos, _storedCameraRot);
            renderCamera.clearFlags = _storedClearFlags;
            renderCamera.backgroundColor = _storedBgColor;
            renderCamera.targetTexture = _storedTargetTexture;
            renderCamera.fieldOfView = _storedCameraFov;
            renderCamera.aspect = _storedCameraAspect;
            renderCamera.lensShift = _storedCameraLensShift;
            // Restore original tag (critical: don't leave camera tagged MainCamera if it wasn't)
            if (_storedCameraTag != null && renderCamera.tag != _storedCameraTag)
            {
                renderCamera.tag = _storedCameraTag;
            }
        }

        // Re-enable pose driver
        if (_poseDriver != null)
            _poseDriver.enabled = true;

        // Clean up background textures
        foreach (var tex in _backgroundTextures)
        {
            if (tex != null) Destroy(tex);
        }
        _backgroundTextures.Clear();

        foreach (var tex in _realBgTextures)
        {
            if (tex != null) Destroy(tex);
        }
        _realBgTextures.Clear();
        _realBgFiles.Clear();

        foreach (var sample in _empiricalSamples)
        {
            if (sample.pairedBackground != null) Destroy(sample.pairedBackground);
        }
        _empiricalSamples.Clear();

    }

    /// <summary>
    /// Starts the generation loop.
    /// </summary>
    public void StartGeneration()
    {
        if (isGenerating) return;

        UnityEngine.Random.InitState(generationSeed);

        // Validate references
        if (baseTransform == null || forearmTransform == null)
        {
            Debug.LogError("[DataGen] Base and forearm transforms must be assigned. " +
                "Try using 'Auto-Detect from Scene' in the Editor Window.");
            return;
        }

        // Resolve keypoint source: solver (preferred) or tracking rig (fallback)
        var solverKps = sparseSolver != null ? sparseSolver.GetKeypoints() : null;
        if (solverKps == null || solverKps.Length == 0)
        {
            if (trackingRig != null)
            {
                Debug.LogWarning("[DataGen] No SparsePoseSolver keypoints — falling back to TrackingRig.");
                trackingRig.baseTransform = baseTransform;
                trackingRig.forearmTransform = forearmTransform;
                trackingRig.elbowPivotTransform = forearmTransform;
            }
            else
            {
                Debug.LogError("[DataGen] Neither SparsePoseSolver nor TrackingRig has keypoints. " +
                    "Assign a SparsePoseSolver in the scene.");
                return;
            }
        }

        // Never merge two runs: skipped frames would leave stale image/label pairs.
        string imagesDir = Path.Combine(outputRoot, "images");
        string labelsDir = Path.Combine(outputRoot, "labels");
        if (requireEmptyOutput &&
            ((Directory.Exists(imagesDir) && Directory.GetFileSystemEntries(imagesDir).Length > 0) ||
             (Directory.Exists(labelsDir) && Directory.GetFileSystemEntries(labelsDir).Length > 0)))
        {
            Debug.LogError($"[DataGen] Refusing non-empty output directory: {outputRoot}");
            return;
        }

        // Create output directories
        Directory.CreateDirectory(imagesDir);
        Directory.CreateDirectory(labelsDir);
        if (exportQaOverlay)
            Directory.CreateDirectory(Path.Combine(outputRoot, "qa"));
        if (exportForegroundMask)
            Directory.CreateDirectory(Path.Combine(outputRoot, "masks"));

        // Setup
        SetupCamera();
        PauseLiveTracking();
        LoadBackgroundImages();
        LoadRealBackgrounds();
        LoadEmpiricalPoseSamples();

        currentFrame = 0;
        isGenerating = true;
        _diagFrame = 0; // reset diagnostics counter each run
        _photometricSessionIndex = -1;
        _alphaDemotedCount = 0;
        _zeroVisibleDropCount = 0;
        WriteGenerationManifest("running");

        if (occluderCount > 0)
            Debug.LogWarning("[DataGen] Legacy flat occluders are enabled. Their synthetic " +
                "rectangles/ellipses are not recommended for production training data.");

        int nKps = solverKps != null ? solverKps.Length : trackingRig.keypoints.Count;
        Debug.Log($"[DataGen] Starting generation of {totalFrames} frames, " +
            $"{nKps} keypoints, render={renderResolution.x}→output={outputResolution.x}...");
        StartCoroutine(GenerationLoop());
    }

    /// <summary>
    /// Stops generation early.
    /// </summary>
    public void StopGeneration()
    {
        isGenerating = false;
        StopAllCoroutines();
        CleanupCamera();
        WriteGenerationManifest("stopped");
        Debug.Log($"[DataGen] Stopped at frame {currentFrame}/{totalFrames}.");
    }

    private IEnumerator GenerationLoop()
    {
        int maxFrames = totalFrames + 1;
        for (currentFrame = 0; currentFrame < maxFrames && isGenerating; currentFrame++)
        {
            // 1. Randomize hinge angle, or replay the angle coupled to a real camera pose.
            float hingeAngle = UnityEngine.Random.Range(hingeAngleRange.x, hingeAngleRange.y);
            EmpiricalPoseSample empirical = null;
            if (_empiricalSamples.Count > 0 && replayEmpiricalSequence)
            {
                int replayIndex = Mathf.Clamp(currentFrame - 1, 0, _empiricalSamples.Count - 1);
                empirical = _empiricalSamples[replayIndex];
                hingeAngle = randomizeEmpiricalHinge
                    ? RandomRange(hingeAngleRange) : empirical.hingeAngle;
                if (hingeController != null)
                    hingeController.RotationOffset = empirical.forearmRotationOffset;
            }
            else if (_empiricalSamples.Count > 0 && UnityEngine.Random.value < empiricalPoseProbability)
            {
                empirical = _empiricalSamples[UnityEngine.Random.Range(0, _empiricalSamples.Count)];
                hingeAngle = randomizeEmpiricalHinge
                    ? RandomRange(hingeAngleRange) : empirical.hingeAngle;
                if (hingeController != null)
                    hingeController.RotationOffset = empirical.forearmRotationOffset;
            }
            SetHingeAngle(hingeAngle);

            // 2. Replay a recorded camera-to-base transform, or use the exploration sampler.
            Pose cameraPose;
            _lastEmpiricalAzimuthDeltaDeg = 0f;
            _lastEmpiricalElevationDeltaDeg = 0f;
            _lastEmpiricalDistanceScale = 1f;
            _lastEmpiricalReferenceDistanceMeters = 0f;
            _lastEmpiricalOutputDistanceMeters = 0f;
            if (empirical != null)
            {
                Vector3 positionJitter = UnityEngine.Random.insideUnitSphere * empiricalTranslationJitterMeters;
                Quaternion rotationJitter = Quaternion.identity;
                if (empiricalRotationJitterDeg > 0f)
                {
                    rotationJitter = Quaternion.AngleAxis(
                        UnityEngine.Random.Range(-empiricalRotationJitterDeg, empiricalRotationJitterDeg),
                        UnityEngine.Random.onUnitSphere);
                }
                Vector3 referenceOffset = empirical.cameraPositionInBase;
                Vector3 augmentedOffset = referenceOffset;
                Quaternion orbitDelta = Quaternion.identity;
                _lastEmpiricalReferenceDistanceMeters = referenceOffset.magnitude;
                if (augmentEmpiricalCamera && referenceOffset.sqrMagnitude > 1e-8f)
                {
                    _lastEmpiricalAzimuthDeltaDeg = RandomRange(empiricalAzimuthDeltaDeg);
                    _lastEmpiricalElevationDeltaDeg = RandomRange(empiricalElevationDeltaDeg);
                    _lastEmpiricalDistanceScale = RandomRange(empiricalDistanceScaleRange);

                    Vector3 direction = referenceOffset.normalized;
                    float azimuth = Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg +
                        _lastEmpiricalAzimuthDeltaDeg;
                    float elevation = Mathf.Asin(Mathf.Clamp(direction.y, -1f, 1f)) * Mathf.Rad2Deg +
                        _lastEmpiricalElevationDeltaDeg;
                    elevation = Mathf.Clamp(elevation, -89f, 89f);
                    float azimuthRad = azimuth * Mathf.Deg2Rad;
                    float elevationRad = elevation * Mathf.Deg2Rad;
                    Vector3 augmentedDirection = new Vector3(
                        Mathf.Cos(elevationRad) * Mathf.Sin(azimuthRad),
                        Mathf.Sin(elevationRad),
                        Mathf.Cos(elevationRad) * Mathf.Cos(azimuthRad));
                    orbitDelta = Quaternion.FromToRotation(direction, augmentedDirection);

                    float minDistance = Mathf.Min(
                        empiricalDistanceClampMeters.x, empiricalDistanceClampMeters.y);
                    float maxDistance = Mathf.Max(
                        empiricalDistanceClampMeters.x, empiricalDistanceClampMeters.y);
                    float augmentedDistance = Mathf.Clamp(
                        referenceOffset.magnitude * _lastEmpiricalDistanceScale,
                        minDistance, maxDistance);
                    augmentedOffset = augmentedDirection * augmentedDistance;
                }
                _lastEmpiricalOutputDistanceMeters = augmentedOffset.magnitude;
                cameraPose = new Pose(
                    baseTransform.position + baseTransform.rotation *
                        (augmentedOffset + positionJitter),
                    baseTransform.rotation * orbitDelta *
                        empirical.cameraRotationInBase * rotationJitter);
            }
            else
            {
                float distance = UnityEngine.Random.value < closeRangeBias
                    ? UnityEngine.Random.Range(cameraDistance.x, Mathf.Min(closeRangeMax, cameraDistance.y))
                    : UnityEngine.Random.Range(cameraDistance.x, cameraDistance.y);
                float elevation, azimuth;
                if (orbitCamera)
                {
                    float t = totalFrames > 0 ? Mathf.PingPong((float)currentFrame / totalFrames * 2f, 1f) : 0f;
                    azimuth = frontAzimuthDeg + Mathf.Lerp(azimuthOffsetRange.x, azimuthOffsetRange.y, t);
                    elevation = Mathf.Clamp(
                        referenceElevationDeg + Mathf.Lerp(elevationOffsetRange.x, elevationOffsetRange.y, t),
                        -89f, 89f);
                }
                else
                {
                    SampleCameraAngles(out elevation, out azimuth);
                }
                cameraPose = ComputeCameraPose(distance, elevation, azimuth, hingeAngle);
            }

            // 3. Position camera
            PrepareCameraForFrame(cameraPose);

            // 4. Wait for the end of the frame to let URP/Unity render the main camera automatically
            yield return new WaitForEndOfFrame();

            if (currentFrame > 0)
            {
                int saveIndex = currentFrame - 1;

                // 6. Project keypoints at render resolution
                var labelsAtRender = ProjectKeypoints(cameraPose, renderCamera);

                // 6b. Validate keypoints against splat alpha. A failed keypoint is
                // demoted, while truncated frames with another valid target are kept.
                int alphaValidCount = ValidateKeypointAlpha(labelsAtRender);
                if (alphaValidCount == 0)
                {
                    _zeroVisibleDropCount++;
                    continue;
                }

                // 7. Compute crop. Arm-relative (matches device ComputeArcCrop) by default,
                //    so the arm's apparent size in the 192 crop matches inference.
                RectInt cropRect = empirical != null && replayEmpiricalCrop && empirical.hasRecordedCrop
                    ? empirical.recordedCrop
                    : armRelativeCrop
                        ? ComputeArmRelativeCrop(renderCamera, renderResolution.x, renderResolution.y)
                        : ComputeCenteredCrop(renderResolution.x, renderResolution.y);

                // 8-13. Composite + crop + resize: GPU or CPU path
                Texture2D modelInputImage;
                string backgroundFile = "";
                var cropLabels = new List<KeypointLabel>();

                if (useGpuPipeline && _dataGenCompositeMat != null)
                {
                    // ── GPU path: blit from _renderRT → 192², ReadPixels only 192² (28× less traffic) ──
                    Texture2D background = empirical != null ? empirical.pairedBackground : null;
                    if (_realBgTextures.Count > 0 && UnityEngine.Random.value < realBackgroundProbability)
                        background = GetRandomRealBackground();
                    else if (background == null && _backgroundTextures.Count > 0 && UnityEngine.Random.value < backgroundProbability)
                        background = GetRandomBackground();
                    if (background != null)
                        backgroundFile = Path.GetFileName(background.name);

                    bool alignedReference = empirical != null && background != null &&
                        background == empirical.pairedBackground;

                    cropRect = ApplyCropJitter(cropRect, renderResolution.x, renderResolution.y);

                    GPUCompositeAndCrop(background, alignedReference, cropRect, out modelInputImage);

                    float cropScaleX = (float)cropOutputSize.x / cropRect.width;
                    float cropScaleY = (float)cropOutputSize.y / cropRect.height;
                    foreach (var l in labelsAtRender)
                    {
                        int cx = l.x - cropRect.x;
                        int cy = l.y - cropRect.y;
                        cropLabels.Add(new KeypointLabel
                        {
                            name = l.name,
                            x = Mathf.RoundToInt(cx * cropScaleX),
                            y = Mathf.RoundToInt(cy * cropScaleY),
                            confidence = l.confidence,
                            visible = l.visible && cx >= 0 && cy >= 0 && cx < cropRect.width && cy < cropRect.height
                        });
                    }
                }
                else
                {
                    // ── CPU path (original, kept for A/B verification) ──
                    // 6. Read the rendered texture at supersample resolution
                    ReadRenderTexture();

                    Texture2D background = empirical != null ? empirical.pairedBackground : null;
                    if (_realBgTextures.Count > 0 && UnityEngine.Random.value < realBackgroundProbability)
                        background = GetRandomRealBackground();
                    else if (background == null && _backgroundTextures.Count > 0 && UnityEngine.Random.value < backgroundProbability)
                        background = GetRandomBackground();
                    if (background != null)
                        backgroundFile = Path.GetFileName(background.name);
                    Texture2D compositeRender = CompositeImage(_captureTex, background);

                    cropRect = ApplyCropJitter(cropRect, compositeRender.width, compositeRender.height);
                    Texture2D croppedImage = CropTexture(compositeRender, cropRect);
                    modelInputImage = ResizeTextureCPU(croppedImage, cropOutputSize.x, cropOutputSize.y);

                    float cropScaleX = (float)cropOutputSize.x / cropRect.width;
                    float cropScaleY = (float)cropOutputSize.y / cropRect.height;
                    foreach (var l in labelsAtRender)
                    {
                        int cx = l.x - cropRect.x;
                        int cy = l.y - cropRect.y;
                        cropLabels.Add(new KeypointLabel
                        {
                            name = l.name,
                            x = Mathf.RoundToInt(cx * cropScaleX),
                            y = Mathf.RoundToInt(cy * cropScaleY),
                            confidence = l.confidence,
                            visible = l.visible && cx >= 0 && cy >= 0 && cx < cropRect.width && cy < cropRect.height
                        });
                    }

                    if (croppedImage != null) Destroy(croppedImage);
                    if (compositeRender != _captureTex) Destroy(compositeRender);
                }

                // Photometric domain randomization (CPU, stays at 192² as today)
                ApplyPhotometricRandomization(modelInputImage, saveIndex);

                // Legacy flat cutouts are disabled in the scene and by default. This
                // remains only so an old serialized experiment can be reproduced.
                ApplyOccluderRandomization(modelInputImage, cropLabels);

                // Count after every operation that can alter visibility. Previously the
                // count was taken before occlusion, allowing all-invisible samples through.
                int visibleCount = 0;
                foreach (var kp in cropLabels) if (kp.visible) visibleCount++;
                if (visibleCount == 0)
                {
                    _zeroVisibleDropCount++;
                    if (currentFrame <= 5 || currentFrame % 250 == 0)
                        Debug.LogWarning($"[DataGen] Frame {saveIndex}: 0 visible keypoints — skipping.");
                }
                else if (currentFrame <= 5 || currentFrame % 100 == 0)
                {
                    Debug.Log($"[DataGen] Frame {saveIndex}: {visibleCount} visible keypoints " +
                        $"tip=({cropLabels[0].x},{cropLabels[0].y}) mid=({cropLabels[1].x},{cropLabels[1].y})");
                }

                // Save (async PNG write)
                if (visibleCount > 0)
                {
                    SaveFrame(saveIndex, modelInputImage, cropLabels, hingeAngle, cameraPose,
                        cropRect, empirical != null ? empirical.sourceStem : "", backgroundFile);

                    if (exportQaOverlay)
                    {
                        try
                        {
                            SaveQaOverlay(saveIndex, modelInputImage, cropLabels);
                        }
                        catch (System.Exception ex)
                        {
                            Debug.LogError($"[DataGen] QA save failed for frame {saveIndex}: {ex}");
                        }
                    }
                }

                int pendingWriteLimit = Mathf.Max(16, maxPendingPngWrites);
                while (isGenerating && _writeQueue != null &&
                       _writeQueue.Count > pendingWriteLimit &&
                       string.IsNullOrEmpty(_writeWorkerError))
                {
                    yield return null;
                }
                if (!string.IsNullOrEmpty(_writeWorkerError))
                {
                    Debug.LogError($"[DataGen] Stopping after PNG writer failure: {_writeWorkerError}");
                    isGenerating = false;
                }

                if (modelInputImage != null && modelInputImage != _reusableModelInputTex
                    && modelInputImage != _outputCaptureTex)
                    Destroy(modelInputImage);

                OnProgress?.Invoke(currentFrame, totalFrames);
            }
            // Frame 0 is warm-up: no yield return null needed, loop just
            // proceeds to next WaitForEndOfFrame directly (one editor frame per dataset frame).
        }

        bool writeFailed = !string.IsNullOrEmpty(_writeWorkerError);
        isGenerating = false;
        CleanupCamera();
        WriteGenerationManifest(writeFailed ? "failed" : "complete");
        Debug.Log($"[DataGen] Generation {(writeFailed ? "failed" : "complete")}! " +
            $"{currentFrame - 1} frame slots processed to {outputRoot}. " +
            $"Alpha-demoted keypoints={_alphaDemotedCount}, zero-visible drops={_zeroVisibleDropCount}.");
    }

    /// <summary>
    /// Sets the hinge angle by directly rotating the forearm transform.
    /// Falls back to TelemetrySplatAvatarController if available.
    /// </summary>
    private void SetHingeAngle(float angleDegrees)
    {
        if (hingeController != null)
        {
            // Dataset frames are independent poses. Runtime smoothing is correct for
            // BLE, but here it made the splat lag behind the newly sampled angle while
            // labels were projected at the requested angle. Snap this update, then
            // restore the normal runtime smoothing value.
            float storedSmoothing = hingeController.smoothingFactor;
            try
            {
                hingeController.smoothingFactor = 0f;
                hingeController.simulateInEditor = true;
                hingeController.simulatedAngle = angleDegrees;
                hingeController.SendMessage("Update", SendMessageOptions.DontRequireReceiver);
            }
            finally
            {
                hingeController.smoothingFactor = storedSmoothing;
            }
        }
        else
        {
            // Direct rotation fallback
            if (forearmTransform != null)
            {
                // Forearm rotates around its local X axis (default hinge axis)
                forearmTransform.localRotation = Quaternion.Euler(angleDegrees, 0f, 0f);
            }
        }
    }

    /// <summary>
    /// Derives the sector origin from the camera the operator placed at the physical
    /// participant-front position. The sector then spans right-to-left and front-to-top.
    /// </summary>
    public void DeriveFrontFromCamera()
    {
        Transform reference = frontReferenceTransform;
        if (reference == null && renderCamera != null) reference = renderCamera.transform;
        if (reference == null && Camera.main != null) reference = Camera.main.transform;
        if (reference == null)
        {
            Debug.LogWarning("[DataGen] Cannot derive front: assign Front Reference Transform or Render Camera.");
            return;
        }

        frontReferenceTransform = reference;
        Vector3 toCamera = reference.position - ArmTargetWorld(0f);
        if (toCamera.sqrMagnitude < 1e-8f)
        {
            Debug.LogWarning("[DataGen] Cannot derive front: reference camera is at the arm target.");
            return;
        }

        Vector3 direction = toCamera.normalized;
        frontAzimuthDeg = Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg;
        referenceElevationDeg = Mathf.Asin(Mathf.Clamp(direction.y, -1f, 1f)) * Mathf.Rad2Deg;

#if UNITY_EDITOR
        EditorUtility.SetDirty(this);
#endif
        Debug.Log($"[DataGen] Participant front derived from '{reference.name}': " +
            $"azimuth={frontAzimuthDeg:F1} deg, elevation={referenceElevationDeg:F1} deg.");
    }

    /// <summary>Returns the FK-consistent midpoint between elbow and forearm tip.</summary>
    public Vector3 ArmTargetWorld(float hingeAngleDeg)
    {
        if (baseTransform != null && sparseSolver != null)
        {
            DetectorKeypoint3D[] keypoints = sparseSolver.GetKeypoints();
            if (keypoints != null)
            {
                DetectorKeypoint3D elbow = default;
                DetectorKeypoint3D tip = default;
                bool hasElbow = false, hasTip = false;
                foreach (DetectorKeypoint3D kp in keypoints)
                {
                    if (!hasElbow && kp.name != null && kp.name.Contains("elbow"))
                    {
                        elbow = kp;
                        hasElbow = true;
                    }
                    if (!hasTip && kp.name != null && (kp.name.Contains("forearm_tip") || kp.name.Contains("forearm_end")))
                    {
                        tip = kp;
                        hasTip = true;
                    }
                }

                if (hasElbow && hasTip)
                {
                    Vector3 elbowLocal = KeypointGeometry.ApplyHingeInBaseLocal(
                        elbow, hingeAngleDeg, sparseSolver.HingeLocalPivot, sparseSolver.HingeLocalAxis);
                    Vector3 tipLocal = KeypointGeometry.ApplyHingeInBaseLocal(
                        tip, hingeAngleDeg, sparseSolver.HingeLocalPivot, sparseSolver.HingeLocalAxis);
                    tipLocal = ApplyForearmCalibration(tipLocal, sparseSolver.HingeLocalPivot);
                    return (baseTransform.TransformPoint(elbowLocal) + baseTransform.TransformPoint(tipLocal)) * 0.5f;
                }
            }
        }

        if (baseTransform != null && forearmTransform != null)
            return (baseTransform.position + forearmTransform.position) * 0.5f;
        return baseTransform != null ? baseTransform.position : Vector3.zero;
    }

    private Vector3 ApplyForearmCalibration(Vector3 hingedBaseLocal, Vector3 hingePivot)
    {
        if (hingeController == null)
            return hingedBaseLocal;
        return hingePivot + hingeController.ForearmRotationOffsetDelta *
            (hingedBaseLocal - hingePivot);
    }

    private Vector3 WorldToRenderScreen(Camera cam, Vector3 worldPosition)
    {
        Vector3 screen = cam.WorldToScreenPoint(worldPosition);
        if (flipVertically)
            screen.y = renderResolution.y - 1 - screen.y;
        return screen;
    }

    private void SampleCameraAngles(out float elevationDeg, out float azimuthDeg)
    {
        if (UnityEngine.Random.value < fullSphereTailProbability)
        {
            elevationDeg = RandomRange(cameraElevation);
            azimuthDeg = RandomRange(cameraAzimuth);
            return;
        }

        azimuthDeg = frontAzimuthDeg + RandomRange(azimuthOffsetRange);
        elevationDeg = Mathf.Clamp(referenceElevationDeg + RandomRange(elevationOffsetRange), -89f, 89f);
    }

    /// <summary>
    /// Computes a sector-sampled camera pose and deliberately places the FK arm target
    /// across the image. Radius is sampled uniformly by area so the new distribution
    /// does not quietly remain center-heavy.
    /// </summary>
    private Pose ComputeCameraPose(float distance, float elevationDeg, float azimuthDeg, float hingeAngleDeg)
    {
        Vector3 targetPoint = ArmTargetWorld(hingeAngleDeg);

        float elevRad = elevationDeg * Mathf.Deg2Rad;
        float azimRad = azimuthDeg * Mathf.Deg2Rad;
        Vector3 camDir = new Vector3(
            Mathf.Cos(elevRad) * Mathf.Sin(azimRad),
            Mathf.Sin(elevRad),
            Mathf.Cos(elevRad) * Mathf.Cos(azimRad));
        Vector3 camPos = targetPoint + camDir * distance;

        Vector3 jitter = UnityEngine.Random.insideUnitSphere * lookAtJitterMeters;
        Vector3 aimDirection = (targetPoint + jitter - camPos).normalized;
        Vector3 up = Mathf.Abs(Vector3.Dot(aimDirection, Vector3.up)) > 0.98f
            ? Vector3.forward
            : Vector3.up;
        Quaternion centeredRotation = Quaternion.LookRotation(aimDirection, up);

        bool peripheral = UnityEngine.Random.value < offAxisProbability;
        float configuredMin = Mathf.Max(0f, Mathf.Min(offAxisRadiusFraction.x, offAxisRadiusFraction.y));
        float configuredMax = Mathf.Max(configuredMin, Mathf.Max(offAxisRadiusFraction.x, offAxisRadiusFraction.y));
        float radiusMin = peripheral ? Mathf.Max(configuredMin, centeredBandFraction) : 0f;
        float radiusMax = peripheral ? configuredMax : centeredBandFraction;
        radiusMax = Mathf.Max(radiusMin, radiusMax);

        float radius = Mathf.Sqrt(UnityEngine.Random.Range(radiusMin * radiusMin, radiusMax * radiusMax));
        float angle = UnityEngine.Random.Range(0f, Mathf.PI * 2f);
        float normalizedX = Mathf.Cos(angle) * radius;
        float normalizedY = Mathf.Sin(angle) * radius;

        float aspect = renderResolution.y > 0 ? (float)renderResolution.x / renderResolution.y : 1f;
        float verticalTan = Mathf.Tan((renderCamera != null ? renderCamera.fieldOfView : 60f) * 0.5f * Mathf.Deg2Rad);
        float horizontalTan = verticalTan * aspect;
        Vector3 targetRayCamera = new Vector3(
            normalizedX * horizontalTan,
            normalizedY * verticalTan,
            1f).normalized;

        Quaternion offAxis = Quaternion.FromToRotation(Vector3.forward, targetRayCamera);
        Quaternion camRot = centeredRotation * Quaternion.Inverse(offAxis);
        return new Pose(camPos, camRot);
    }

    /// <summary>
    /// Positions the camera.  targetTexture is assigned once in SetupCamera
    /// and stays assigned for the whole run to avoid Game View restoration overhead.
    /// </summary>
    private void PrepareCameraForFrame(Pose cameraPose)
    {
        if (renderCamera != null)
            renderCamera.transform.SetPositionAndRotation(cameraPose.position, cameraPose.rotation);
    }

    /// <summary>
    /// Restores the camera's original target texture.
    /// </summary>
    private void RestoreCamera()
    {
        if (renderCamera != null)
        {
            // Restore original target texture so Game View is not blacked out
            renderCamera.targetTexture = _storedTargetTexture;
        }
    }

    /// <summary>
    /// Reads the render texture from GPU back to a CPU Texture2D at render resolution.
    /// When flipVertically is enabled, corrects the top-down ReadPixels capture (Direct3D)
    /// to bottom-up memory, so labels and pixels share the same coordinate space for the
    /// entire pipeline (composite, crop, occluders, QA, save).
    /// </summary>
    private void ReadRenderTexture()
    {
        RenderTexture.active = _renderRT;
        _captureTex.ReadPixels(new Rect(0, 0, renderResolution.x, renderResolution.y), 0, 0);
        _captureTex.Apply();
        RenderTexture.active = null;

        // Normalize to bottom-up memory (labels are bottom-up from WorldToScreenPoint).
        // On Direct3D, ReadPixels captures top-down — flip back.
        if (flipVertically)
            FlipPixelsInPlace(_captureTex);
    }

    /// <summary>
    /// In-place V-flip of a Texture2D's pixel rows.
    /// </summary>
    private static void FlipPixelsInPlace(Texture2D tex)
    {
        int w = tex.width, h = tex.height;
        Color32[] pixels = tex.GetPixels32();
        for (int y = 0; y < h / 2; y++)
        {
            int top = y * w, bot = (h - 1 - y) * w;
            for (int x = 0; x < w; x++)
            {
                (pixels[top + x], pixels[bot + x]) = (pixels[bot + x], pixels[top + x]);
            }
        }
        tex.SetPixels32(pixels);
        tex.Apply();
    }

    /// <summary>
    /// Composites the rendered splat image over a background at render resolution.
    /// Uses alpha blending: the splats are rendered with alpha, 
    /// background fills the opaque areas.
    /// </summary>
    private Texture2D CompositeImage(Texture2D splatImage, Texture2D backgroundTex)
    {
        int rw = renderResolution.x;
        int rh = renderResolution.y;
        var result = new Texture2D(rw, rh, TextureFormat.RGBA32, false);
        Color32[] splatPixels = splatImage.GetPixels32();
        Color32[] resultPixels = _reusableCompositeBuf1024 != null && _reusableCompositeBuf1024.Length >= splatPixels.Length
            ? _reusableCompositeBuf1024 : new Color32[splatPixels.Length];

        if (backgroundTex != null)
        {
            // If background is already at render resolution (real backgrounds are
            // preloaded at that size, and synthetic are now pre-resized in GetRandomBackground),
            // use it directly.  Otherwise center-crop + CPU-resize.
            Color32[] bgPixels;
            if (backgroundTex.width == rw && backgroundTex.height == rh)
            {
                bgPixels = backgroundTex.GetPixels32();
            }
            else
            {
                // Rare fallback: should only happen for non-preloaded backgrounds
                if (_reusableBgResized != null) Destroy(_reusableBgResized);
                _reusableBgResized = CenterSquareResize(backgroundTex, rw);
                bgPixels = _reusableBgResized.GetPixels32();
            }

            for (int y = 0; y < rh; y++)
            {
                int rowOffset = y * rw;

                for (int x = 0; x < rw; x++)
                {
                    int idx = rowOffset + x;
                    Color bg = bgPixels[idx];
                    Color fg = splatPixels[idx];
                    float alpha = fg.a;
                    resultPixels[idx] = new Color(
                        fg.r * alpha + bg.r * (1f - alpha),
                        fg.g * alpha + bg.g * (1f - alpha),
                        fg.b * alpha + bg.b * (1f - alpha),
                        1f
                    );
                }
            }
        }
        else
        {
            Color bg = GetSolidBackgroundColor();

            for (int i = 0; i < splatPixels.Length; i++)
            {
                Color fg = splatPixels[i];
                float alpha = fg.a;
                resultPixels[i] = new Color(
                    fg.r * alpha + bg.r * (1f - alpha),
                    fg.g * alpha + bg.g * (1f - alpha),
                    fg.b * alpha + bg.b * (1f - alpha),
                    1f
                );
            }
        }

        // Mirror pixels horizontally if enabled
        if (mirrorHorizontally)
        {
            Color32[] mirroredPixels = new Color32[resultPixels.Length];
            for (int y = 0; y < rh; y++)
            {
                for (int x = 0; x < rw; x++)
                {
                    mirroredPixels[y * rw + x] = resultPixels[y * rw + (rw - 1 - x)];
                }
            }
            resultPixels = mirroredPixels;
        }



        result.SetPixels32(resultPixels);
        result.Apply();
        return result;
    }

    /// <summary>
    /// Resizes a texture to the target dimensions.
    /// </summary>
    private Texture2D ResizeTexture(Texture2D source, int width, int height)
    {
        var rt = RenderTexture.GetTemporary(width, height, 0, RenderTextureFormat.ARGB32);
        rt.filterMode = FilterMode.Bilinear;
        RenderTexture.active = rt;
        Graphics.Blit(source, rt);

        var result = new Texture2D(width, height, TextureFormat.RGBA32, false);
        result.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        result.Apply();

        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);
        return result;
    }

    /// <summary>
    /// CPU bilinear resize — deterministic, no hidden vertical flip.
    /// Used for the crop -> model-input step where the exact pixel-to-label
    /// correspondence matters. ResizeTexture (Graphics.Blit) is fine for
    /// backgrounds where only the appearance matters.
    /// </summary>
    private Texture2D ResizeTextureCPU(Texture2D source, int dstW, int dstH)
    {
        var result = new Texture2D(dstW, dstH, TextureFormat.RGBA32, false);
        Color32[] src = source.GetPixels32();
        Color32[] dst = new Color32[dstW * dstH];
        int srcW = source.width;
        int srcH = source.height;

        for (int dy = 0; dy < dstH; dy++)
        {
            float sy = (dy + 0.5f) * srcH / dstH - 0.5f;
            int iy = Mathf.Clamp((int)sy, 0, srcH - 2);
            float fy = sy - iy;

            for (int dx = 0; dx < dstW; dx++)
            {
                float sx = (dx + 0.5f) * srcW / dstW - 0.5f;
                int ix = Mathf.Clamp((int)sx, 0, srcW - 2);
                float fx = sx - ix;

                Color32 c00 = src[iy * srcW + ix];
                Color32 c10 = src[iy * srcW + ix + 1];
                Color32 c01 = src[(iy + 1) * srcW + ix];
                Color32 c11 = src[(iy + 1) * srcW + ix + 1];

                float r = (1 - fx) * (1 - fy) * c00.r + fx * (1 - fy) * c10.r + (1 - fx) * fy * c01.r + fx * fy * c11.r;
                float g = (1 - fx) * (1 - fy) * c00.g + fx * (1 - fy) * c10.g + (1 - fx) * fy * c01.g + fx * fy * c11.g;
                float b = (1 - fx) * (1 - fy) * c00.b + fx * (1 - fy) * c10.b + (1 - fx) * fy * c01.b + fx * fy * c11.b;

                dst[dy * dstW + dx] = new Color32((byte)r, (byte)g, (byte)b, 255);
            }
        }

        result.SetPixels32(dst);
        result.Apply();
        return result;
    }

    /// <summary>
    /// Center-crops a texture to a square (preserving aspect ratio), then
    /// CPU-resizes to the target size.  No hidden flips — deterministic and
    /// upright.  Used for backgrounds so round objects stay round.
    /// </summary>
    private static Texture2D CenterSquareResize(Texture2D source, int targetSize)
    {
        int srcW = source.width, srcH = source.height;
        int cropSize = Mathf.Min(srcW, srcH);
        int cropX = (srcW - cropSize) / 2;
        int cropY = (srcH - cropSize) / 2;

        // Crop to square
        Color32[] srcPixels = source.GetPixels32();
        Color32[] square = new Color32[cropSize * cropSize];
        for (int y = 0; y < cropSize; y++)
            for (int x = 0; x < cropSize; x++)
                square[y * cropSize + x] = srcPixels[(cropY + y) * srcW + (cropX + x)];

        // Bilinear resize to target
        var result = new Texture2D(targetSize, targetSize, TextureFormat.RGBA32, false);
        Color32[] dst = new Color32[targetSize * targetSize];

        for (int dy = 0; dy < targetSize; dy++)
        {
            float sy = (dy + 0.5f) * cropSize / targetSize - 0.5f;
            int iy = Mathf.Clamp((int)sy, 0, cropSize - 2);
            float fy = sy - iy;

            for (int dx = 0; dx < targetSize; dx++)
            {
                float sx = (dx + 0.5f) * cropSize / targetSize - 0.5f;
                int ix = Mathf.Clamp((int)sx, 0, cropSize - 2);
                float fx = sx - ix;

                Color32 c00 = square[iy * cropSize + ix];
                Color32 c10 = square[iy * cropSize + ix + 1];
                Color32 c01 = square[(iy + 1) * cropSize + ix];
                Color32 c11 = square[(iy + 1) * cropSize + ix + 1];

                float r = (1 - fx) * (1 - fy) * c00.r + fx * (1 - fy) * c10.r + (1 - fx) * fy * c01.r + fx * fy * c11.r;
                float g = (1 - fx) * (1 - fy) * c00.g + fx * (1 - fy) * c10.g + (1 - fx) * fy * c01.g + fx * fy * c11.g;
                float b = (1 - fx) * (1 - fy) * c00.b + fx * (1 - fy) * c10.b + (1 - fx) * fy * c01.b + fx * fy * c11.b;

                dst[dy * targetSize + dx] = new Color32((byte)r, (byte)g, (byte)b, 255);
            }
        }

        result.SetPixels32(dst);
        result.Apply();
        return result;
    }

    /// <summary>
    /// Projects solver keypoints from 3D world space to 2D screen coordinates.
    /// Uses the same hinge math as SparsePoseSolver (lines ~1237-1243):
    /// base-group points via baseTransform.TransformPoint(localPosition * scale);
    /// forearm-group points rotated about HingeLocalPivot around HingeLocalAxis.
    /// </summary>
    private List<KeypointLabel> ProjectKeypoints(Pose cameraPose, Camera cam)
    {
        var labels = new List<KeypointLabel>();

        // Source keypoints: solver (preferred) or tracking rig (fallback)
        DetectorKeypoint3D[] srcKeypoints = null;
        Vector3 hingePivot, hingeAxis, baseScale;

        if (sparseSolver != null)
        {
            srcKeypoints = sparseSolver.GetKeypoints();
            hingePivot = sparseSolver.HingeLocalPivot;
            hingeAxis  = sparseSolver.HingeLocalAxis;
            // VISUAL scale on purpose: this labels pixels in an image of the RENDERED splat,
            // so the keypoints must land on the render, not on the physical arm. Every other
            // consumer uses PhysicalKeypointScale.
            baseScale  = sparseSolver.BaseKeypointScale;
        }
        else if (trackingRig != null)
        {
            // Fallback: convert TrackingRig keypoints to DetectorKeypoint3D format
            var rigKps = trackingRig.keypoints;
            srcKeypoints = new DetectorKeypoint3D[rigKps.Count];
            for (int i = 0; i < rigKps.Count; i++)
            {
                srcKeypoints[i] = new DetectorKeypoint3D
                {
                    name = rigKps[i].name,
                    localPosition = rigKps[i].localPosition,
                    group = rigKps[i].category == TrackingRig.KeypointCategory.Base ||
                            rigKps[i].category == TrackingRig.KeypointCategory.ElbowPivot
                            ? KeypointGroup.Base : KeypointGroup.Forearm,
                    minConfidence = 0f
                };
            }
            hingePivot = Vector3.zero;
            hingeAxis  = Vector3.right;
            baseScale  = baseTransform.lossyScale;
        }
        else
        {
            return labels;
        }

        int w = renderResolution.x;
        int h = renderResolution.y;
        Vector3 camForward = cameraPose.rotation * Vector3.forward;
        float hingeAngle = GetCurrentHingeAngle();

        // Diagnostics: log projection setup once per run (first frame)
        bool logDiag = (_diagFrame == 0);
        if (logDiag)
        {
            Debug.Log($"[DataGen] Projection setup: baseT={baseTransform.name} pos={baseTransform.position} rot={baseTransform.rotation.eulerAngles} scale={baseTransform.lossyScale}");
            Debug.Log($"[DataGen] forearmT={forearmTransform?.name ?? "null"} pos={forearmTransform?.position} localRot={forearmTransform?.localRotation.eulerAngles}");
            Debug.Log($"[DataGen] hingeAngle={hingeAngle:F1} pivot={hingePivot} axis={hingeAxis} baseScale={baseScale}");
            Debug.Log($"[DataGen] cam px={cam.pixelWidth}x{cam.pixelHeight} pos={cam.transform.position} rot={cam.transform.rotation.eulerAngles}");
            Debug.Log($"[DataGen] cam targetTex={cam.targetTexture?.name} ({cam.targetTexture?.width}x{cam.targetTexture?.height})");
            Debug.Log($"[DataGen] solver kp count={srcKeypoints.Length}");
            foreach (var kp in srcKeypoints)
                Debug.Log($"[DataGen]   solver kp: {kp.name} local={kp.localPosition} group={kp.group}");
        }

        for (int i = 0; i < srcKeypoints.Length; i++)
        {
            var kp = srcKeypoints[i];
            var label = new KeypointLabel
            {
                name = kp.name,
                x = 0, y = 0,
                confidence = 0f,
                visible = false
            };

            // Compute world position from baseTransform hierarchy.
            // Avoid KeypointGeometry.ToWorld because baseScale may differ from
            // lossyScale and the solver keypoints may not match splat geometry.
            Vector3 worldPos;
            if (kp.group == KeypointGroup.Forearm)
            {
                // Forearm keypoint: rotate about hinge pivot in base-local space,
                // then transform through baseTransform hierarchy (which applies correct scale/rotation).
                Quaternion R = Quaternion.AngleAxis(hingeAngle, hingeAxis.normalized);
                Vector3 baseLocal = hingePivot + R * (kp.localPosition - hingePivot);
                baseLocal = ApplyForearmCalibration(baseLocal, hingePivot);
                worldPos = baseTransform.TransformPoint(baseLocal);
            }
            else
            {
                // Base keypoint (e.g. elbow_pivot): no hinge rotation.
                worldPos = baseTransform.TransformPoint(kp.localPosition);
            }

            if (logDiag)
                Debug.Log($"[DataGen]   kp '{kp.name}': worldPos={worldPos}");

            // Project to screen
            Vector3 screenPoint = WorldToRenderScreen(cam, worldPos);

            if (logDiag)
                Debug.Log($"[DataGen]   kp '{kp.name}': screenPoint={screenPoint} z={screenPoint.z}");

            bool inBounds = screenPoint.x >= 0 && screenPoint.x <= cam.pixelWidth &&
                           screenPoint.y >= 0 && screenPoint.y <= cam.pixelHeight &&
                           screenPoint.z > 0;

            if (!inBounds)
            {
                label.x = Mathf.Clamp(Mathf.RoundToInt(screenPoint.x), 0, cam.pixelWidth - 1);
                label.y = Mathf.Clamp(Mathf.RoundToInt(screenPoint.y), 0, cam.pixelHeight - 1);
                label.visible = false;
                label.confidence = 0f;
            }
            else
            {
                // Check self-occlusion: is the keypoint behind the base splat's bounding box?
                // Splats don't write depth reliably, so use a geometric ray test against
                // the base renderer's oriented AABB.  Forearm keypoints that fall behind
                // the base (e.g. when the forearm rotates behind the base from the camera's
                // viewpoint) are marked invisible to avoid training on hidden points.
                bool occluded = false;
                if (kp.group == KeypointGroup.Forearm && baseRenderer != null && baseRenderer.asset != null)
                {
                    Vector3 rayDir = worldPos - cam.transform.position;
                    float rayDist = rayDir.magnitude;
                    if (rayDist > 0.001f)
                    {
                        rayDir /= rayDist;
                        // Transform ray into the base renderer's local space for AABB intersection
                        Matrix4x4 baseWorldToLocal = baseRenderer.transform.worldToLocalMatrix;
                        Vector3 rayOriginLocal = baseWorldToLocal.MultiplyPoint3x4(cam.transform.position);
                        Vector3 rayDirLocal = baseWorldToLocal.MultiplyVector(rayDir);
                        Vector3 aabbMin = baseRenderer.asset.boundsMin;
                        Vector3 aabbMax = baseRenderer.asset.boundsMax;
                        Bounds aabb = new Bounds((aabbMin + aabbMax) * 0.5f, aabbMax - aabbMin);
                        if (aabb.IntersectRay(new Ray(rayOriginLocal, rayDirLocal), out float hitDist))
                        {
                            // If the base AABB is significantly in front of the keypoint, it's occluded
                            occluded = (hitDist < rayDist * 0.9f);
                        }
                    }
                }

                label.x = Mathf.RoundToInt(screenPoint.x);
                label.y = Mathf.RoundToInt(screenPoint.y);
                label.visible = !occluded;
                label.confidence = occluded ? 0f : 1f;
            }

            if (mirrorHorizontally)
                label.x = w - 1 - label.x;

            labels.Add(label);
        }

        // Derive forearm_mid from the transform hierarchy directly.
        // Uses the same hinge-pivot + rotation math, then averages the base-local positions.
        Vector3 pivotLocal = Vector3.zero;
        Vector3 tipLocal = Vector3.zero;
        bool havePivot = false, haveTip = false;
        foreach (var kp in srcKeypoints)
        {
            if (kp.name.Contains("elbow_pivot")) { pivotLocal = kp.localPosition; havePivot = true; }
            if (kp.name.Contains("forearm_end") || kp.name.Contains("forearm_tip")) { tipLocal = kp.localPosition; haveTip = true; }
        }
        if (havePivot && haveTip)
        {
            Quaternion R = Quaternion.AngleAxis(hingeAngle, hingeAxis.normalized);
            Vector3 tipBaseLocal = hingePivot + R * (tipLocal - hingePivot);
            tipBaseLocal = ApplyForearmCalibration(tipBaseLocal, hingePivot);
            Vector3 midBaseLocal = (pivotLocal + tipBaseLocal) * 0.5f;
            Vector3 midWorld = baseTransform.TransformPoint(midBaseLocal);

            Vector3 toMid = midWorld - cameraPose.position;
            float dotMid = Vector3.Dot(camForward, toMid.normalized);

            var midLabel = new KeypointLabel { name = "forearm_mid", x = 0, y = 0, confidence = 0f, visible = false };

            if (dotMid > 0.05f)
            {
                Vector3 midSP = WorldToRenderScreen(cam, midWorld);
                bool midInBounds = midSP.x >= 0 && midSP.x <= cam.pixelWidth &&
                                   midSP.y >= 0 && midSP.y <= cam.pixelHeight &&
                                   midSP.z > 0;
                if (midInBounds)
                {
                    midLabel.x = Mathf.RoundToInt(midSP.x);
                    midLabel.y = Mathf.RoundToInt(midSP.y);
                    midLabel.visible = true;
                    midLabel.confidence = 1f;

                    if (mirrorHorizontally) midLabel.x = w - 1 - midLabel.x;
                }
                else
                {
                    midLabel.x = Mathf.Clamp(Mathf.RoundToInt(midSP.x), 0, cam.pixelWidth - 1);
                    midLabel.y = Mathf.Clamp(Mathf.RoundToInt(midSP.y), 0, cam.pixelHeight - 1);
                }
            }
            labels.Add(midLabel);

            if (logDiag)
                Debug.Log($"[DataGen]   derived 'forearm_mid': midBaseLocal={midBaseLocal} midWorld={midWorld} screen={midLabel.x},{midLabel.y} visible={midLabel.visible}");
        }

        // Keep 3 keypoints for the 3-channel ForearmKeypointDetector:
        //   channel 0 = forearm_tip
        //   channel 1 = forearm_mid
        //   channel 2 = elbow_hinge (static, base-group)
        //
        // Rename elbow_pivot → elbow_hinge for clarity in the exported labels.
        for (int i = 0; i < labels.Count; i++)
        {
            if (labels[i].name.Contains("elbow_pivot"))
                labels[i].name = "elbow_hinge";
        }

        // Filter to only the three expected keypoints
        for (int i = labels.Count - 1; i >= 0; i--)
        {
            string n = labels[i].name;
            if (!n.Contains("forearm_tip") && !n.Contains("forearm_end")
                && !n.Contains("forearm_mid") && !n.Contains("elbow_hinge"))
            {
                labels.RemoveAt(i);
            }
        }

        // Enforce canonical order: tip (0), mid (1), hinge (2).
        // The dataset and ONNX export scripts expect this fixed channel layout.
        labels.Sort((a, b) =>
        {
            int Order(string name)
            {
                if (name.Contains("forearm_tip") || name.Contains("forearm_end")) return 0;
                if (name.Contains("forearm_mid")) return 1;
                if (name.Contains("elbow_hinge")) return 2;
                return 99;
            }
            return Order(a.name).CompareTo(Order(b.name));
        });

        _diagFrame++;
        return labels;
    }

    /// <summary>
    /// Returns the current hinge angle in degrees by reading the forearm's
    /// local rotation about the hinge axis.
    /// </summary>
    private float GetCurrentHingeAngle()
    {
        if (hingeController != null)
            return hingeController.CurrentAngle;

        if (sparseSolver != null)
        {
            Vector3 axis = sparseSolver.HingeLocalAxis.normalized;
            Quaternion localRot = forearmTransform.localRotation;
            float angle;
            localRot.ToAngleAxis(out angle, out Vector3 rotAxis);
            if (Vector3.Dot(rotAxis, axis) < 0) angle = -angle;
            return angle;
        }

        // Fallback: read forearm local rotation around the hinge axis
        Quaternion q = forearmTransform.localRotation;
        Vector3 upAxis = Vector3.right; // default hinge axis
        q.ToAngleAxis(out float a, out Vector3 ra);
        if (Vector3.Dot(ra, upAxis) < 0) a = -a;
        return a;
    }

    /// <summary>
    /// Saves the output-resolution image as PNG and the labels as JSON.
    /// Image is already pre-flipped if flipVertically was enabled in the main loop.
    /// </summary>
    private void SaveFrame(int frameIndex, Texture2D image, List<KeypointLabel> labels,
        float hingeAngle, Pose cameraPose, RectInt sourceCrop, string replaySource,
        string backgroundFile)
    {
        string imageFileName = $"{frameIndex:D5}.png";
        string labelFileName = $"{frameIndex:D5}.json";

        string imagePath = Path.Combine(outputRoot, "images", imageFileName);
        string labelPath = Path.Combine(outputRoot, "labels", labelFileName);

        // Encode on main thread (192x192 is <1ms), write async
        byte[] pngData = image.EncodeToPNG();
        _writeQueue.Enqueue((pngData, imagePath));

        string foregroundMaskFile = "";
        if (exportForegroundMask && _foregroundMaskTex != null)
        {
            foregroundMaskFile = imageFileName;
            string maskPath = Path.Combine(outputRoot, "masks", foregroundMaskFile);
            _writeQueue.Enqueue((_foregroundMaskTex.EncodeToPNG(), maskPath));
        }

        // Labels are in bottom-up space; PNG is top-down.  Flip y so the
        // JSON coords match what PIL reads from the PNG.
        var topDownLabels = new List<KeypointLabel>();
        int h = cropOutputSize.y;
        foreach (var kp in labels)
        {
            topDownLabels.Add(new KeypointLabel
            {
                name = kp.name,
                x = kp.x,
                y = h - 1 - kp.y,
                confidence = kp.confidence,
                visible = kp.visible
            });
        }

        var frameLabel = new FrameLabel
        {
            frame_index = frameIndex,
            hinge_angle_degrees = hingeAngle,
            camera_position = cameraPose.position,
            camera_rotation = cameraPose.rotation,
            keypoints = topDownLabels,
            image_width = cropOutputSize.x,
            image_height = cropOutputSize.y,
            image_file = imageFileName,
            foreground_mask_file = foregroundMaskFile,
            background_file = backgroundFile,
            source = string.IsNullOrEmpty(replaySource)
                ? "synthetic"
                : "synthetic_empirical:" + replaySource,
            synthetic_augmentation = new SyntheticAugmentationLabel
            {
                empirical_reference_stem = replaySource,
                // Group key for the val split. An empirical frame groups with every
                // other render of the same reference pose; a random-prior frame is
                // genuinely independent, so it gets a group of its own.
                session_id = string.IsNullOrEmpty(replaySource)
                    ? $"random:{frameIndex}"
                    : "ref:" + replaySource,
                empirical_azimuth_delta_degrees = _lastEmpiricalAzimuthDeltaDeg,
                empirical_elevation_delta_degrees = _lastEmpiricalElevationDeltaDeg,
                empirical_distance_scale = _lastEmpiricalDistanceScale,
                empirical_reference_distance_meters = _lastEmpiricalReferenceDistanceMeters,
                empirical_output_distance_meters = _lastEmpiricalOutputDistanceMeters,
                applied_gamma = _lastAppliedGamma,
                applied_brightness = _lastAppliedBrightness,
                applied_contrast = _lastAppliedContrast,
                applied_tint_r = _lastAppliedTintR,
                applied_tint_b = _lastAppliedTintB
            },
            crop_rect = new RectLabel
            {
                x = sourceCrop.x,
                y = renderResolution.y - sourceCrop.y - sourceCrop.height,
                width = sourceCrop.width,
                height = sourceCrop.height
            }
        };

        string json = JsonUtility.ToJson(frameLabel, true);
        File.WriteAllText(labelPath, json);
    }

    /// <summary>
    /// Exports a QA overlay image with keypoint dots drawn on the frame.
    /// Saved to qa/ folder alongside training data — NOT used for training.
    /// Image memory is bottom-up; labels share the same space.  EncodeToPNG
    /// converts to top-down, producing an upright PNG with markers on the arm.
    /// </summary>
    private void SaveQaOverlay(int frameIndex, Texture2D image, List<KeypointLabel> labels)
    {
        string qaDir = Path.Combine(outputRoot, "qa");
        Directory.CreateDirectory(qaDir);

        int w = cropOutputSize.x;
        int h = cropOutputSize.y;
        var overlay = new Texture2D(w, h, TextureFormat.RGBA32, false);
        overlay.SetPixels32(image.GetPixels32());
        overlay.Apply();

        // Draw the kinematic chain first, then named markers. The previous all-red
        // crosses made it impossible to tell tip/mid/hinge apart during QA.
        KeypointLabel tip = null, mid = null, hinge = null;
        foreach (var kp in labels)
        {
            if (kp.name.Contains("forearm_tip") || kp.name.Contains("forearm_end")) tip = kp;
            else if (kp.name.Contains("forearm_mid")) mid = kp;
            else if (kp.name.Contains("elbow_hinge")) hinge = kp;
        }

        Color skeleton = new Color(1f, 1f, 1f, 0.85f);
        if (tip != null && mid != null && tip.visible && mid.visible)
            DrawQaLine(overlay, tip.x, tip.y, mid.x, mid.y, skeleton);
        if (mid != null && hinge != null && mid.visible && hinge.visible)
            DrawQaLine(overlay, mid.x, mid.y, hinge.x, hinge.y, skeleton);

        foreach (var kp in labels)
            DrawQaMarker(overlay, kp, QaMarkerColor(kp.name));
        overlay.Apply();

        string qaPath = Path.Combine(outputRoot, "qa", $"{frameIndex:D5}.png");
        _writeQueue.Enqueue((overlay.EncodeToPNG(), qaPath)); // async write, same worker as images
        Destroy(overlay);
    }

    private static Color QaMarkerColor(string name)
    {
        if (name.Contains("forearm_tip") || name.Contains("forearm_end"))
            return new Color(1f, 0.55f, 0.1f, 1f); // orange, matches the scene tip gizmo
        if (name.Contains("forearm_mid"))
            return new Color(0.2f, 1f, 0.25f, 1f); // green
        return new Color(0.1f, 0.85f, 1f, 1f);     // cyan elbow/hinge
    }

    private static void DrawQaMarker(Texture2D image, KeypointLabel kp, Color color)
    {
        int w = image.width, h = image.height;
        int cx = kp.x, cy = kp.y;
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) return;

        if (kp.visible)
        {
            for (int d = -4; d <= 4; d++)
            {
                SetQaPixel(image, cx + d, cy, color);
                SetQaPixel(image, cx, cy + d, color);
            }
        }
        else
        {
            // Hollow square means the geometric point is in-frame but not a target
            // (self-occluded or rejected by the splat-alpha check).
            for (int d = -4; d <= 4; d++)
            {
                SetQaPixel(image, cx + d, cy - 4, color);
                SetQaPixel(image, cx + d, cy + 4, color);
                SetQaPixel(image, cx - 4, cy + d, color);
                SetQaPixel(image, cx + 4, cy + d, color);
            }
        }
    }

    private static void DrawQaLine(Texture2D image, int x0, int y0, int x1, int y1, Color color)
    {
        int dx = Mathf.Abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
        int dy = -Mathf.Abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
        int error = dx + dy;
        while (true)
        {
            SetQaPixel(image, x0, y0, color);
            if (x0 == x1 && y0 == y1) break;
            int doubled = 2 * error;
            if (doubled >= dy) { error += dy; x0 += sx; }
            if (doubled <= dx) { error += dx; y0 += sy; }
        }
    }

    private static void SetQaPixel(Texture2D image, int x, int y, Color color)
    {
        if (x >= 0 && x < image.width && y >= 0 && y < image.height)
            image.SetPixel(x, y, color);
    }

    private void OnDestroy()
    {
        if (isGenerating)
            StopGeneration();
    }

    private Color GetSolidBackgroundColor()
    {
        if (useFixedSolidBackground)
            return defaultBackgroundColor;

        float h = UnityEngine.Random.value;
        float s = UnityEngine.Random.Range(0.05f, 0.4f);
        float l = UnityEngine.Random.Range(0.1f, 0.5f);
        if (s == 0f)
            return new Color(l, l, l, 1f);

        float q = l < 0.5f ? l * (1f + s) : l + s - l * s;
        float p = 2f * l - q;
        return new Color(
            HueToRgb(p, q, h + 1f / 3f),
            HueToRgb(p, q, h),
            HueToRgb(p, q, h - 1f / 3f),
            1f);
    }

    /// <summary>HSL hue-to-RGB helper (used by randomized solid color backgrounds).</summary>
    private static float HueToRgb(float p, float q, float t)
    {
        if (t < 0) t += 1;
        if (t > 1) t -= 1;
        if (t < 1f / 6f) return p + (q - p) * 6f * t;
        if (t < 1f / 2f) return q;
        if (t < 2f / 3f) return p + (q - p) * (2f / 3f - t) * 6f;
        return p;
    }

    // ── Arm-Relative Crop (matches device ComputeArcCrop) ───────

    /// <summary>
    /// Arm-relative crop that mirrors the on-device
    /// <see cref="ForearmKeypointDetector.ComputeArcCrop"/>: for the current camera
    /// pose, sweep the forearm keypoints across the full hinge range, union their
    /// projected bbox (the "arc envelope"), pad by <see cref="cropPadding"/> and
    /// square it. This keeps the arm's apparent size in the output crop constant
    /// (arm ≈ half the crop) and matching what the device produces at inference —
    /// instead of varying with camera distance like the legacy centered crop.
    /// Coordinates are render-resolution screen pixels (bottom-left origin), the same
    /// space as <see cref="ComputeCenteredCrop"/>. Falls back to the centered crop when
    /// geometry is unavailable or the projection is degenerate.
    /// </summary>
    private RectInt ComputeArmRelativeCrop(Camera cam, int imgW, int imgH)
    {
        // Same geometry source as ProjectKeypoints.
        if (sparseSolver == null)
            return ComputeCenteredCrop(imgW, imgH); // rig fallback isn't arc-consistent
        DetectorKeypoint3D[] srcKeypoints = sparseSolver.GetKeypoints();
        if (srcKeypoints == null || srcKeypoints.Length == 0)
            return ComputeCenteredCrop(imgW, imgH);
        Vector3 hingePivot = sparseSolver.HingeLocalPivot;
        Vector3 hingeAxis  = sparseSolver.HingeLocalAxis;

        float minX = float.MaxValue, minY = float.MaxValue;
        float maxX = float.MinValue, maxY = float.MinValue;
        int valid = 0;

        void Accumulate(Vector3 worldPos)
        {
            Vector3 sp = WorldToRenderScreen(cam, worldPos);
            if (sp.z <= 0f) return; // behind camera
            minX = Mathf.Min(minX, sp.x); maxX = Mathf.Max(maxX, sp.x);
            minY = Mathf.Min(minY, sp.y); maxY = Mathf.Max(maxY, sp.y);
            valid++;
        }

        // Sweep forearm keypoints across the full hinge range; base keypoints once.
        for (int i = 0; i < srcKeypoints.Length; i++)
        {
            var kp = srcKeypoints[i];
            if (kp.group == KeypointGroup.Forearm)
            {
                for (int s = 0; s <= arcCropSamples; s++)
                {
                    float t = (float)s / arcCropSamples;
                    float angle = Mathf.Lerp(hingeAngleRange.x, hingeAngleRange.y, t);
                    Quaternion R = Quaternion.AngleAxis(angle, hingeAxis.normalized);
                    Vector3 baseLocal = hingePivot + R * (kp.localPosition - hingePivot);
                    baseLocal = ApplyForearmCalibration(baseLocal, hingePivot);
                    Accumulate(baseTransform.TransformPoint(baseLocal));
                }
            }
            else
            {
                Accumulate(baseTransform.TransformPoint(kp.localPosition));
            }
        }

        if (valid < 2)
            return ComputeCenteredCrop(imgW, imgH);

        // Visible portion inside the frame; bail to centered if essentially off-screen.
        float vx0 = Mathf.Max(minX, 0f), vx1 = Mathf.Min(maxX, imgW);
        float vy0 = Mathf.Max(minY, 0f), vy1 = Mathf.Min(maxY, imgH);
        const float minVisiblePx = 48f;
        if (vx1 - vx0 < minVisiblePx || vy1 - vy0 < minVisiblePx)
            return ComputeCenteredCrop(imgW, imgH);

        // Match ComputeArcCrop: half = bbox * 0.5 * cropPadding; side = 2*max(half); square; clamp.
        float halfX = (vx1 - vx0) * 0.5f * cropPadding;
        float halfY = (vy1 - vy0) * 0.5f * cropPadding;
        Vector2 center = new Vector2((vx0 + vx1) * 0.5f, (vy0 + vy1) * 0.5f);

        int side = Mathf.RoundToInt(Mathf.Max(halfX, halfY) * 2f);
        side = Mathf.Max(side, Mathf.RoundToInt(cropOutputSize.x * 0.55f * 2f));
        side = Mathf.Min(side, Mathf.Min(imgW, imgH));  // cap at frame

        int x = Mathf.Clamp(Mathf.RoundToInt(center.x) - side / 2, 0, imgW - side);
        int y = Mathf.Clamp(Mathf.RoundToInt(center.y) - side / 2, 0, imgH - side);
        return new RectInt(x, y, side, side);
    }

    // ── Centered Crop (legacy fixed-fraction) ───────────────────

    /// <summary>
    /// Returns a square crop centered on the render image.
    /// The camera always looks at the arm midpoint, so the arm is reliably
    /// near the image center across all hinge angles and viewpoints.
    /// Crop jitter (offset + scale variation) is applied separately for robustness.
    /// </summary>
    private RectInt ComputeCenteredCrop(int imgW, int imgH)
    {
        int minDim = Mathf.Min(imgW, imgH);
        int cropSize = Mathf.RoundToInt(minDim * centeredCropFraction);
        cropSize = Mathf.Max(cropSize, cropOutputSize.x * 2); // minimum 2x output for jitter room

        int x = (imgW - cropSize) / 2;
        int y = (imgH - cropSize) / 2;

        // Clamp to image bounds
        x = Mathf.Clamp(x, 0, imgW - cropSize);
        y = Mathf.Clamp(y, 0, imgH - cropSize);

        return new RectInt(x, y, cropSize, cropSize);
    }

    private RectInt ApplyCropJitter(RectInt r, int imgW, int imgH)
    {
        if (cropJitterFraction <= 0f) return r;
        float jx = (UnityEngine.Random.value - 0.5f) * 2f * cropJitterFraction * r.width;
        float jy = (UnityEngine.Random.value - 0.5f) * 2f * cropJitterFraction * r.height;
        float js = 1f + (UnityEngine.Random.value - 0.5f) * 2f * cropJitterFraction;
        int nx = Mathf.Clamp(Mathf.RoundToInt(r.x + jx), 0, imgW - 1);
        int ny = Mathf.Clamp(Mathf.RoundToInt(r.y + jy), 0, imgH - 1);
        int side = Mathf.Min(Mathf.RoundToInt(r.width * js), Mathf.Min(imgW - nx, imgH - ny));
        return new RectInt(nx, ny, side, side);
    }

    private Texture2D CropTexture(Texture2D source, RectInt crop)
    {
        var result = new Texture2D(crop.width, crop.height, TextureFormat.RGBA32, false);
        Color32[] srcPixels = source.GetPixels32();
        Color32[] dstPixels = new Color32[crop.width * crop.height];
        int srcW = source.width;
        for (int y = 0; y < crop.height; y++)
        {
            for (int x = 0; x < crop.width; x++)
            {
                int sx = crop.x + x;
                int sy = crop.y + y;
                dstPixels[y * crop.width + x] = (sx >= 0 && sy >= 0 && sx < srcW && sy < source.height)
                    ? srcPixels[sy * srcW + sx] : new Color32(0, 0, 0, 255);
            }
        }
        result.SetPixels32(dstPixels);
        result.Apply();
        return result;
    }

    /// <summary>
    /// GPU composite + crop + resize in one Blit pass (Phase 2).
    /// Blits from _renderRT through the shader into _gpuCompositeRT (192×192),
    /// then ReadPixels only 192×192 (28× less GPU→CPU traffic vs 1024² path).
    ///
    /// Replaces steps 6+10+12+13 of the CPU path: ReadPixels 1024² →
    /// CPU flip → CPU composite → CPU crop → CPU resize.
    ///
    /// Final output: 192×192 model input image.
    /// </summary>
    private void GPUCompositeAndCrop(Texture2D background, bool alignedReference, RectInt jitteredCrop,
        out Texture2D modelInputImage)
    {
        int rw = renderResolution.x;
        int rh = renderResolution.y;
        int ow = cropOutputSize.x;
        int oh = cropOutputSize.y;

        var mat = _dataGenCompositeMat;

        // Source: the splat render texture directly (no intermediate _captureTex ReadPixels)
        mat.SetTexture("_MainTex", _renderRT);

        // Background
        if (background != null)
        {
            mat.SetTexture("_BgTex", background);
            mat.SetVector("_BgColor", new Vector4(0, 0, 0, 1)); // .a > 0.5 → use texture
        }
        else
        {
            Color bg = GetSolidBackgroundColor();
            mat.SetVector("_BgColor", new Vector4(bg.r, bg.g, bg.b, 0)); // .a <= 0.5 → use solid color
        }

        // Crop UV transform: maps from the jittered crop region of the 1024² render.
        float u0 = (float)jitteredCrop.x / rw;
        float v0 = (float)jitteredCrop.y / rh;
        float uw = (float)jitteredCrop.width / rw;
        float vw = (float)jitteredCrop.height / rh;
        mat.SetVector("_CropOffset", new Vector4(u0, v0, 0, 0));
        mat.SetVector("_CropScale", new Vector4(uw, vw, 0, 0));

        // GPU textures are top-down, _renderRT is top-down.  flipVertically adjusts
        // for the bottom-up label convention used by WorldToScreenPoint.
        mat.SetFloat("_FlipV", flipVertically ? 1f : 0f);
        mat.SetFloat("_MirrorH", mirrorHorizontally ? 1f : 0f);
        mat.SetFloat("_AlignedReference", alignedReference ? 1f : 0f);
        mat.SetFloat("_ReferenceRelightStrength", alignedReference ? referenceRelightingStrength : 0f);
        mat.SetFloat("_ReferenceChromaStrength", alignedReference ? referenceChromaStrength : 0f);
        mat.SetFloat("_ReferenceBlurPixels", referenceRelightingBlurPixels);
        mat.SetFloat("_MaskOnly", 0f);
        Vector2 gainRange = new Vector2(
            Mathf.Max(0.01f, Mathf.Min(referenceRelightingGainRange.x, referenceRelightingGainRange.y)),
            Mathf.Max(0.01f, Mathf.Max(referenceRelightingGainRange.x, referenceRelightingGainRange.y)));
        mat.SetVector("_ReferenceGainRange", new Vector4(gainRange.x, gainRange.y, 0f, 0f));

        // Blit from _renderRT through the shader into _gpuCompositeRT (192×192)
        if (_gpuCompositeRT != null)
        {
            RenderTexture.active = _gpuCompositeRT;
            GL.Clear(true, true, Color.clear);
            Graphics.Blit(_renderRT, _gpuCompositeRT, mat, 0);
        }

        // Read back 192×192 pixels into preallocated texture
        if (_outputCaptureTex != null)
        {
            _outputCaptureTex.ReadPixels(new Rect(0, 0, ow, oh), 0, 0);
            _outputCaptureTex.Apply();
        }

        // Re-run the same crop/orientation path in mask-only mode so calibration
        // receives the exact 3DGS foreground alpha aligned to the saved image.
        if (exportForegroundMask && _foregroundMaskTex != null && _gpuCompositeRT != null)
        {
            mat.SetFloat("_MaskOnly", 1f);
            RenderTexture.active = _gpuCompositeRT;
            GL.Clear(true, true, Color.clear);
            Graphics.Blit(_renderRT, _gpuCompositeRT, mat, 0);
            _foregroundMaskTex.ReadPixels(new Rect(0, 0, ow, oh), 0, 0);
            _foregroundMaskTex.Apply();
            mat.SetFloat("_MaskOnly", 0f);
        }
        RenderTexture.active = null;

        modelInputImage = _outputCaptureTex;
    }

    // ── Photometric Domain Randomization ──────────────────────────

    private void EnsurePhotometricSession(int frameIndex)
    {
        int sessionLength = Mathf.Max(1, photometricSessionFrames);
        int sessionIndex = Mathf.Max(0, frameIndex) / sessionLength;
        if (sessionIndex == _photometricSessionIndex) return;

        _photometricSessionIndex = sessionIndex;
        _sessionGamma = RandomRange(gammaRange);
        _sessionBrightness = RandomRange(brightnessRange);
        _sessionContrast = RandomRange(contrastRange);
        _sessionTintR = RandomRange(sessionTintRRange);
        _sessionTintB = RandomRange(sessionTintBRange);

        Debug.Log($"[DataGen] Photometric session {sessionIndex}: " +
            $"gamma={_sessionGamma:F3}, brightness={_sessionBrightness:F3}, " +
            $"contrast={_sessionContrast:F3}, tintR={_sessionTintR:F3}, tintB={_sessionTintB:F3}");
    }

    /// <summary>
    /// Applies a stable lab-lighting base for a block of frames, plus only small
    /// frame-to-frame auto-exposure wobble. Blur/noise remain per-frame sensor effects.
    /// Order: session gamma -> session B/C/tint -> blur -> noise/color shift.
    /// </summary>
    private void ApplyPhotometricRandomization(Texture2D image, int frameIndex)
    {
        EnsurePhotometricSession(frameIndex);

        int w = image.width;
        int h = image.height;
        // Zero-copy view into the texture's CPU pixel buffer (RGBA32 ↔ Color32).
        // Editing in place avoids the per-frame GetPixels32/SetPixels32 allocations
        // that were driving the periodic GC stall.
        NativeArray<Color32> pixels = image.GetRawTextureData<Color32>();

        // Session-coherent gamma / brightness / contrast, with small exposure wobble.
        {
            float gamma = Mathf.Max(0.05f, _sessionGamma +
                UnityEngine.Random.Range(-perFrameGammaJitter, perFrameGammaJitter));
            float brightness = Mathf.Max(0f, _sessionBrightness +
                UnityEngine.Random.Range(-perFrameBrightnessJitter, perFrameBrightnessJitter));
            float contrast = Mathf.Max(0f, _sessionContrast +
                UnityEngine.Random.Range(-perFrameContrastJitter, perFrameContrastJitter));
            _lastAppliedGamma = gamma;
            _lastAppliedBrightness = brightness;
            _lastAppliedContrast = contrast;
            _lastAppliedTintR = _sessionTintR;
            _lastAppliedTintB = _sessionTintB;

            if (Mathf.Abs(gamma - 1f) > 0.001f || Mathf.Abs(brightness - 1f) > 0.001f ||
                Mathf.Abs(contrast - 1f) > 0.001f || Mathf.Abs(_sessionTintR - 1f) > 0.001f ||
                Mathf.Abs(_sessionTintB - 1f) > 0.001f ||
                Mathf.Abs(saturationMultiplier - 1f) > 0.001f)
            {
                float invGamma = 1f / gamma;
                for (int i = 0; i < pixels.Length; i++)
                {
                    float r = pixels[i].r / 255f;
                    float g = pixels[i].g / 255f;
                    float b = pixels[i].b / 255f;

                    r = Mathf.Pow(Mathf.Clamp01(r), invGamma);
                    g = Mathf.Pow(Mathf.Clamp01(g), invGamma);
                    b = Mathf.Pow(Mathf.Clamp01(b), invGamma);

                    r = Mathf.Clamp01(((r - 0.5f) * contrast + 0.5f) * brightness * _sessionTintR);
                    g = Mathf.Clamp01(((g - 0.5f) * contrast + 0.5f) * brightness);
                    b = Mathf.Clamp01(((b - 0.5f) * contrast + 0.5f) * brightness * _sessionTintB);

                    float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    r = Mathf.Clamp01(luma + (r - luma) * saturationMultiplier);
                    g = Mathf.Clamp01(luma + (g - luma) * saturationMultiplier);
                    b = Mathf.Clamp01(luma + (b - luma) * saturationMultiplier);

                    pixels[i] = new Color32(
                        (byte)Mathf.Clamp((int)(r * 255f), 0, 255),
                        (byte)Mathf.Clamp((int)(g * 255f), 0, 255),
                        (byte)Mathf.Clamp((int)(b * 255f), 0, 255),
                        pixels[i].a);
                }
            }
        }

        // Gaussian blur via simple box-filter approximation (fast, good enough)
        if (blurSigma > 0.01f)
        {
            int radius = Mathf.Clamp(Mathf.RoundToInt(blurSigma * 2f), 1, 5);
            float[] kernel = new float[radius * 2 + 1];
            float kSum = 0f;
            for (int i = -radius; i <= radius; i++)
            {
                kernel[i + radius] = Mathf.Exp(-i * i / (2f * blurSigma * blurSigma));
                kSum += kernel[i + radius];
            }
            for (int i = 0; i < kernel.Length; i++) kernel[i] /= kSum;

            // Horizontal pass — reuse preallocated buffers when they match this image.
            int n = pixels.Length;
            float[] tmpR = (_blurTmpR != null && _blurTmpR.Length == n) ? _blurTmpR : new float[n];
            float[] tmpG = (_blurTmpG != null && _blurTmpG.Length == n) ? _blurTmpG : new float[n];
            float[] tmpB = (_blurTmpB != null && _blurTmpB.Length == n) ? _blurTmpB : new float[n];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float sr = 0f, sg = 0f, sb = 0f;
                    for (int dx = -radius; dx <= radius; dx++)
                    {
                        int sx = Mathf.Clamp(x + dx, 0, w - 1);
                        Color32 c = pixels[y * w + sx];
                        float k = kernel[dx + radius];
                        sr += c.r * k; sg += c.g * k; sb += c.b * k;
                    }
                    int idx = y * w + x;
                    tmpR[idx] = sr; tmpG[idx] = sg; tmpB[idx] = sb;
                }
            }
            // Vertical pass
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float sr = 0f, sg = 0f, sb = 0f;
                    for (int dy = -radius; dy <= radius; dy++)
                    {
                        int sy = Mathf.Clamp(y + dy, 0, h - 1);
                        float k = kernel[dy + radius];
                        sr += tmpR[sy * w + x] * k;
                        sg += tmpG[sy * w + x] * k;
                        sb += tmpB[sy * w + x] * k;
                    }
                    int idx = y * w + x;
                    pixels[idx] = new Color32(
                        (byte)Mathf.Clamp((int)sr, 0, 255),
                        (byte)Mathf.Clamp((int)sg, 0, 255),
                        (byte)Mathf.Clamp((int)sb, 0, 255),
                        pixels[idx].a);
                }
            }
        }

        // Additive Gaussian noise + color shift
        var rand = _photoRand ?? new System.Random();
        for (int i = 0; i < pixels.Length; i++)
        {
            float r = pixels[i].r / 255f;
            float g = pixels[i].g / 255f;
            float b = pixels[i].b / 255f;

            if (noiseStd > 0f)
            {
                r += BoxMuller(rand) * noiseStd;
                g += BoxMuller(rand) * noiseStd;
                b += BoxMuller(rand) * noiseStd;
            }

            r += (float)(rand.NextDouble() - 0.5) * 2f * colorShiftAmount;
            g += (float)(rand.NextDouble() - 0.5) * 2f * colorShiftAmount;
            b += (float)(rand.NextDouble() - 0.5) * 2f * colorShiftAmount;

            pixels[i] = new Color32(
                (byte)Mathf.Clamp((int)(Mathf.Clamp01(r) * 255f), 0, 255),
                (byte)Mathf.Clamp((int)(Mathf.Clamp01(g) * 255f), 0, 255),
                (byte)Mathf.Clamp((int)(Mathf.Clamp01(b) * 255f), 0, 255),
                pixels[i].a);
        }

        // pixels is a direct view; Apply() uploads the edits (no SetPixels32 copy needed).
        image.Apply();
    }

    private static float BoxMuller(System.Random rand)
    {
        double u1 = 1.0 - rand.NextDouble();
        double u2 = rand.NextDouble();
        return (float)(Mathf.Sqrt(-2.0f * Mathf.Log((float)System.Math.Max(u1, 0.0001))) * Mathf.Sin(2.0f * Mathf.PI * (float)u2));
    }

    private static float RandomRange(Vector2 range)
    {
        return UnityEngine.Random.Range(range.x, range.y);
    }

    // ── Splat-Alpha Label Validation ───────────────────────────────

    /// <summary>
    /// Validates projected keypoint labels against the splat render alpha.
    /// A visible keypoint must overlap non-transparent splat pixels. Failed points are
    /// demoted to invisible instead of rejecting the entire (often truncated) frame.
    /// Returns the number of visible keypoints that survive validation.
    /// </summary>
    private int ValidateKeypointAlpha(List<KeypointLabel> labelsAtRender)
    {
        int visibleCount = 0;
        foreach (var kp in labelsAtRender)
            if (kp.visible) visibleCount++;

        if (!splatAlphaValidation || labelsAtRender.Count == 0)
            return visibleCount;

        int w = _renderRT.width;
        int h = _renderRT.height;
        int survivingVisible = 0;
        int demotedThisFrame = 0;

        // Probe only the projected keypoint pixels instead of reading back the whole
        // render target. The previous full-frame ReadPixels + Apply on the 1024²
        // _renderRT stalled the GPU (~4 MB down + 4 MB up) every single frame — it
        // ran BEFORE the GPU composite path and negated its 192² fast readback.
        // A one-pixel probe was too brittle at soft splat boundaries. Probe 5x5 and
        // accept the maximum alpha, which tolerates sub-pixel projection/rasterization
        // differences without reading back the full frame.
        const int probeSize = 5;
        const int probeRadius = probeSize / 2;
        if (_alphaProbeTex == null || _alphaProbeTex.width != probeSize)
        {
            if (_alphaProbeTex != null) Destroy(_alphaProbeTex);
            _alphaProbeTex = new Texture2D(probeSize, probeSize, TextureFormat.RGBA32, false);
        }

        RenderTexture storedActive = RenderTexture.active;
        try
        {
            RenderTexture.active = _renderRT;
            foreach (var kp in labelsAtRender)
            {
                if (!kp.visible) continue;

                int px = Mathf.Clamp(kp.x, 0, w - 1);
                int py = Mathf.Clamp(flipVertically ? h - 1 - kp.y : kp.y, 0, h - 1);
                int x0 = Mathf.Clamp(px - probeRadius, 0, Mathf.Max(0, w - probeSize));
                int y0 = Mathf.Clamp(py - probeRadius, 0, Mathf.Max(0, h - probeSize));
                _alphaProbeTex.ReadPixels(new Rect(x0, y0, probeSize, probeSize), 0, 0);

                float maxAlpha = 0f;
                var probePixels = _alphaProbeTex.GetRawTextureData<Color32>();
                for (int i = 0; i < probePixels.Length; i++)
                    maxAlpha = Mathf.Max(maxAlpha, probePixels[i].a / 255f);

                if (maxAlpha >= splatAlphaThreshold)
                {
                    survivingVisible++;
                }
                else
                {
                    kp.visible = false;
                    kp.confidence = 0f;
                    demotedThisFrame++;
                }
            }
        }
        finally
        {
            RenderTexture.active = storedActive;
        }

        if (demotedThisFrame > 0)
        {
            _alphaDemotedCount += demotedThisFrame;
            if (currentFrame <= 5 || currentFrame % 250 == 0)
                Debug.LogWarning($"[DataGen] Splat-alpha validation demoted {demotedThisFrame} " +
                    $"keypoint(s); {survivingVisible} visible target(s) remain.");
        }

        return survivingVisible;
    }

    // ── Occluder Randomization ────────────────────────────────────

    /// <summary>
    /// Draw random rectangles/ellipses (simulating occluding hands/tools)
    /// on the image. Marks affected keypoints as not visible.
    /// </summary>
    private void ApplyOccluderRandomization(Texture2D image, List<KeypointLabel> cropLabels)
    {
        if (occluderCount <= 0) return;
        int w = image.width, h = image.height;
        var rand = _photoRand ?? new System.Random();

        // Zero-copy view: edit the texture's CPU buffer in place across all occluders
        // (replaces the per-frame GetPixels32/SetPixels32 allocations).
        var pixels = image.GetRawTextureData<Color32>();

        for (int oc = 0; oc < occluderCount; oc++)
        {
            bool isEllipse = rand.NextDouble() < 0.3;
            int ox = rand.Next(w / 4, w - w / 4);
            int oy = rand.Next(h / 4, h - h / 4);
            int orw = rand.Next(w / 25, w / 10);
            int orh = rand.Next(h / 25, h / 10);

            Color color;
            if (rand.NextDouble() < skinColorProbability)
            {
                float r = 0.7f + (float)rand.NextDouble() * 0.2f;
                float g = 0.4f + (float)rand.NextDouble() * 0.2f;
                float b = 0.3f + (float)rand.NextDouble() * 0.15f;
                color = new Color(r, g, b, 1f);
            }
            else
            {
                color = new Color((float)rand.NextDouble(), (float)rand.NextDouble(),
                    (float)rand.NextDouble(), 1f);
            }

            Color32 ocColor = new Color32(
                (byte)((int)(color.r * 255)), (byte)((int)(color.g * 255)), (byte)((int)(color.b * 255)), 255);

            int x0 = Mathf.Max(ox - orw / 2, 0);
            int y0 = Mathf.Max(oy - orh / 2, 0);
            int x1 = Mathf.Min(ox + orw / 2, w - 1);
            int y1 = Mathf.Min(oy + orh / 2, h - 1);

            float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
            float rx = (x1 - x0) * 0.5f, ry = (y1 - y0) * 0.5f;

            for (int y = y0; y <= y1; y++)
            {
                for (int x = x0; x <= x1; x++)
                {
                    if (isEllipse)
                    {
                        float ex = (x - cx) / Mathf.Max(rx, 0.01f);
                        float ey = (y - cy) / Mathf.Max(ry, 0.01f);
                        if (ex * ex + ey * ey > 1f) continue;
                    }
                    float alpha = 0.85f + (float)rand.NextDouble() * 0.15f;
                    Color32 existing = pixels[y * w + x];
                    pixels[y * w + x] = new Color32(
                        (byte)((int)(existing.r * (1f - alpha) + ocColor.r * alpha)),
                        (byte)((int)(existing.g * (1f - alpha) + ocColor.g * alpha)),
                        (byte)((int)(existing.b * (1f - alpha) + ocColor.b * alpha)),
                        255);
                }
            }

            // Mark occluded keypoints
            foreach (var kp in cropLabels)
            {
                if (!kp.visible) continue;
                if (kp.x >= x0 && kp.x <= x1 && kp.y >= y0 && kp.y <= y1)
                {
                    kp.visible = false;
                    kp.confidence = 0f;
                }
            }
        }
        // pixels is a direct view; Apply() uploads the edits (no SetPixels32 copy needed).
        image.Apply();
    }

    // ── Real Passthrough Backgrounds ──────────────────────────────

    private Texture2D GetRandomRealBackground()
    {
        if (_realBgTextures.Count == 0) return null;
        return _realBgTextures[UnityEngine.Random.Range(0, _realBgTextures.Count)];
    }
}
