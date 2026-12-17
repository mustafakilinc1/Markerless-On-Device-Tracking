using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// Offline A/B of the session tracking conditions (TrackingSessionConditions) on real
/// captured frames, in batch mode.
///
/// Every frame goes through the real components: <see cref="ArcCropSolver"/>,
/// <see cref="TrackedCropPolicy"/>, the Hidden/KeypointPreprocess shader, the Sentis worker
/// (image + view inputs), <see cref="DetectionBuilder"/>, a real
/// <see cref="HingeAngleEstimator"/> and a real <see cref="ErrorStateEKF"/>, on a clock made
/// of the capture timestamps. What GeometryReplaySelfTest does not model and this adds:
///
///   * the detector's crop state machine (full-view scan after N misses, retryArc
///     alternation, recovery-crop hold, tracked-crop lock / refresh, last-valid-crop
///     fallback) — ported in <see cref="CropStateMachine"/> with the source lines named;
///   * the presence and angle_sigma_degrees outputs, put on the detection exactly as
///     ForearmKeypointDetector.TryCompleteInference does;
///   * closed-loop priors: the detector's prior hinge (tracked-crop window centre, rate)
///     comes from the replay EKF's hinge state, as KalmanPoseFusion feeds it on device.
///
/// Conditions are read from <see cref="TrackingSessionConditions.Conditions"/> and applied
/// through the same knobs TrackingSessionConditions.Apply / SetTrackedCrop use, so there is
/// no second definition of them here. Detector, estimator and filter settings are read from
/// the shipping scene (first enabled build scene with a ForearmKeypointDetector), which is
/// opened and never saved.
///
/// Batch: Unity.exe -batchmode -projectPath ... -executeMethod ConditionReplayBatch.RunHeadless
///        [-crbData dir] [-crbModel assetPath] [-crbOut dir] [-crbConditions A,B,...]
///        [-crbExistingReplayRoot dir] [-crbMaxFrames n]
/// Condition names: A, B, B+arc, B+arc+fused, each optionally with "+tc"; plus
/// "recorded" (parity control: condition A on the label's recorded crop_rect) and
/// "nosm" (condition A with the state machine disabled: arc crop + last-valid fallback only,
/// i.e. GeometryReplaySelfTest's crop logic).
/// </summary>
public static class ConditionReplayBatch
{
    // Relative to the project root (Unity's working directory). The default data is the
    // v004 sample from RobotKeypointTraining, unzipped in place (rkt_samples/ is not tracked).
    private const string DefaultDataRoot = "rkt_samples/v004_full_sample1000";
    private const string DefaultModelPath = "Assets/Training/ft_016_epoch1/model.onnx";
    private const string DefaultOutDir = "Logs/ConditionReplay";

    private const string PreprocessShaderName = "Hidden/KeypointPreprocess";
    private const string HeatmapOutputName = "heatmaps";
    private const string AngleOutputName = "angle_degrees";
    private const string KeypointsNormOutputName = "keypoints_norm";
    private const string PresenceOutputName = "presence";
    private const string AngleSigmaOutputName = "angle_sigma_degrees";

    private const int BootstrapBlock = 20;
    private const int BootstrapResamples = 2000;
    private const int BootstrapSeed = 20261129;
    private const float JitterMaxGapSec = 0.5f;

    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    // ── Entry points ────────────────────────────────────────────

    public static void RunHeadless()
    {
        int code = 1;
        try
        {
            code = Run(Environment.GetCommandLineArgs(), openScene: true) ? 0 : 1;
        }
        catch (Exception ex)
        {
            Debug.LogError("[ConditionReplay] FAILED: " + ex);
            code = 1;
        }
        Debug.Log($"[ConditionReplay] exiting with code {code}");
        EditorApplication.Exit(code);
    }

    /// <summary>Interactive variant: uses the scene that is already open (never opens or
    /// saves one) and the default paths.</summary>
    [MenuItem("MR Trainer/Run Condition Replay (A/B matrix)")]
    public static void RunFromMenu()
    {
        try { Run(new string[0], openScene: false); }
        catch (Exception ex) { Debug.LogException(ex); }
        finally { EditorUtility.ClearProgressBar(); }
    }

    // ── Run configuration ───────────────────────────────────────

    private enum CropMode { StateMachine, NoStateMachine, Recorded }

    private class RunSpec
    {
        public string Name;
        public TrackingSessionConditions.Condition Cond;
        public bool TrackedCrop;
        public CropMode Mode;
    }

    private static string Arg(string[] args, string key, string fallback)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (string.Equals(args[i], key, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        return fallback;
    }

    private static List<RunSpec> ResolveRuns(string list)
    {
        var runs = new List<RunSpec>();
        foreach (string raw in list.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries))
        {
            string name = raw.Trim();
            if (name.Length == 0) continue;
            if (name.Equals("recorded", StringComparison.OrdinalIgnoreCase))
            {
                runs.Add(new RunSpec { Name = "recorded_crop", Cond = FindCondition("A"), Mode = CropMode.Recorded });
                continue;
            }
            if (name.Equals("nosm", StringComparison.OrdinalIgnoreCase))
            {
                runs.Add(new RunSpec { Name = "A_nosm", Cond = FindCondition("A"), Mode = CropMode.NoStateMachine });
                continue;
            }
            bool tc = name.EndsWith(TrackingSessionConditions.TrackedCropSuffix, StringComparison.Ordinal);
            string label = tc ? name.Substring(0, name.Length - TrackingSessionConditions.TrackedCropSuffix.Length) : name;
            runs.Add(new RunSpec
            {
                Name = label + (tc ? TrackingSessionConditions.TrackedCropSuffix : ""),
                Cond = FindCondition(label),
                TrackedCrop = tc,
                Mode = CropMode.StateMachine,
            });
        }
        return runs;
    }

    private static TrackingSessionConditions.Condition FindCondition(string label)
    {
        foreach (var c in TrackingSessionConditions.Conditions)
            if (c.Label == label) return c;
        throw new ArgumentException($"Unknown condition '{label}'. Known: " +
            string.Join(", ", TrackingSessionConditions.Conditions.Select(c => c.Label)));
    }

    private static string DefaultConditionList()
    {
        var names = new List<string> { "nosm" };
        foreach (var c in TrackingSessionConditions.Conditions) names.Add(c.Label);
        foreach (var c in TrackingSessionConditions.Conditions) names.Add(c.Label + TrackingSessionConditions.TrackedCropSuffix);
        names.Add("recorded");
        return string.Join(",", names);
    }

    // ── Settings read off the shipping scene ────────────────────

    private class DetSettings
    {
        public string ScenePath;
        public string SceneModelPath;
        public DetectionBuilder.Settings Det;
        public Vector2 HingeRangeDeg;
        public int ArcSamples;
        public float CropPadding;
        public int ModelInputSize;
        public float HalfSideFloorFrac;
        public bool EnableFullViewRecovery;
        public int MissesBeforeFullViewScan;
        public float FullViewScanOverlap;
        public int RecoveryCropHoldDetections;
        public bool EnableTrackedCropScene;
        public float TcMinHalfWindowDeg, TcPadding, TcHorizonSec, TcRateGain, TcRefreshSec;
        public int TcLockDetections;
        public Vector3 NormMean, NormStd;
        public bool FlipPreprocessV;
        public bool LinearToSrgbScene;
    }

    private static DetSettings ReadDetectorSettings(ForearmKeypointDetector det, string scenePath)
    {
        var so = new SerializedObject(det);
        SerializedProperty P(string n)
        {
            var p = so.FindProperty(n);
            if (p == null) throw new InvalidOperationException($"ForearmKeypointDetector has no serialized field '{n}'");
            return p;
        }
        var s = new DetSettings
        {
            ScenePath = scenePath,
            Det = det.DetectionSettings,
            HingeRangeDeg = P("hingeRangeDeg").vector2Value,
            ArcSamples = P("arcSamples").intValue,
            CropPadding = P("cropPadding").floatValue,
            ModelInputSize = P("modelInputSize").intValue,
            HalfSideFloorFrac = ForearmKeypointDetector.ArcCropHalfSideFloorFrac,
            EnableFullViewRecovery = P("enableFullViewRecovery").boolValue,
            MissesBeforeFullViewScan = P("missesBeforeFullViewScan").intValue,
            FullViewScanOverlap = P("fullViewScanOverlap").floatValue,
            RecoveryCropHoldDetections = P("recoveryCropHoldDetections").intValue,
            EnableTrackedCropScene = P("enableTrackedCrop").boolValue,
            TcMinHalfWindowDeg = P("trackedCropMinHalfWindowDeg").floatValue,
            TcPadding = P("trackedCropPadding").floatValue,
            TcHorizonSec = P("trackedCropHorizonSec").floatValue,
            TcRateGain = P("trackedCropRateGain").floatValue,
            TcLockDetections = P("trackedCropLockDetections").intValue,
            TcRefreshSec = P("trackedCropRefreshSec").floatValue,
            NormMean = P("normalizationMean").vector3Value,
            NormStd = P("normalizationStd").vector3Value,
            FlipPreprocessV = P("flipPreprocessV").boolValue,
            LinearToSrgbScene = P("linearToSrgbPreprocess").boolValue,
        };
        var model = so.FindProperty("modelAsset");
        s.SceneModelPath = model != null && model.objectReferenceValue != null
            ? AssetDatabase.GetAssetPath(model.objectReferenceValue) : "";
        return s;
    }

    private struct FusionParams
    {
        public float SigmaPosWalk, SigmaRotWalkDeg, SigmaHingeAccelDeg;
        public float VisualHingeNoiseStd, VisualNoiseMaxMultiplier, MinVisualHingeConfidence;
        public float VisionLatencyOffsetSec;
        public float InitPosStd, InitRotStdDeg, InitHingeStdDeg, InitHingeRateStd;
        public bool SmoothVisualHinge;
        public float SmoothMinCutoffHz, SmoothBeta, SmoothDCutoffHz;
        public string Origin;
    }

    /// <summary>Same fields and fallbacks as GeometryReplaySelfTest.ReadFusionParams.</summary>
    private static FusionParams ReadFusionParams()
    {
        var p = new FusionParams
        {
            SigmaPosWalk = 0.01f, SigmaRotWalkDeg = 1.0f, SigmaHingeAccelDeg = 400f,
            VisualHingeNoiseStd = 1.5f, VisualNoiseMaxMultiplier = 6f,
            MinVisualHingeConfidence = 0.12f,
            VisionLatencyOffsetSec = 0f,
            InitPosStd = 0.1f, InitRotStdDeg = 5f, InitHingeStdDeg = 10f, InitHingeRateStd = 30f,
            SmoothVisualHinge = false, SmoothMinCutoffHz = 1f, SmoothBeta = 0.02f, SmoothDCutoffHz = 1f,
            Origin = "component defaults (no KalmanPoseFusion in the open scene)",
        };
        var fusion = UnityEngine.Object.FindFirstObjectByType<KalmanPoseFusion>(FindObjectsInactive.Include);
        if (fusion == null) return p;
        var so = new SerializedObject(fusion);
        float F(string n, float fallback)
        {
            var prop = so.FindProperty(n);
            return prop != null ? prop.floatValue : fallback;
        }
        p.SigmaPosWalk = F("sigmaPosWalk", p.SigmaPosWalk);
        p.SigmaRotWalkDeg = F("sigmaRotWalkDeg", p.SigmaRotWalkDeg);
        p.SigmaHingeAccelDeg = F("sigmaHingeAccelDeg", p.SigmaHingeAccelDeg);
        p.VisualHingeNoiseStd = F("visualHingeNoiseStd", p.VisualHingeNoiseStd);
        p.VisualNoiseMaxMultiplier = F("visualNoiseMaxMultiplier", p.VisualNoiseMaxMultiplier);
        p.MinVisualHingeConfidence = F("minVisualHingeConfidence", p.MinVisualHingeConfidence);
        p.VisionLatencyOffsetSec = F("visionBleLatencyOffsetSec", p.VisionLatencyOffsetSec);
        p.InitPosStd = F("initPosStd", p.InitPosStd);
        p.InitRotStdDeg = F("initRotStdDeg", p.InitRotStdDeg);
        p.InitHingeStdDeg = F("initHingeStdDeg", p.InitHingeStdDeg);
        p.InitHingeRateStd = F("initHingeRateStd", p.InitHingeRateStd);
        var smooth = so.FindProperty("smoothVisualHinge");
        p.SmoothVisualHinge = smooth != null && smooth.boolValue;
        p.SmoothMinCutoffHz = F("visualHingeMinCutoffHz", p.SmoothMinCutoffHz);
        p.SmoothBeta = F("visualHingeBeta", p.SmoothBeta);
        p.SmoothDCutoffHz = F("visualHingeDCutoffHz", p.SmoothDCutoffHz);
        p.Origin = "scene KalmanPoseFusion";
        return p;
    }

    /// <summary>Opens the first enabled build scene that holds a ForearmKeypointDetector.
    /// Single mode, read-only: nothing here ever saves a scene.</summary>
    private static ForearmKeypointDetector FindShippingDetector(bool openScene, out string scenePath)
    {
        scenePath = "";
        if (!openScene)
        {
            var d = UnityEngine.Object.FindFirstObjectByType<ForearmKeypointDetector>(FindObjectsInactive.Include);
            if (d != null) scenePath = d.gameObject.scene.path;
            return d;
        }
        foreach (var s in EditorBuildSettings.scenes)
        {
            if (!s.enabled || string.IsNullOrEmpty(s.path)) continue;
            EditorSceneManager.OpenScene(s.path, OpenSceneMode.Single);
            var d = UnityEngine.Object.FindFirstObjectByType<ForearmKeypointDetector>(FindObjectsInactive.Include);
            if (d != null) { scenePath = s.path; return d; }
        }
        return null;
    }

    // ── Data ────────────────────────────────────────────────────

    /// <summary>One recorded frame. Parsing copied from GeometryReplaySelfTest.ParseLabel.</summary>
    private class Frame
    {
        public string Stem, ImagePath, Session = "";
        public float Timestamp, GtAngleDeg;
        public Matrix4x4 CamToWorld;
        public CameraIntrinsics Intrinsics;
        public int Width, Height;
        public Vector3 BasePos;
        public Quaternion BaseRot;
        public Vector3 LabelScale;
        public Vector3 PivotLocal, AxisLocal, TipLocal, ElbowLocal;
        public Quaternion ForearmDelta;
        public Vector2 GtTip, GtMid, GtHinge;
        public RectInt RecordedCrop;
        public bool RecordedFallback;
    }

    private static bool IsUsableQuaternion(Quaternion q)
    {
        float n = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        return n > 0.5f && n < 1.5f;
    }

    private static Frame ParseLabel(string json, string stem, string imgPath)
    {
        var l = JsonUtility.FromJson<FrameLabel>(json);
        if (l == null || l.keypoints == null || l.keypoints.Count < 3) return null;
        if (l.camera_to_world_m == null || l.camera_to_world_m.Length < 16) return null;
        if (l.kp_local == null || l.kp_local.Length < 3) return null;
        if (l.intrinsics == null || l.base_pose == null) return null;

        var f = new Frame
        {
            Stem = stem,
            ImagePath = imgPath,
            Timestamp = l.timestamp,
            GtAngleDeg = l.hinge_angle_degrees,
            Width = l.image_width > 0 ? l.image_width : l.intrinsics.width,
            Height = l.image_height > 0 ? l.image_height : l.intrinsics.height,
            BasePos = l.base_pose.position,
            BaseRot = l.base_pose.rotation,
            LabelScale = l.base_scale,
            PivotLocal = l.hinge_pivot_local,
            AxisLocal = l.hinge_axis_local,
            ForearmDelta = IsUsableQuaternion(l.forearm_rotation_offset_delta)
                ? l.forearm_rotation_offset_delta
                : Quaternion.Euler(l.forearm_rotation_offset),
            Intrinsics = new CameraIntrinsics
            {
                fx = l.intrinsics.fx, fy = l.intrinsics.fy,
                cx = l.intrinsics.cx, cy = l.intrinsics.cy,
                width = l.intrinsics.width, height = l.intrinsics.height,
            },
            RecordedFallback = l.crop_was_fallback,
            Session = l.capture_session ?? "",
        };
        float[] m = l.camera_to_world_m;   // row-major
        var c2w = new Matrix4x4();
        c2w.m00 = m[0];  c2w.m01 = m[1];  c2w.m02 = m[2];  c2w.m03 = m[3];
        c2w.m10 = m[4];  c2w.m11 = m[5];  c2w.m12 = m[6];  c2w.m13 = m[7];
        c2w.m20 = m[8];  c2w.m21 = m[9];  c2w.m22 = m[10]; c2w.m23 = m[11];
        c2w.m30 = m[12]; c2w.m31 = m[13]; c2w.m32 = m[14]; c2w.m33 = m[15];
        f.CamToWorld = c2w;
        if (l.crop_rect != null && l.crop_rect.width > 0)
            f.RecordedCrop = new RectInt(l.crop_rect.x, l.crop_rect.y, l.crop_rect.width, l.crop_rect.height);
        foreach (var kp in l.kp_local)
        {
            if (kp.name == "forearm_tip") f.TipLocal = kp.local_position;
            else if (kp.name == "elbow_hinge") f.ElbowLocal = kp.local_position;
        }
        foreach (var kp in l.keypoints)
        {
            var px = new Vector2(kp.x, kp.y);
            if (kp.name == "forearm_tip") f.GtTip = px;
            else if (kp.name == "forearm_mid") f.GtMid = px;
            else if (kp.name == "elbow_hinge") f.GtHinge = px;
        }
        return f;
    }

    private static List<List<Frame>> LoadSessions(string root, int maxFrames, out int total)
    {
        string imgDir = Path.Combine(root, "images");
        string lblDir = Path.Combine(root, "labels");
        var files = new List<string>(Directory.GetFiles(imgDir, "*.jpg"));
        files.AddRange(Directory.GetFiles(imgDir, "*.png"));
        files.Sort(StringComparer.Ordinal);
        var all = new List<Frame>();
        foreach (string img in files)
        {
            string stem = Path.GetFileNameWithoutExtension(img);
            string lbl = Path.Combine(lblDir, stem + ".json");
            if (!File.Exists(lbl)) continue;
            var f = ParseLabel(File.ReadAllText(lbl), stem, img);
            if (f != null) all.Add(f);
        }
        total = all.Count;
        var sessions = all.GroupBy(f => f.Session)
            .Select(g => g.OrderBy(f => f.Timestamp).ToList())
            .OrderBy(g => g[0].Session, StringComparer.Ordinal)
            .ToList();
        if (maxFrames > 0)
            for (int i = 0; i < sessions.Count; i++)
                if (sessions[i].Count > maxFrames) sessions[i] = sessions[i].GetRange(0, maxFrames);
        return sessions;
    }

    [Serializable] private class SessionBle { public bool calibrated; public float model_min_deg, model_max_deg; }
    [Serializable] private class SessionCrop { public float[] hinge_range_deg; public int arc_samples; public float crop_padding; public int model_input_size; public float half_side_floor_frac; }
    [Serializable] private class SessionManifest
    {
        public int schema_version;
        public SessionCrop crop;
        public SessionBle ble_calibration;
        public VisionCalibrationProfile vision_calibration;
    }

    // ── Geometry helpers (copied from GeometryReplaySelfTest) ───

    private static ArcCropSolver.Input BuildCropInput(Frame f, DetSettings s, Vector3 basePos, Quaternion baseRot)
    {
        return new ArcCropSolver.Input
        {
            CameraToWorld = f.CamToWorld,
            Intrinsics = f.Intrinsics,
            FrameWidth = f.Width,
            FrameHeight = f.Height,
            PriorWorldPos = basePos,
            PriorWorldRot = baseRot,
            TipLocal = f.TipLocal,
            ElbowKeypointLocal = f.ElbowLocal,
            HingePivotLocal = f.PivotLocal,
            HingeAxisLocal = f.AxisLocal,
            BaseScale = f.LabelScale,
            ForearmRotationOffsetDelta = f.ForearmDelta,
            HingeRangeDeg = s.HingeRangeDeg,
            ArcSamples = s.ArcSamples,
            CropPadding = s.CropPadding,
            ModelInputSize = s.ModelInputSize,
            HalfSideFloorFrac = s.HalfSideFloorFrac,
        };
    }

    private static void GroundTruthWorld(Frame f, Vector3 scale, Vector3 basePos, Quaternion baseRot,
        float angleDeg, out Vector3 tip, out Vector3 mid, out Vector3 hinge)
    {
        tip = KeypointGeometry.ToWorld(
            new DetectorKeypoint3D { localPosition = f.TipLocal, group = KeypointGroup.Forearm },
            basePos, baseRot, angleDeg, f.PivotLocal, f.AxisLocal, scale, f.ForearmDelta);
        hinge = basePos + baseRot * Vector3.Scale(f.ElbowLocal, scale);
        mid = (tip + hinge) * 0.5f;
    }

    private static RectInt CentredSquare(int w, int h)
    {
        int side = Mathf.Min(w, h);
        return new RectInt((w - side) / 2, (h - side) / 2, side, side);
    }

    // ══════════════════════════════════════════════════════════════
    // ── Crop state machine (port of ForearmKeypointDetector) ──────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Faithful port of the detector's crop selection and miss/strong bookkeeping. Field
    /// names match the detector's. Source (ForearmKeypointDetector.cs, 2026-11-29):
    ///   EnableTrackedCrop setter ........ L129-133
    ///   SetRecoveryPolicy ............... L151-156
    ///   SetPriorPose (hinge rate) ....... L694-708   Time.unscaledTime → capture timestamp
    ///   BeginDetect crop + trust ........ L1459-1509
    ///   completion bookkeeping .......... L1385-1420
    ///   ComputeArcCrop .................. L1958-2034 Time.unscaledTime → capture timestamp
    ///   ComputeFullViewScanCrop ......... L2071-2095
    ///   RecordDetectionMiss ............. L2097-2112
    ///   ComputeRecoveryCrop ............. L2114-2124
    ///   GetFallbackCrop ................. L2127-2140
    /// Not ported (no effect on crop/trust): logging, perf counters, rate cap, the
    /// readback-failure miss paths (the replay's synchronous readback cannot fail).
    /// </summary>
    private class CropStateMachine
    {
        private readonly DetSettings _s;
        private readonly Func<Vector3, Quaternion, ArcCropSolver.Input> _buildInput;

        // serialized policy (L99-126)
        private bool enableFullViewRecovery;
        private int missesBeforeFullViewScan;
        private float fullViewScanOverlap;
        private int recoveryCropHoldDetections;
        private bool enableTrackedCrop;

        // state (L135-139, L274-292)
        private int _consecutiveStrongDetections;
        private bool _pendingTrackedCrop;
        private float _lastFullSweepCropTime = float.NegativeInfinity;
        private float _priorHingeRateDegPerSec;
        private float _priorHingeRateTime = -1f;
        private Vector3 priorWorldPos;
        private Quaternion priorWorldRot = Quaternion.identity;
        private float priorHingeAngle;
        private bool priorsValid;
        private RectInt? lastValidCrop;
        private int lastValidCropFrame;
        private const int LastValidCropMaxAge = 20;
        private int consecutiveDetectionMisses;
        private int fullViewScanIndex;
        private bool pendingFullViewScan;
        private bool pendingRecoveryCrop;
        private RectInt? recoveryCrop;
        private int recoveryCropDetectionsRemaining;
        private bool lastCropWasFallback;
        private int diagFrame;
        private string _lastCropSource = "none";

        public CropStateMachine(DetSettings s, Func<Vector3, Quaternion, ArcCropSolver.Input> buildInput)
        {
            _s = s;
            _buildInput = buildInput;
            enableFullViewRecovery = s.EnableFullViewRecovery;
            missesBeforeFullViewScan = s.MissesBeforeFullViewScan;
            fullViewScanOverlap = s.FullViewScanOverlap;
            recoveryCropHoldDetections = s.RecoveryCropHoldDetections;
            enableTrackedCrop = s.EnableTrackedCropScene;
        }

        public float PriorHingeAngle => priorHingeAngle;
        public float PriorHingeRate => _priorHingeRateDegPerSec;
        public int Misses => consecutiveDetectionMisses;
        public int RecoveryRemaining => recoveryCropDetectionsRemaining;
        public int ConsecutiveStrong => _consecutiveStrongDetections;

        // L129-133
        public bool EnableTrackedCrop
        {
            get => enableTrackedCrop;
            set { enableTrackedCrop = value; if (!value) _consecutiveStrongDetections = 0; }
        }

        // L151-156
        public void SetRecoveryPolicy(int missesBeforeScan, int holdDetections)
        {
            missesBeforeFullViewScan = Mathf.Clamp(missesBeforeScan, 1, 10);
            recoveryCropHoldDetections = Mathf.Clamp(holdDetections, 1, 60);
            recoveryCropDetectionsRemaining = Mathf.Min(recoveryCropDetectionsRemaining, recoveryCropHoldDetections);
        }

        // L694-708, with now = capture timestamp instead of Time.unscaledTime.
        public void SetPriorPose(Vector3 worldPos, Quaternion worldRot, float hingeAngle, float now)
        {
            priorWorldPos = worldPos;
            priorWorldRot = worldRot;
            if (priorsValid && _priorHingeRateTime >= 0f)
                _priorHingeRateDegPerSec = TrackedCropPolicy.UpdateRate(_priorHingeRateDegPerSec,
                    priorHingeAngle, hingeAngle, now - _priorHingeRateTime, 0.1f);
            else
                _priorHingeRateDegPerSec = 0f;
            _priorHingeRateTime = now;
            priorHingeAngle = hingeAngle;
            priorsValid = true;
        }

        public struct Decision
        {
            public RectInt Rect;
            public FrameTrust Trust;
            public string Source;
            public bool Tracked;
            public Vector2 Window;
            public bool PriorsValid;
            public Quaternion PriorRot;
        }

        // L1459-1509
        public Decision BeginDetect(int width, int height, float now)
        {
            bool useRecoveryCrop = recoveryCrop.HasValue && recoveryCropDetectionsRemaining > 0;
            bool retryArc = priorsValid && (consecutiveDetectionMisses & 1) == 0;
            bool scanFullView = !useRecoveryCrop && enableFullViewRecovery
                && consecutiveDetectionMisses >= missesBeforeFullViewScan
                && !retryArc;
            RectInt cropRegion;
            Vector2 window = new Vector2(float.NaN, float.NaN);
            if (useRecoveryCrop)
            {
                cropRegion = ComputeRecoveryCrop(width, height);
                recoveryCropDetectionsRemaining--;
                _lastCropSource = "Recovery";
                lastCropWasFallback = false;
            }
            else if (scanFullView)
            {
                cropRegion = ComputeFullViewScanCrop(width, height);
                _lastCropSource = "FullView";
                lastCropWasFallback = false;
            }
            else
            {
                cropRegion = ComputeArcCrop(width, height, now, out window);
            }

            FrameTrust trust = FrameTrust.None;
            if (!lastCropWasFallback)
            {
                trust |= FrameTrust.CropInDistribution;
                if (!scanFullView && !useRecoveryCrop)
                    trust |= FrameTrust.ArcCropValid;
            }
            pendingFullViewScan = scanFullView;
            pendingRecoveryCrop = useRecoveryCrop;
            _pendingCrop = cropRegion;
            return new Decision
            {
                Rect = cropRegion, Trust = trust, Source = _lastCropSource,
                Tracked = _pendingTrackedCrop, Window = window,
                PriorsValid = priorsValid, PriorRot = priorWorldRot,
            };
        }

        private RectInt _pendingCrop;

        // L1385-1420
        public bool Complete(in ForearmDetection result)
        {
            bool strongDetection = result.TipValid && result.MidValid && result.HingeValid
                && (result.Trust & FrameTrust.Collinear) != 0;
            if (strongDetection)
            {
                if (pendingFullViewScan)
                {
                    recoveryCrop = _pendingCrop;
                    recoveryCropDetectionsRemaining = Mathf.Max(1, recoveryCropHoldDetections);
                }
                consecutiveDetectionMisses = 0;
                _consecutiveStrongDetections++;
            }
            else if (_pendingTrackedCrop)
            {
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
            return strongDetection;
        }

        // L1958-2034
        private RectInt ComputeArcCrop(int width, int height, float now, out Vector2 window)
        {
            window = new Vector2(float.NaN, float.NaN);
            diagFrame++;
            if (!priorsValid)
            {
                _lastCropSource = "Fallback(priors-invalid)";
                return GetFallbackCrop(width, height);
            }

            ArcCropSolver.Input input = _buildInput(priorWorldPos, priorWorldRot);
            input.HingeRangeDeg = _s.HingeRangeDeg;
            input.CropPadding = _s.CropPadding;
            bool locked = TrackedCropPolicy.IsLocked(enableTrackedCrop, priorsValid,
                _consecutiveStrongDetections, _s.TcLockDetections,
                now - _lastFullSweepCropTime, _s.TcRefreshSec);
            if (locked)
                window = TrackedCropPolicy.HingeWindow(priorHingeAngle,
                    _priorHingeRateDegPerSec, _s.TcMinHalfWindowDeg, _s.TcHorizonSec,
                    _s.TcRateGain, _s.HingeRangeDeg);
            // Same call as the detector: a failed narrow window re-solves the full sweep.
            var solved = TrackedCropPolicy.Solve(input, locked, window, _s.TcPadding,
                out bool tracked, out bool trackedFailed);

            if (solved.Status == ArcCropSolver.Status.BehindCamera)
            {
                _lastCropSource = "Fallback(behind-camera)";
                return GetFallbackCrop(width, height);
            }
            if (solved.Status == ArcCropSolver.Status.BboxOffscreen)
            {
                _lastCropSource = "Fallback(bbox-offscreen)";
                return GetFallbackCrop(width, height);
            }

            if (tracked)
            {
                _lastCropSource = "Tracked";
            }
            else
            {
                _lastCropSource = trackedFailed ? "Arc(tracked-failed)" : "Arc";
                _lastFullSweepCropTime = now;
            }
            _pendingTrackedCrop = tracked;
            lastCropWasFallback = false;
            lastValidCrop = solved.Rect;
            lastValidCropFrame = diagFrame;
            return solved.Rect;
        }

        // L2071-2095
        private RectInt ComputeFullViewScanCrop(int width, int height)
        {
            diagFrame++;
            int side = Mathf.Min(width, height);
            int travelX = Mathf.Max(width - side, 0);
            int travelY = Mathf.Max(height - side, 0);
            float stride = Mathf.Max(side * (1f - fullViewScanOverlap), 1f);
            int columns = travelX > 0 ? Mathf.CeilToInt(travelX / stride) + 1 : 1;
            int rows = travelY > 0 ? Mathf.CeilToInt(travelY / stride) + 1 : 1;
            int tileCount = columns * rows;
            int tileIndex = tileCount > 0 ? fullViewScanIndex % tileCount : 0;
            int column = tileIndex % columns;
            int row = tileIndex / columns;
            int x = columns > 1 ? Mathf.RoundToInt(travelX * (column / (float)(columns - 1))) : 0;
            int y = rows > 1 ? Mathf.RoundToInt(travelY * (row / (float)(rows - 1))) : 0;
            return new RectInt(x, y, side, side);
        }

        // L2097-2112
        private void RecordDetectionMiss()
        {
            consecutiveDetectionMisses++;
            if (pendingRecoveryCrop)
            {
                recoveryCropDetectionsRemaining = 0;
                pendingRecoveryCrop = false;
            }
            if (pendingFullViewScan)
            {
                fullViewScanIndex++;
                pendingFullViewScan = false;
            }
        }

        // L2114-2124
        private RectInt ComputeRecoveryCrop(int width, int height)
        {
            diagFrame++;
            RectInt crop = recoveryCrop ?? new RectInt(0, 0, Mathf.Min(width, height), Mathf.Min(width, height));
            int side = Mathf.Clamp(Mathf.Min(crop.width, crop.height), 1, Mathf.Min(width, height));
            int x = Mathf.Clamp(crop.x, 0, Mathf.Max(width - side, 0));
            int y = Mathf.Clamp(crop.y, 0, Mathf.Max(height - side, 0));
            return new RectInt(x, y, side, side);
        }

        // L2127-2140
        private RectInt GetFallbackCrop(int width, int height)
        {
            lastCropWasFallback = true;
            if (lastValidCrop.HasValue && (diagFrame - lastValidCropFrame) <= LastValidCropMaxAge)
                return lastValidCrop.Value;
            return CentredSquare(width, height);
        }
    }

    /// <summary>Mirrors TrackingSessionConditions.Apply (estimator and detector knobs,
    /// L150-157) and SetTrackedCrop (L137-138), applied to the replay's own detector state
    /// machine and estimator. SessionLearnedSigmaFloorDeg is internal to the runtime assembly,
    /// so it is set by reflection — same property, same value.</summary>
    private static readonly PropertyInfo SessionFloorProp = typeof(HingeAngleEstimator)
        .GetProperty("SessionLearnedSigmaFloorDeg", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static void ApplyCondition(RunSpec run, CropStateMachine sm, HingeAngleEstimator est)
    {
        var c = run.Cond;
        sm?.SetRecoveryPolicy(c.MissesBeforeFullViewScan, c.RecoveryHoldDetections);
        if (sm != null) sm.EnableTrackedCrop = run.TrackedCrop;
        est.RejectNonArcCropAngles = c.ArcCropAnglesOnly;
        if (SessionFloorProp == null)
            throw new MissingMemberException("HingeAngleEstimator.SessionLearnedSigmaFloorDeg");
        SessionFloorProp.SetValue(est, c.LearnedSigmaFloorDeg);
        est.UseFusedAngle = c.FusedAngle;
    }

    // ══════════════════════════════════════════════════════════════
    // ── Model runner with a (stem, crop) cache ────────────────────
    // ══════════════════════════════════════════════════════════════

    private class ModelOut
    {
        public float[] Hm;
        public float Angle = float.NaN;
        public float[] KpNorm;
        public Vector3 Presence = new Vector3(float.NaN, float.NaN, float.NaN);
        public float Sigma = float.NaN;
        public bool ViewValid;
    }

    private class ModelRunner : IDisposable
    {
        public bool HasAngle, HasKpNorm, HasPresence, HasSigma, HasView;
        public int Inferences, CacheHits;
        private readonly Worker _worker;
        private readonly Material _mat;
        private readonly Texture2D _tex;
        private readonly RenderTexture _preprocessRT;
        private RenderTexture _frameRT;
        private string _loadedImage;
        private readonly DetSettings _s;
        private readonly float[] _viewBuf = new float[ModelViewFeatures.Length];
        private readonly Dictionary<string, ModelOut> _cache = new Dictionary<string, ModelOut>();

        public ModelRunner(ModelAsset asset, Shader shader, DetSettings s)
        {
            _s = s;
            var model = ModelLoader.Load(asset);
            foreach (var o in model.outputs)
            {
                if (o.name == AngleOutputName) HasAngle = true;
                if (o.name == KeypointsNormOutputName) HasKpNorm = true;
                if (o.name == PresenceOutputName) HasPresence = true;
                if (o.name == AngleSigmaOutputName) HasSigma = true;
            }
            HasView = model.inputs.Exists(i => i.name == ModelViewFeatures.InputName);
            _worker = new Worker(model, BackendType.GPUCompute);
            _mat = new Material(shader);
            _tex = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
            _preprocessRT = new RenderTexture(s.ModelInputSize, s.ModelInputSize, 0, RenderTextureFormat.ARGBHalf)
            { name = "ConditionReplayPreprocessRT" };
            _preprocessRT.Create();
        }

        public ModelOut Run(Frame f, RectInt crop, bool priorsValid, Quaternion priorRot)
        {
            string key = $"{f.Session}|{f.Stem}|{crop.x},{crop.y},{crop.width},{crop.height}|{(priorsValid ? 1 : 0)}|{priorRot.x:R},{priorRot.y:R},{priorRot.z:R},{priorRot.w:R}";
            if (_cache.TryGetValue(key, out var hit)) { CacheHits++; return hit; }

            // ── image (GeometryReplaySelfTest.RunDetectionPass L858-900) ──
            if (_loadedImage != f.ImagePath)
            {
                if (!_tex.LoadImage(File.ReadAllBytes(f.ImagePath)))
                    throw new IOException("could not decode " + f.ImagePath);
                _loadedImage = f.ImagePath;
                if (_frameRT == null || _frameRT.width != _tex.width || _frameRT.height != _tex.height)
                {
                    if (_frameRT != null) { _frameRT.Release(); UnityEngine.Object.DestroyImmediate(_frameRT); }
                    _frameRT = new RenderTexture(_tex.width, _tex.height, 0, RenderTextureFormat.ARGB32)
                    {
                        useMipMap = true, autoGenerateMips = false, filterMode = FilterMode.Trilinear,
                        wrapMode = TextureWrapMode.Clamp, name = "ConditionReplayFrameRT",
                    };
                    _frameRT.Create();
                }
                Graphics.Blit(_tex, _frameRT);
                _frameRT.GenerateMips();
            }

            // Texture2D.LoadImage is bottom-left origin; crop rects are top-down, so the
            // origin flip goes into the V offset (same as GeometryReplaySelfTest). JPEG is
            // sRGB-encoded, so no linear→sRGB conversion here (device: on, from linear RT).
            _mat.SetVector("_Mean", _s.NormMean);
            _mat.SetVector("_InvStd", new Vector3(1f / _s.NormStd.x, 1f / _s.NormStd.y, 1f / _s.NormStd.z));
            _mat.SetVector("_CropOffset", new Vector2((float)crop.x / f.Width,
                1f - (float)(crop.y + crop.height) / f.Height));
            _mat.SetVector("_CropScale", new Vector2((float)crop.width / f.Width, (float)crop.height / f.Height));
            _mat.SetFloat("_LinearToSrgb", 0f);
            _mat.SetFloat("_FlipV", _s.FlipPreprocessV ? 1f : 0f);
            _mat.SetFloat("_TargetSize", _s.ModelInputSize);
            Graphics.Blit(_frameRT, _preprocessRT, _mat);

            var o = new ModelOut();
            using (var input = new Tensor<float>(new TensorShape(1, 3, _s.ModelInputSize, _s.ModelInputSize)))
            {
                TextureConverter.ToTensor(_preprocessRT, input, new TextureTransform());
                if (!HasView)
                    _worker.Schedule(input);
                else
                {
                    // ForearmKeypointDetector.BeginDetect L1537-1546
                    o.ViewValid = priorsValid && ModelViewFeatures.Compute(f.CamToWorld, f.Intrinsics, crop, priorRot, _viewBuf);
                    if (!o.ViewValid) Array.Clear(_viewBuf, 0, _viewBuf.Length);
                    using var view = new Tensor<float>(new TensorShape(1, ModelViewFeatures.Length), _viewBuf);
                    _worker.SetInput("image", input);
                    _worker.SetInput(ModelViewFeatures.InputName, view);
                    _worker.Schedule();
                }
            }
            Inferences++;

            o.Hm = Read(HeatmapOutputName) ?? throw new InvalidOperationException("no heatmaps output");
            if (HasAngle) { var a = Read(AngleOutputName); if (a != null && a.Length > 0) o.Angle = a[0]; }
            if (HasKpNorm) { var k = Read(KeypointsNormOutputName); if (k != null && k.Length >= 6) o.KpNorm = k; }
            // ForearmKeypointDetector.TryCompleteInference L1341-1346
            if (HasPresence) { var p = Read(PresenceOutputName); if (p != null && p.Length >= 3) o.Presence = new Vector3(p[0], p[1], p[2]); }
            if (HasSigma) { var sg = Read(AngleSigmaOutputName); if (sg != null && sg.Length > 0) o.Sigma = sg[0]; }
            _cache[key] = o;
            return o;
        }

        private float[] Read(string name)
        {
            if (!(_worker.PeekOutput(name) is Tensor<float> t)) return null;
            using var cpu = t.ReadbackAndClone();
            var arr = new float[cpu.shape.length];
            for (int i = 0; i < arr.Length; i++) arr[i] = cpu[i];
            return arr;
        }

        public void Dispose()
        {
            _worker.Dispose();
            UnityEngine.Object.DestroyImmediate(_mat);
            UnityEngine.Object.DestroyImmediate(_tex);
            _preprocessRT.Release();
            UnityEngine.Object.DestroyImmediate(_preprocessRT);
            if (_frameRT != null) { _frameRT.Release(); UnityEngine.Object.DestroyImmediate(_frameRT); }
        }
    }

    // ══════════════════════════════════════════════════════════════
    // ── Per-frame record ──────────────────────────────────────────
    // ══════════════════════════════════════════════════════════════

    private class Row
    {
        public string Session, Stem;
        public float T, Gt;
        public string Source;
        public RectInt Crop;
        public FrameTrust Trust;
        public bool Strong;
        public float TipConf, MidConf, HingeConf;
        public float RawTipConf, RawMidConf, RawHingeConf;
        public Vector2 TipPx, MidPx, HingePx;
        public float TipErr = float.NaN, MidErr = float.NaN, HingeErr = float.NaN;
        public float Raw = float.NaN, Sigma = float.NaN;
        public Vector3 Presence;
        public float KpDis = float.NaN;
        public float[] KpNorm;
        public bool ViewValid;
        public bool Dispatched;
        public float Emitted = float.NaN, EmitConf;
        public string Reject = "";
        public bool EkfUpdated;
        public float Ekf = float.NaN;
        public float PriorHinge = float.NaN, PriorRate = float.NaN;
        public bool Tracked;
        public Vector2 Window = new Vector2(float.NaN, float.NaN);
        public int MissesAfter, RecoveryRemainingAfter;
        public string Key => Session + "|" + Stem;
    }

    private class Context
    {
        public DetSettings S;
        public FusionParams Fusion;
        public HingeAngleEstimator EstimatorTemplate;
        public Vector2 PhysicalRange;
        public VisionCalibrationProfile VisionCal;
        public ModelRunner Runner;
    }

    private static List<Row> RunCondition(RunSpec run, List<List<Frame>> sessions, Context ctx)
    {
        var rows = new List<Row>();
        var s = ctx.S;
        foreach (var frames in sessions)
        {
            // Session boundary: every piece of detector / estimator / EKF state is new.
            float clockNow = frames[0].Timestamp;
            // The arc input is built from the frame being dispatched (camera pose, intrinsics,
            // label geometry) and the prior pose the state machine holds.
            Frame current = frames[0];
            var sm = new CropStateMachine(s, (pos, rot) => BuildCropInput(current, s, pos, rot));

            var go = new GameObject("~ConditionReplayEstimator") { hideFlags = HideFlags.HideAndDontSave };
            var est = go.AddComponent<HingeAngleEstimator>();
            if (ctx.EstimatorTemplate != null) EditorUtility.CopySerialized(ctx.EstimatorTemplate, est);
            est.ConfigureForReplay(frames[0].PivotLocal, frames[0].AxisLocal, frames[0].TipLocal,
                frames[0].LabelScale, geometry: null, telemetry: null,
                ctx.PhysicalRange.x, ctx.PhysicalRange.y, () => clockNow);
            if (ctx.VisionCal != null) est.SetReplayVisionCalibration(ctx.VisionCal);
            else est.SetReplayVisionCalibration(1f, 0f);
            ApplyCondition(run, run.Mode == CropMode.StateMachine ? sm : null, est);

            var fusion = ctx.Fusion;
            var ekf = new ErrorStateEKF { Clock = () => clockNow };
            ekf.VisualHingePrefilter = fusion.SmoothVisualHinge
                ? new OneEuroFilter(fusion.SmoothMinCutoffHz, fusion.SmoothBeta, fusion.SmoothDCutoffHz)
                : null;

            float emitAngle = float.NaN, emitConf = 0f;
            bool emitted = false;
            Action<float, float, float> onEmit = (a, c, t) => { emitAngle = a; emitConf = c; emitted = true; };
            est.OnHingeAngleEstimated += onEmit;

            // NoStateMachine mode: GeometryReplaySelfTest.RunDetectionPass L829-853.
            RectInt? nsLastValid = null;
            int nsLastValidFrame = int.MinValue;
            float prevT = frames[0].Timestamp;

            try
            {
                for (int i = 0; i < frames.Count; i++)
                {
                    Frame f = frames[i];
                    current = f;
                    clockNow = f.Timestamp;

                    // ── EKF predict to this capture time (GeometryReplaySelfTest L2194-2205) ──
                    float dt = Mathf.Clamp(f.Timestamp - prevT, 0.0001f, 1f);
                    prevT = f.Timestamp;
                    if (!ekf.IsInitialised)
                        ekf.Initialize(f.BasePos, f.BaseRot, 0f, fusion.InitPosStd, fusion.InitRotStdDeg,
                            fusion.InitHingeStdDeg, fusion.InitHingeRateStd);
                    ekf.Predict(dt, fusion.SigmaPosWalk, fusion.SigmaRotWalkDeg, fusion.SigmaHingeAccelDeg);

                    // ── closed-loop prior (KalmanPoseFusion L952-1000): label base pose,
                    // EKF hinge clamped to the physical limits as the telemetry clamp does.
                    float priorHinge = Mathf.Clamp(ekf.HingeAngle, ctx.PhysicalRange.x, ctx.PhysicalRange.y);
                    sm.SetPriorPose(f.BasePos, f.BaseRot, priorHinge, f.Timestamp);

                    var row = new Row
                    {
                        Session = f.Session, Stem = f.Stem, T = f.Timestamp, Gt = f.GtAngleDeg,
                        PriorHinge = priorHinge, PriorRate = sm.PriorHingeRate,
                    };

                    // ── crop ────────────────────────────────────
                    RectInt crop;
                    FrameTrust trust = FrameTrust.None;
                    bool viewPriorValid = true;
                    Quaternion viewRot = f.BaseRot;
                    if (run.Mode == CropMode.StateMachine)
                    {
                        var d = sm.BeginDetect(f.Width, f.Height, f.Timestamp);
                        crop = d.Rect; trust = d.Trust; row.Source = d.Source;
                        row.Tracked = d.Tracked; row.Window = d.Window;
                        viewPriorValid = d.PriorsValid; viewRot = d.PriorRot;
                    }
                    else if (run.Mode == CropMode.Recorded && f.RecordedCrop.width > 0)
                    {
                        crop = f.RecordedCrop;
                        row.Source = "Recorded";
                        if (!f.RecordedFallback) trust = FrameTrust.CropInDistribution | FrameTrust.ArcCropValid;
                    }
                    else
                    {
                        var arc = ArcCropSolver.Solve(BuildCropInput(f, s, f.BasePos, f.BaseRot));
                        if (arc.Ok)
                        {
                            crop = arc.Rect; nsLastValid = arc.Rect; nsLastValidFrame = i;
                            row.Source = "Arc";
                            trust = FrameTrust.CropInDistribution | FrameTrust.ArcCropValid;
                        }
                        else
                        {
                            crop = (nsLastValid.HasValue && i - nsLastValidFrame <= 20) ? nsLastValid.Value
                                : CentredSquare(f.Width, f.Height);
                            row.Source = "Fallback(" + arc.Status + ")";
                        }
                    }
                    row.Crop = crop;

                    // ── model + detection (TryCompleteInference L1359-1364) ──
                    var o = ctx.Runner.Run(f, crop, viewPriorValid, viewRot);
                    var frameData = new CameraFrameData
                    {
                        CameraToWorld = f.CamToWorld, Intrinsics = f.Intrinsics,
                        Timestamp = f.Timestamp, Width = f.Width, Height = f.Height,
                    };
                    var det = DetectionBuilder.Build(o.Hm, o.Angle, ctx.Runner.HasAngle, o.KpNorm,
                        frameData, crop, trust, s.FlipPreprocessV, s.Det, 0f, out var peaks);
                    det.KeypointPresence = o.Presence;
                    det.ModelAngleSigmaDeg = o.Sigma;
                    det.ViewInputValid = ctx.Runner.HasView && o.ViewValid;

                    row.Trust = det.Trust;
                    row.Strong = run.Mode == CropMode.StateMachine
                        ? sm.Complete(det)
                        : det.TipValid && det.MidValid && det.HingeValid && (det.Trust & FrameTrust.Collinear) != 0;
                    row.MissesAfter = sm.Misses;
                    row.RecoveryRemainingAfter = sm.RecoveryRemaining;
                    row.TipConf = det.TipConfidence; row.MidConf = det.MidConfidence; row.HingeConf = det.HingeConfidence;
                    row.RawTipConf = peaks.RawTipConf; row.RawMidConf = peaks.RawMidConf; row.RawHingeConf = peaks.RawHingeConf;
                    row.TipPx = det.TipPixel; row.MidPx = det.MidPixel; row.HingePx = det.HingePixel;
                    if (det.TipValid) row.TipErr = Vector2.Distance(det.TipPixel, f.GtTip);
                    if (det.MidValid) row.MidErr = Vector2.Distance(det.MidPixel, f.GtMid);
                    if (det.HingeValid) row.HingeErr = Vector2.Distance(det.HingePixel, f.GtHinge);
                    row.Raw = det.ModelAngleValid ? det.ModelAngleDeg : float.NaN;
                    row.Sigma = o.Sigma;
                    row.Presence = o.Presence;
                    row.KpDis = det.AngleKeypointDisagreementPx;
                    row.KpNorm = o.KpNorm;
                    row.ViewValid = det.ViewInputValid;

                    // ── estimator: only emitted detections reach it (L1434-1438) ──
                    emitted = false; emitAngle = float.NaN; emitConf = 0f;
                    row.Dispatched = det.AnyValid || det.ModelAngleValid;
                    if (row.Dispatched)
                    {
                        est.SetBasePose(f.BasePos, f.BaseRot, poseTrusted: true);
                        Frame ff = f;
                        est.SetReplayForwardKinematics((float th, out Vector3 tw, out Vector3 mw, out Vector3 hw) =>
                            GroundTruthWorld(ff, ff.LabelScale, ff.BasePos, ff.BaseRot, th, out tw, out mw, out hw));
                        est.SubmitDetection(det);
                        row.Reject = est.LastRejectReason.ToString();
                    }
                    if (emitted && emitConf > 0f) { row.Emitted = emitAngle; row.EmitConf = emitConf; }

                    // ── EKF update, mapped as KalmanPoseFusion.OnHingeAngleEstimated
                    // (GeometryReplaySelfTest L2210-2223) ──
                    bool usable = emitted && emitConf >= fusion.MinVisualHingeConfidence
                        && !float.IsNaN(emitAngle) && !float.IsInfinity(emitAngle);
                    if (usable)
                    {
                        float noiseScale = 1f + (1f - Mathf.Max(emitConf, 0.1f)) * (fusion.VisualNoiseMaxMultiplier - 1f);
                        float sigma = fusion.VisualHingeNoiseStd * noiseScale;
                        float latency = Mathf.Max(0f, -fusion.VisionLatencyOffsetSec);
                        row.EkfUpdated = ekf.UpdateVisualHinge(emitAngle, sigma, latency);
                    }
                    row.Ekf = ekf.HingeAngle;
                    rows.Add(row);
                }
            }
            finally
            {
                est.OnHingeAngleEstimated -= onEmit;
                UnityEngine.Object.DestroyImmediate(go);
            }
        }
        return rows;
    }

    // ══════════════════════════════════════════════════════════════
    // ── Orchestration ─────────────────────────────────────────────
    // ══════════════════════════════════════════════════════════════

    private static bool Run(string[] args, bool openScene)
    {
        string dataRoot = Arg(args, "-crbData", DefaultDataRoot);
        string modelPath = Arg(args, "-crbModel", DefaultModelPath);
        string outDir = Arg(args, "-crbOut", DefaultOutDir);
        string condList = Arg(args, "-crbConditions", DefaultConditionList());
        string existingRoot = Arg(args, "-crbExistingReplayRoot", "");
        int maxFrames = int.Parse(Arg(args, "-crbMaxFrames", "0"), Ci);
        Directory.CreateDirectory(outDir);
        var log = new StringBuilder();
        void L(string m) { log.AppendLine(m); Debug.Log("[ConditionReplay] " + m); }

        L($"data={dataRoot} model={modelPath} out={outDir} conditions={condList}");
        var runs = ResolveRuns(condList);

        // ── scene settings ──────────────────────────────────────
        var detector = FindShippingDetector(openScene, out string scenePath);
        if (detector == null) { L("STOP: no ForearmKeypointDetector in any enabled build scene / open scene"); return false; }
        var s = ReadDetectorSettings(detector, scenePath);
        var fusion = ReadFusionParams();
        var estTemplate = UnityEngine.Object.FindFirstObjectByType<HingeAngleEstimator>(FindObjectsInactive.Include);
        L($"scene={scenePath} sceneModel={s.SceneModelPath}");
        L($"detector: hingeRange={s.HingeRangeDeg} arcSamples={s.ArcSamples} pad={s.CropPadding} input={s.ModelInputSize} " +
          $"minPeak={s.Det.MinPeakConfidence} hm={s.Det.HeatmapSize} midOffLine={s.Det.MidOffLineFrac} " +
          $"fullView={s.EnableFullViewRecovery} misses={s.MissesBeforeFullViewScan} overlap={s.FullViewScanOverlap} hold={s.RecoveryCropHoldDetections} " +
          $"tc: scene={s.EnableTrackedCropScene} minHalf={s.TcMinHalfWindowDeg} pad={s.TcPadding} horizon={s.TcHorizonSec} gain={s.TcRateGain} lock={s.TcLockDetections} refresh={s.TcRefreshSec} " +
          $"norm={s.NormMean}/{s.NormStd} flipV={s.FlipPreprocessV}");
        L($"fusion ({fusion.Origin}): R={fusion.VisualHingeNoiseStd} mult={fusion.VisualNoiseMaxMultiplier} minConf={fusion.MinVisualHingeConfidence} " +
          $"accel={fusion.SigmaHingeAccelDeg} smooth={fusion.SmoothVisualHinge}({fusion.SmoothMinCutoffHz},{fusion.SmoothBeta},{fusion.SmoothDCutoffHz}) latOff={fusion.VisionLatencyOffsetSec}");
        L($"estimator template: {(estTemplate != null ? estTemplate.gameObject.name : "none (component defaults)")}");

        // ── session manifest: physical range gate + vision calibration ──
        Vector2 physRange = new Vector2(-140f, 0f);
        VisionCalibrationProfile visionCal = null;
        SessionManifest manifest = null;
        string manifestPath = Path.Combine(dataRoot, "session.json");
        if (File.Exists(manifestPath))
        {
            manifest = JsonUtility.FromJson<SessionManifest>(File.ReadAllText(manifestPath));
            if (manifest?.ble_calibration != null && manifest.ble_calibration.calibrated
                && manifest.ble_calibration.model_max_deg > manifest.ble_calibration.model_min_deg)
                physRange = new Vector2(manifest.ble_calibration.model_min_deg, manifest.ble_calibration.model_max_deg);
            if (manifest?.vision_calibration != null
                && VisionBleCalibrationSolver.ValidateProfile(manifest.vision_calibration, out _))
                visionCal = manifest.vision_calibration;
        }
        L($"physical range gate {physRange} vision calibration {(visionCal != null ? "session profile" : "identity (none in session.json)")}");
        string policyNote = "no session.json crop block";
        if (manifest?.crop != null)
        {
            bool same = manifest.crop.hinge_range_deg != null && manifest.crop.hinge_range_deg.Length >= 2
                && Mathf.Approximately(manifest.crop.hinge_range_deg[0], s.HingeRangeDeg.x)
                && Mathf.Approximately(manifest.crop.hinge_range_deg[1], s.HingeRangeDeg.y)
                && manifest.crop.arc_samples == s.ArcSamples
                && Mathf.Approximately(manifest.crop.crop_padding, s.CropPadding)
                && manifest.crop.model_input_size == s.ModelInputSize
                && Mathf.Approximately(manifest.crop.half_side_floor_frac, s.HalfSideFloorFrac);
            policyNote = same ? "session.json crop policy == scene" : "session.json crop policy DIFFERS from scene (scene used)";
        }
        L(policyNote);

        // ── frames ──────────────────────────────────────────────
        var sessions = LoadSessions(dataRoot, maxFrames, out int total);
        L($"frames: {total} loaded, sessions: " + string.Join(", ", sessions.Select(g => $"{g[0].Session}={g.Count}")));

        // ── stage A ─────────────────────────────────────────────
        var stageA = StageA(sessions, s);
        L($"stage A: FK→label px mean {stageA["fk_mean_px"]:F2} max {stageA["fk_max_px"]:F2} (n={stageA["fk_n"]}); " +
          $"arc crop == recorded {stageA["arc_exact"]}/{stageA["arc_compared"]}, centre off mean {stageA["arc_center_mean_px"]:F2} max {stageA["arc_center_max_px"]:F1}");

        // ── existing replay (sanity ii) ─────────────────────────
        float existingRawMae = float.NaN;
        string existingReportPath = "";
        if (!string.IsNullOrEmpty(existingRoot))
        {
            L($"running GeometryReplaySelfTest on {existingRoot} …");
            string rep = RunExistingReplay(existingRoot, modelPath);
            existingReportPath = Path.Combine(outDir, "existing_geometry_replay.txt");
            File.WriteAllText(existingReportPath, rep);
            var m = Regex.Match(rep, @"angle : \|err\| vs BLE mean ([\-0-9.]+)");
            if (m.Success) existingRawMae = float.Parse(m.Groups[1].Value, Ci);
            L($"existing replay raw-angle MAE = {existingRawMae:F3} (report {existingReportPath})");
        }

        // ── model ───────────────────────────────────────────────
        var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(modelPath);
        if (asset == null) { L($"STOP: no ModelAsset at {modelPath}"); return false; }
        var shader = Shader.Find(PreprocessShaderName);
        if (shader == null) { L($"STOP: shader {PreprocessShaderName} not found"); return false; }

        var results = new Dictionary<string, List<Row>>();
        using (var runner = new ModelRunner(asset, shader, s))
        {
            L($"model heads: angle={runner.HasAngle} kpNorm={runner.HasKpNorm} presence={runner.HasPresence} sigma={runner.HasSigma} view={runner.HasView}");
            if (!runner.HasPresence || !runner.HasSigma)
                L("WARNING: model lacks presence and/or angle_sigma_degrees");
            var ctx = new Context
            {
                S = s, Fusion = fusion, EstimatorTemplate = estTemplate,
                PhysicalRange = physRange, VisionCal = visionCal, Runner = runner,
            };
            foreach (var run in runs)
            {
                var t0 = DateTime.Now;
                var rows = RunCondition(run, sessions, ctx);
                results[run.Name] = rows;
                WriteFramesCsv(Path.Combine(outDir, run.Name == "recorded_crop" ? "frames_recorded_crop.csv" : $"frames_{run.Name}.csv"), run, rows);
                var st = Stats(rows);
                L($"run {run.Name} ({run.Cond}{(run.TrackedCrop ? " +tc" : "")}, {run.Mode}): {rows.Count} frames in {(DateTime.Now - t0).TotalSeconds:F0}s; " +
                  $"raw MAE {Get(st, "raw", "mae"):F2} est MAE {Get(st, "est", "mae"):F2} (cov {st["emitted_coverage"]:F3}) EKF MAE {Get(st, "ekf", "mae"):F2}; " +
                  $"crops {DictText((Dictionary<string, object>)st["crop_sources"])}; inferences {runner.Inferences} cache hits {runner.CacheHits}");
            }
        }

        WriteSummary(outDir, dataRoot, modelPath, s, fusion, physRange, policyNote, sessions, stageA,
            existingRawMae, existingReportPath, runs, results, log);
        L("done");
        File.WriteAllText(Path.Combine(outDir, "run_log.txt"), log.ToString());
        return true;
    }

    private static Dictionary<string, float> StageA(List<List<Frame>> sessions, DetSettings s)
    {
        float sumFk = 0f, maxFk = 0f; int nFk = 0;
        int exact = 0, compared = 0; float sumC = 0f, maxC = 0f;
        foreach (var frames in sessions)
            foreach (var f in frames)
            {
                GroundTruthWorld(f, f.LabelScale, f.BasePos, f.BaseRot, f.GtAngleDeg, out var tw, out var mw, out var hw);
                Matrix4x4 w2c = f.CamToWorld.inverse;
                void Acc(Vector3 w, Vector2 gt)
                {
                    if (!ArcCropSolver.TryProject(w, w2c, f.Intrinsics, out Vector2 p)) return;
                    float e = Vector2.Distance(p, gt); sumFk += e; maxFk = Mathf.Max(maxFk, e); nFk++;
                }
                Acc(tw, f.GtTip); Acc(mw, f.GtMid); Acc(hw, f.GtHinge);
                if (f.RecordedCrop.width > 0 && !f.RecordedFallback)
                {
                    var res = ArcCropSolver.Solve(BuildCropInput(f, s, f.BasePos, f.BaseRot));
                    if (res.Ok)
                    {
                        compared++;
                        if (res.Rect.Equals(f.RecordedCrop)) exact++;
                        float d = Vector2.Distance(res.Rect.center, f.RecordedCrop.center);
                        sumC += d; maxC = Mathf.Max(maxC, d);
                    }
                }
            }
        return new Dictionary<string, float>
        {
            ["fk_mean_px"] = nFk > 0 ? sumFk / nFk : float.NaN, ["fk_max_px"] = maxFk, ["fk_n"] = nFk,
            ["arc_exact"] = exact, ["arc_compared"] = compared,
            ["arc_center_mean_px"] = compared > 0 ? sumC / compared : float.NaN, ["arc_center_max_px"] = maxC,
        };
    }

    private static string RunExistingReplay(string root, string modelPath)
    {
        var w = ScriptableObject.CreateInstance<GeometryReplaySelfTest>();
        try
        {
            void Set(string n, object v)
            {
                var fi = typeof(GeometryReplaySelfTest).GetField(n, BindingFlags.Instance | BindingFlags.NonPublic);
                if (fi == null) throw new MissingFieldException("GeometryReplaySelfTest." + n);
                fi.SetValue(w, v);
            }
            Set("dataRoot", root);
            Set("modelPath", modelPath);
            Set("replayAllFrames", true);
            Set("writeCsv", true);
            Set("runDirectAnglePath", true);
            Set("runFusedAnglePath", false);
            Set("runLegacyGeometryPath", false);
            Set("runSmoothingSweep", false);
            Set("runAngleHeadDiagnostics", false);
            Set("runFusedPrototype", false);
            Set("runSessionRefinement", false);
            var m = typeof(GeometryReplaySelfTest).GetMethod("Execute", BindingFlags.Instance | BindingFlags.NonPublic);
            return (string)m.Invoke(w, null);
        }
        finally { UnityEngine.Object.DestroyImmediate(w); }
    }

    // ══════════════════════════════════════════════════════════════
    // ── Output ────────────────────────────────────────────────────
    // ══════════════════════════════════════════════════════════════

    private static string N(float v, string fmt = "F3") => float.IsNaN(v) || float.IsInfinity(v) ? "" : v.ToString(fmt, Ci);

    private static void WriteFramesCsv(string path, RunSpec run, List<Row> rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"# condition={run.Name} cond=\"{run.Cond}\" tracked_crop={run.TrackedCrop} mode={run.Mode}; pixel coords are full-frame (1280x960, top-left origin); kpnorm = raw keypoints_norm output");
        sb.AppendLine("session,stem,timestamp,gt_deg,crop_source,crop_x,crop_y,crop_w,crop_h,trust_bits,trust,arc_crop_valid,crop_in_dist,strong," +
            "tip_x,tip_y,mid_x,mid_y,hinge_x,hinge_y,tip_conf,mid_conf,hinge_conf,raw_tip_peak,raw_mid_peak,raw_hinge_peak," +
            "tip_err_px,mid_err_px,hinge_err_px,raw_deg,sigma_deg,presence_tip,presence_mid,presence_hinge,kp_dis_px," +
            "kpnorm0,kpnorm1,kpnorm2,kpnorm3,kpnorm4,kpnorm5,view_valid,dispatched,emitted_deg,emitted_conf,reject_reason," +
            "ekf_updated,ekf_deg,prior_hinge_deg,prior_rate_dps,tracked,window_min,window_max,misses_after,recovery_remaining_after");
        foreach (var r in rows)
        {
            var k = r.KpNorm;
            sb.AppendLine(string.Join(",",
                r.Session, r.Stem, r.T.ToString("F4", Ci), r.Gt.ToString("F3", Ci), r.Source,
                r.Crop.x.ToString(Ci), r.Crop.y.ToString(Ci), r.Crop.width.ToString(Ci), r.Crop.height.ToString(Ci),
                ((int)r.Trust).ToString(Ci), r.Trust.ToString().Replace(", ", "|"),
                (r.Trust & FrameTrust.ArcCropValid) != 0 ? "1" : "0",
                (r.Trust & FrameTrust.CropInDistribution) != 0 ? "1" : "0",
                r.Strong ? "1" : "0",
                N(r.TipPx.x), N(r.TipPx.y), N(r.MidPx.x), N(r.MidPx.y), N(r.HingePx.x), N(r.HingePx.y),
                N(r.TipConf, "F4"), N(r.MidConf, "F4"), N(r.HingeConf, "F4"),
                N(r.RawTipConf, "F4"), N(r.RawMidConf, "F4"), N(r.RawHingeConf, "F4"),
                N(r.TipErr), N(r.MidErr), N(r.HingeErr),
                N(r.Raw, "F4"), N(r.Sigma, "F4"), N(r.Presence.x, "F4"), N(r.Presence.y, "F4"), N(r.Presence.z, "F4"),
                N(r.KpDis),
                k != null ? N(k[0], "F5") : "", k != null ? N(k[1], "F5") : "", k != null ? N(k[2], "F5") : "",
                k != null ? N(k[3], "F5") : "", k != null ? N(k[4], "F5") : "", k != null ? N(k[5], "F5") : "",
                r.ViewValid ? "1" : "0", r.Dispatched ? "1" : "0",
                N(r.Emitted, "F4"), N(r.EmitConf, "F4"), r.Reject,
                r.EkfUpdated ? "1" : "0", N(r.Ekf, "F4"), N(r.PriorHinge), N(r.PriorRate),
                r.Tracked ? "1" : "0", N(r.Window.x, "F2"), N(r.Window.y, "F2"),
                r.MissesAfter.ToString(Ci), r.RecoveryRemainingAfter.ToString(Ci)));
        }
        File.WriteAllText(path, sb.ToString());
    }

    // ── statistics ──────────────────────────────────────────────

    private static readonly (string name, float hi, float lo)[] GtBins =
    {
        ("[0,-30)", float.PositiveInfinity, -30f),
        ("[-30,-60)", -30f, -60f),
        ("[-60,-90)", -60f, -90f),
        ("[-90,-115]", -90f, float.NegativeInfinity),
    };

    private static int BinOf(float gt)
    {
        for (int b = 0; b < GtBins.Length; b++)
            if (gt <= GtBins[b].hi && gt > GtBins[b].lo) return b;
        return GtBins.Length - 1;
    }

    private static float Percentile(List<float> sorted, double p)
    {
        if (sorted.Count == 0) return float.NaN;
        double idx = p * (sorted.Count - 1);
        int lo = (int)Math.Floor(idx), hi = (int)Math.Ceiling(idx);
        return (float)(sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo));
    }

    private static Dictionary<string, object> ErrStats(List<float> signed)
    {
        var abs = signed.Select(x => Math.Abs(x)).OrderBy(x => x).ToList();
        return new Dictionary<string, object>
        {
            ["n"] = signed.Count,
            ["mae"] = abs.Count > 0 ? abs.Average() : float.NaN,
            ["median"] = Percentile(abs, 0.5),
            ["p90"] = Percentile(abs, 0.9),
            ["bias"] = signed.Count > 0 ? signed.Average() : float.NaN,
        };
    }

    private static float Get(Dictionary<string, object> st, string a, string b)
        => Convert.ToSingle(((Dictionary<string, object>)st[a])[b], Ci);

    private static string DictText(Dictionary<string, object> d)
        => string.Join(" ", d.Select(kv => $"{kv.Key}={kv.Value}"));

    private static Dictionary<string, object> Stats(List<Row> rows)
    {
        var st = new Dictionary<string, object>();
        int n = rows.Count;
        st["n"] = n;
        var sources = new SortedDictionary<string, int>();
        foreach (var r in rows) sources[r.Source] = sources.TryGetValue(r.Source, out int c) ? c + 1 : 1;
        st["crop_sources"] = sources.ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        var grouped = new Dictionary<string, object> { ["Arc"] = 0, ["Tracked"] = 0, ["FullView"] = 0, ["Recovery"] = 0, ["Fallback"] = 0, ["Recorded"] = 0 };
        foreach (var kv in sources)
        {
            string g = kv.Key.StartsWith("Fallback", StringComparison.Ordinal) ? "Fallback" : kv.Key;
            grouped[g] = (grouped.TryGetValue(g, out var v) ? (int)v : 0) + kv.Value;
        }
        st["crop_source_groups"] = grouped;
        st["strong_rate"] = n > 0 ? rows.Count(r => r.Strong) / (float)n : float.NaN;
        st["emitted_coverage"] = n > 0 ? rows.Count(r => !float.IsNaN(r.Emitted)) / (float)n : float.NaN;
        st["ekf_updates"] = rows.Count(r => r.EkfUpdated);
        var rejects = new SortedDictionary<string, int>();
        foreach (var r in rows)
        {
            string k = !r.Dispatched ? "NotDispatched" : r.Reject;
            rejects[k] = rejects.TryGetValue(k, out int c) ? c + 1 : 1;
        }
        st["estimator_reasons"] = rejects.ToDictionary(kv => kv.Key, kv => (object)kv.Value);

        var raw = rows.Where(r => !float.IsNaN(r.Raw)).Select(r => r.Raw - r.Gt).ToList();
        var est = rows.Where(r => !float.IsNaN(r.Emitted)).Select(r => r.Emitted - r.Gt).ToList();
        var ekf = rows.Where(r => !float.IsNaN(r.Ekf)).Select(r => r.Ekf - r.Gt).ToList();
        st["raw"] = ErrStats(raw);
        st["est"] = ErrStats(est);
        st["ekf"] = ErrStats(ekf);

        var bins = new Dictionary<string, object>();
        for (int b = 0; b < GtBins.Length; b++)
        {
            var inBin = rows.Where(r => BinOf(r.Gt) == b).ToList();
            var rawB = inBin.Where(r => !float.IsNaN(r.Raw)).Select(r => r.Raw - r.Gt).ToList();
            var estB = inBin.Where(r => !float.IsNaN(r.Emitted)).Select(r => r.Emitted - r.Gt).ToList();
            var ekfB = inBin.Where(r => !float.IsNaN(r.Ekf)).Select(r => r.Ekf - r.Gt).ToList();
            bins[GtBins[b].name] = new Dictionary<string, object>
            {
                ["n"] = inBin.Count,
                ["coverage"] = inBin.Count > 0 ? estB.Count / (float)inBin.Count : float.NaN,
                ["raw_mae"] = rawB.Count > 0 ? rawB.Average(x => Math.Abs(x)) : float.NaN,
                ["raw_bias"] = rawB.Count > 0 ? rawB.Average() : float.NaN,
                ["est_mae"] = estB.Count > 0 ? estB.Average(x => Math.Abs(x)) : float.NaN,
                ["est_n"] = estB.Count,
                ["ekf_mae"] = ekfB.Count > 0 ? ekfB.Average(x => Math.Abs(x)) : float.NaN,
                ["ekf_bias"] = ekfB.Count > 0 ? ekfB.Average() : float.NaN,
            };
        }
        st["by_gt_bin"] = bins;

        // Jitter: consecutive frames of one session, gap ≤ JitterMaxGapSec.
        var dErr = new List<float>(); var dOut = new List<float>();
        for (int i = 1; i < rows.Count; i++)
        {
            var a = rows[i - 1]; var b = rows[i];
            if (a.Session != b.Session || float.IsNaN(a.Ekf) || float.IsNaN(b.Ekf)) continue;
            float gap = b.T - a.T;
            if (gap <= 0f || gap > JitterMaxGapSec) continue;
            dErr.Add((b.Ekf - b.Gt) - (a.Ekf - a.Gt));
            dOut.Add(b.Ekf - a.Ekf);
        }
        st["jitter"] = new Dictionary<string, object>
        {
            ["pairs"] = dErr.Count,
            ["max_gap_s"] = JitterMaxGapSec,
            ["ekf_err_step_rms"] = dErr.Count > 0 ? (float)Math.Sqrt(dErr.Average(x => (double)x * x)) : float.NaN,
            ["ekf_step_rms"] = dOut.Count > 0 ? (float)Math.Sqrt(dOut.Average(x => (double)x * x)) : float.NaN,
        };

        var sig = rows.Where(r => !float.IsNaN(r.Raw) && !float.IsNaN(r.Sigma) && r.Sigma > 0f).ToList();
        var sigSorted = sig.Select(r => r.Sigma).OrderBy(x => x).ToList();
        st["sigma_calibration"] = new Dictionary<string, object>
        {
            ["n"] = sig.Count,
            ["frac_abs_err_lt_sigma"] = sig.Count > 0 ? sig.Count(r => Math.Abs(r.Raw - r.Gt) < r.Sigma) / (float)sig.Count : float.NaN,
            ["frac_abs_err_lt_2sigma"] = sig.Count > 0 ? sig.Count(r => Math.Abs(r.Raw - r.Gt) < 2f * r.Sigma) / (float)sig.Count : float.NaN,
            ["median_sigma"] = Percentile(sigSorted, 0.5),
        };

        Dictionary<string, object> Kp(Func<Row, float> err)
        {
            var e = rows.Select(err).Where(x => !float.IsNaN(x)).OrderBy(x => x).ToList();
            return new Dictionary<string, object>
            {
                ["found_rate"] = n > 0 ? e.Count / (float)n : float.NaN,
                ["mean_px"] = e.Count > 0 ? e.Average() : float.NaN,
                ["median_px"] = Percentile(e, 0.5),
                ["p90_px"] = Percentile(e, 0.9),
            };
        }
        st["kp_px"] = new Dictionary<string, object> { ["tip"] = Kp(r => r.TipErr), ["mid"] = Kp(r => r.MidErr), ["hinge"] = Kp(r => r.HingeErr) };
        var pres = rows.Where(r => !float.IsNaN(r.Presence.x)).ToList();
        st["presence_mean"] = pres.Count > 0
            ? new List<object> { pres.Average(r => r.Presence.x), pres.Average(r => r.Presence.y), pres.Average(r => r.Presence.z) }
            : null;
        return st;
    }

    /// <summary>Paired |err| difference vs the reference over frames both scored, with a
    /// moving-block bootstrap CI on the mean (blocks of consecutive frames in capture order).</summary>
    private static Dictionary<string, object> PairedDelta(List<Row> refRows, List<Row> rows, Func<Row, float> value)
    {
        var map = new Dictionary<string, Row>();
        foreach (var r in rows) map[r.Key] = r;
        var d = new List<double>();
        foreach (var a in refRows)   // reference order = session, capture time
        {
            if (!map.TryGetValue(a.Key, out var b)) continue;
            float va = value(a), vb = value(b);
            if (float.IsNaN(va) || float.IsNaN(vb)) continue;
            d.Add(Math.Abs(vb - b.Gt) - Math.Abs(va - a.Gt));
        }
        var res = new Dictionary<string, object> { ["n"] = d.Count };
        if (d.Count == 0) { res["delta_mae"] = float.NaN; res["ci_lo"] = float.NaN; res["ci_hi"] = float.NaN; return res; }
        double mean = d.Average();
        int nObs = d.Count, L = Math.Min(BootstrapBlock, nObs);
        int blocks = (nObs + L - 1) / L;
        var rng = new System.Random(BootstrapSeed);
        var means = new double[BootstrapResamples];
        for (int b = 0; b < BootstrapResamples; b++)
        {
            double sum = 0; int taken = 0;
            for (int k = 0; k < blocks && taken < nObs; k++)
            {
                int start = rng.Next(0, nObs - L + 1);
                for (int j = 0; j < L && taken < nObs; j++, taken++) sum += d[start + j];
            }
            means[b] = sum / taken;
        }
        Array.Sort(means);
        res["delta_mae"] = (float)mean;
        res["ci_lo"] = (float)means[(int)Math.Floor(0.025 * (BootstrapResamples - 1))];
        res["ci_hi"] = (float)means[(int)Math.Ceiling(0.975 * (BootstrapResamples - 1))];
        return res;
    }

    private static void WriteSummary(string outDir, string dataRoot, string modelPath, DetSettings s,
        FusionParams fusion, Vector2 physRange, string policyNote, List<List<Frame>> sessions,
        Dictionary<string, float> stageA, float existingRawMae, string existingReportPath,
        List<RunSpec> runs, Dictionary<string, List<Row>> results, StringBuilder log)
    {
        var root = new Dictionary<string, object>();
        root["meta"] = new Dictionary<string, object>
        {
            ["generated_at"] = DateTime.Now.ToString("s", Ci),
            ["data"] = dataRoot,
            ["model"] = modelPath,
            ["scene"] = s.ScenePath,
            ["scene_model"] = s.SceneModelPath,
            ["sessions"] = sessions.ToDictionary(g => g[0].Session, g => (object)g.Count),
            ["physical_range_deg"] = new List<object> { physRange.x, physRange.y },
            ["crop_policy_note"] = policyNote,
            ["detector_settings"] = new Dictionary<string, object>
            {
                ["hingeRangeDeg"] = new List<object> { s.HingeRangeDeg.x, s.HingeRangeDeg.y },
                ["arcSamples"] = s.ArcSamples, ["cropPadding"] = s.CropPadding, ["modelInputSize"] = s.ModelInputSize,
                ["halfSideFloorFrac"] = s.HalfSideFloorFrac, ["minPeakConfidence"] = s.Det.MinPeakConfidence,
                ["heatmapSize"] = s.Det.HeatmapSize, ["midOffLineFrac"] = s.Det.MidOffLineFrac,
                ["enableFullViewRecovery"] = s.EnableFullViewRecovery, ["missesBeforeFullViewScan_scene"] = s.MissesBeforeFullViewScan,
                ["fullViewScanOverlap"] = s.FullViewScanOverlap, ["recoveryCropHoldDetections_scene"] = s.RecoveryCropHoldDetections,
                ["enableTrackedCrop_scene"] = s.EnableTrackedCropScene, ["trackedCropMinHalfWindowDeg"] = s.TcMinHalfWindowDeg,
                ["trackedCropPadding"] = s.TcPadding, ["trackedCropHorizonSec"] = s.TcHorizonSec,
                ["trackedCropRateGain"] = s.TcRateGain, ["trackedCropLockDetections"] = s.TcLockDetections,
                ["trackedCropRefreshSec"] = s.TcRefreshSec, ["flipPreprocessV"] = s.FlipPreprocessV,
                ["normalizationMean"] = new List<object> { s.NormMean.x, s.NormMean.y, s.NormMean.z },
                ["normalizationStd"] = new List<object> { s.NormStd.x, s.NormStd.y, s.NormStd.z },
            },
            ["fusion"] = new Dictionary<string, object>
            {
                ["origin"] = fusion.Origin, ["visualHingeNoiseStd"] = fusion.VisualHingeNoiseStd,
                ["visualNoiseMaxMultiplier"] = fusion.VisualNoiseMaxMultiplier,
                ["minVisualHingeConfidence"] = fusion.MinVisualHingeConfidence,
                ["sigmaHingeAccelDeg"] = fusion.SigmaHingeAccelDeg, ["smoothVisualHinge"] = fusion.SmoothVisualHinge,
                ["visionBleLatencyOffsetSec"] = fusion.VisionLatencyOffsetSec,
            },
            ["bootstrap"] = new Dictionary<string, object> { ["block"] = BootstrapBlock, ["resamples"] = BootstrapResamples, ["seed"] = BootstrapSeed },
        };
        root["stage_a"] = stageA.ToDictionary(kv => kv.Key, kv => (object)kv.Value);

        var conds = new Dictionary<string, object>();
        var statsAll = new Dictionary<string, Dictionary<string, object>>();
        foreach (var run in runs)
        {
            var rows = results[run.Name];
            var all = Stats(rows);
            statsAll[run.Name] = all;
            var per = new Dictionary<string, object>();
            foreach (var g in rows.GroupBy(r => r.Session)) per[g.Key] = Stats(g.ToList());
            conds[run.Name] = new Dictionary<string, object>
            {
                ["condition"] = run.Cond.ToString(), ["tracked_crop"] = run.TrackedCrop, ["mode"] = run.Mode.ToString(),
                ["all"] = all, ["sessions"] = per,
            };
        }
        root["conditions"] = conds;

        var paired = new Dictionary<string, object>();
        if (results.TryGetValue("A", out var refRows))
        {
            foreach (var run in runs)
            {
                if (run.Name == "A") continue;
                var rows = results[run.Name];
                paired[run.Name] = new Dictionary<string, object>
                {
                    ["raw"] = PairedDelta(refRows, rows, r => r.Raw),
                    ["est"] = PairedDelta(refRows, rows, r => r.Emitted),
                    ["ekf"] = PairedDelta(refRows, rows, r => r.Ekf),
                };
            }
        }
        root["paired_vs_A"] = paired;

        // ── sanity checks ───────────────────────────────────────
        var sanity = new Dictionary<string, object>();
        sanity["stage_a_fk_ok"] = stageA["fk_mean_px"] <= 2f;
        if (statsAll.TryGetValue("A_nosm", out var nosm))
        {
            sanity["nosm_raw_mae"] = Get(nosm, "raw", "mae");
            sanity["existing_replay_raw_mae"] = existingRawMae;
            sanity["existing_replay_report"] = existingReportPath;
        }
        if (results.TryGetValue("A", out var aRows) && results.TryGetValue("B", out var bRows))
        {
            bool sameCrops = aRows.Count == bRows.Count
                && aRows.Zip(bRows, (a, b) => a.Source == b.Source && a.Crop.Equals(b.Crop)).All(x => x);
            sanity["A_B_identical_crops"] = sameCrops;
            sanity["A_non_strong_frames"] = aRows.Count(r => !r.Strong);
            sanity["B_non_strong_frames"] = bRows.Count(r => !r.Strong);
        }
        if (results.TryGetValue("recorded_crop", out var recRows))
            sanity["recorded_crop_raw_mae"] = Get(statsAll["recorded_crop"], "raw", "mae");
        root["sanity"] = sanity;

        File.WriteAllText(Path.Combine(outDir, "summary.json"), Json(root, 0));
        File.WriteAllText(Path.Combine(outDir, "summary.md"), Markdown(root, runs, statsAll, paired, sessions));
    }

    private static string F(object v, string fmt = "F2")
    {
        if (v == null) return "–";
        float x = Convert.ToSingle(v, Ci);
        return float.IsNaN(x) ? "–" : x.ToString(fmt, Ci);
    }

    private static object D(Dictionary<string, object> d, params string[] path)
    {
        object cur = d;
        foreach (var p in path)
        {
            if (!(cur is Dictionary<string, object> dd) || !dd.TryGetValue(p, out cur)) return null;
        }
        return cur;
    }

    private static string Markdown(Dictionary<string, object> root, List<RunSpec> runs,
        Dictionary<string, Dictionary<string, object>> statsAll, Dictionary<string, object> paired,
        List<List<Frame>> sessions)
    {
        var meta = (Dictionary<string, object>)root["meta"];
        var sa = (Dictionary<string, object>)root["stage_a"];
        var san = (Dictionary<string, object>)root["sanity"];
        var sb = new StringBuilder();
        sb.AppendLine("# Condition replay (Unity batch) — ft_016 on v004 real sample");
        sb.AppendLine();
        sb.AppendLine($"- generated: {meta["generated_at"]}");
        sb.AppendLine($"- data: `{meta["data"]}`");
        sb.AppendLine($"- model: `{meta["model"]}` (scene references `{meta["scene_model"]}`)");
        sb.AppendLine($"- settings scene: `{meta["scene"]}` (opened read-only, never saved); {meta["crop_policy_note"]}");
        sb.AppendLine($"- sessions: " + string.Join(", ", sessions.Select(g => $"{g[0].Session} ({g.Count})")) + "; state reset at each boundary");
        var pr = (List<object>)meta["physical_range_deg"];
        sb.AppendLine($"- physical range gate (session.json BLE calibration): [{F(pr[0])}, {F(pr[1])}] deg; vision calibration: identity unless session.json has one");
        sb.AppendLine($"- EKF is vision-only; closed-loop prior hinge = EKF hinge predicted to the capture time, clamped to the gate");
        sb.AppendLine();
        sb.AppendLine("## Sanity checks");
        sb.AppendLine($"- Stage A: FK→label px mean {F(sa["fk_mean_px"])} max {F(sa["fk_max_px"])} (n={sa["fk_n"]}); arc crop == recorded crop_rect on {sa["arc_exact"]}/{sa["arc_compared"]} (centre offset mean {F(sa["arc_center_mean_px"])} px, max {F(sa["arc_center_max_px"], "F0")} px)");
        if (san.ContainsKey("nosm_raw_mae"))
            sb.AppendLine($"- A with state machine disabled: raw-angle MAE {F(san["nosm_raw_mae"], "F3")}; existing GeometryReplaySelfTest (same data, same model): {F(san["existing_replay_raw_mae"], "F3")}");
        if (san.ContainsKey("recorded_crop_raw_mae"))
            sb.AppendLine($"- Parity control (A on recorded crop_rect): raw-angle MAE {F(san["recorded_crop_raw_mae"], "F3")}");
        if (san.ContainsKey("A_B_identical_crops"))
            sb.AppendLine($"- A vs B identical crop sequences: {san["A_B_identical_crops"]}; non-strong detections: A {san["A_non_strong_frames"]}, B {san["B_non_strong_frames"]}");
        sb.AppendLine();

        void Table(string title, Func<RunSpec, Dictionary<string, object>> pick, bool withDelta)
        {
            sb.AppendLine(title);
            sb.AppendLine();
            sb.AppendLine("| condition | n | strong | est. coverage | raw MAE | est. MAE | est. p90 | est. bias | EKF MAE | EKF p90 | EKF bias | EKF MAE GT≤-90 | est MAE GT≤-90 | jitter (Δerr RMS) | Arc/Tracked/FullView/Recovery/Fallback" + (withDelta ? " | ΔEKF MAE vs A [95% CI] | Δest MAE vs A [95% CI] |" : " |"));
            sb.AppendLine("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---" + (withDelta ? "|---|---|" : "|"));
            foreach (var run in runs)
            {
                var st = pick(run);
                if (st == null) continue;
                var g = (Dictionary<string, object>)st["crop_source_groups"];
                string crops = $"{g["Arc"]}/{g["Tracked"]}/{g["FullView"]}/{g["Recovery"]}/{g["Fallback"]}" + ((int)g["Recorded"] > 0 ? $" (recorded {g["Recorded"]})" : "");
                string line = $"| {run.Name} | {st["n"]} | {F(st["strong_rate"], "F3")} | {F(st["emitted_coverage"], "F3")} | " +
                    $"{F(D(st, "raw", "mae"))} | {F(D(st, "est", "mae"))} | {F(D(st, "est", "p90"))} | {F(D(st, "est", "bias"))} | " +
                    $"{F(D(st, "ekf", "mae"))} | {F(D(st, "ekf", "p90"))} | {F(D(st, "ekf", "bias"))} | " +
                    $"{F(D(st, "by_gt_bin", "[-90,-115]", "ekf_mae"))} | {F(D(st, "by_gt_bin", "[-90,-115]", "est_mae"))} | " +
                    $"{F(D(st, "jitter", "ekf_err_step_rms"))} | {crops}";
                if (withDelta)
                {
                    if (paired.TryGetValue(run.Name, out var pobj))
                    {
                        var p = (Dictionary<string, object>)pobj;
                        string Dl(string k) { var q = (Dictionary<string, object>)p[k]; return $"{F(q["delta_mae"], "+0.00;-0.00")} [{F(q["ci_lo"], "+0.00;-0.00")}, {F(q["ci_hi"], "+0.00;-0.00")}] (n={q["n"]})"; }
                        line += $" | {Dl("ekf")} | {Dl("est")} |";
                    }
                    else line += " | ref | ref |";
                }
                else line += " |";
                sb.AppendLine(line);
            }
            sb.AppendLine();
        }

        Table("## All frames", run => statsAll[run.Name], true);
        foreach (var g in sessions)
        {
            string sess = g[0].Session;
            Table($"## Session {sess}", run =>
            {
                var c = (Dictionary<string, object>)((Dictionary<string, object>)root["conditions"])[run.Name];
                var per = (Dictionary<string, object>)c["sessions"];
                return per.TryGetValue(sess, out var o) ? (Dictionary<string, object>)o : null;
            }, false);
        }

        sb.AppendLine("## MAE by GT bin (all frames): raw / est. / EKF (est. coverage)");
        sb.AppendLine();
        sb.AppendLine("| condition | " + string.Join(" | ", GtBins.Select(b => b.name)) + " |");
        sb.AppendLine("|---|" + string.Join("", GtBins.Select(_ => "---|")));
        foreach (var run in runs)
        {
            var st = statsAll[run.Name];
            sb.AppendLine($"| {run.Name} | " + string.Join(" | ", GtBins.Select(b =>
            {
                var q = (Dictionary<string, object>)((Dictionary<string, object>)st["by_gt_bin"])[b.name];
                return $"{F(q["raw_mae"])} / {F(q["est_mae"])} / {F(q["ekf_mae"])} ({F(q["coverage"], "F2")}, n={q["n"]})";
            })) + " |");
        }
        sb.AppendLine();

        sb.AppendLine("## Raw angle, sigma calibration, keypoints (all frames)");
        sb.AppendLine();
        sb.AppendLine("| condition | raw MAE | raw median | raw p90 | raw bias | median σ | P(|err|<σ) | P(|err|<2σ) | tip px (found) | mid px (found) | hinge px (found) | presence mean | EKF step RMS | jitter pairs |");
        sb.AppendLine("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        foreach (var run in runs)
        {
            var st = statsAll[run.Name];
            string Kp(string k) => $"{F(D(st, "kp_px", k, "median_px"))} med / {F(D(st, "kp_px", k, "mean_px"))} mean ({F(D(st, "kp_px", k, "found_rate"), "F2")})";
            var pm = st["presence_mean"] as List<object>;
            sb.AppendLine($"| {run.Name} | {F(D(st, "raw", "mae"))} | {F(D(st, "raw", "median"))} | {F(D(st, "raw", "p90"))} | {F(D(st, "raw", "bias"))} | " +
                $"{F(D(st, "sigma_calibration", "median_sigma"))} | {F(D(st, "sigma_calibration", "frac_abs_err_lt_sigma"), "F3")} | {F(D(st, "sigma_calibration", "frac_abs_err_lt_2sigma"), "F3")} | " +
                $"{Kp("tip")} | {Kp("mid")} | {Kp("hinge")} | {(pm != null ? string.Join("/", pm.Select(x => F(x, "F2"))) : "–")} | " +
                $"{F(D(st, "jitter", "ekf_step_rms"))} | {D(st, "jitter", "pairs")} |");
        }
        sb.AppendLine();
        sb.AppendLine("Notes: errors in degrees vs BLE GT (model convention). est. = HingeAngleEstimator emitted angle (conf>0); coverage = emitted/frames. " +
            "EKF = vision-only ErrorStateEKF hinge after each frame's update. jitter = RMS frame-to-frame change of the EKF signed error over consecutive same-session frames ≤0.5 s apart. " +
            "Paired deltas: mean(|err_cond| − |err_A|) on frames both scored, moving-block bootstrap (block 20, 2000 resamples, fixed seed). Keypoint px are full-frame px vs label px.");
        return sb.ToString();
    }

    // ── minimal JSON writer ─────────────────────────────────────

    private static string Json(object v, int indent)
    {
        string pad = new string(' ', indent * 2), pad1 = new string(' ', (indent + 1) * 2);
        switch (v)
        {
            case null: return "null";
            case string str: return "\"" + str.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
            case bool b: return b ? "true" : "false";
            case float f: return float.IsNaN(f) || float.IsInfinity(f) ? "null" : f.ToString("R", Ci);
            case double d: return double.IsNaN(d) || double.IsInfinity(d) ? "null" : d.ToString("R", Ci);
            case int i: return i.ToString(Ci);
            case System.Collections.IDictionary dict:
            {
                var parts = new List<string>();
                foreach (System.Collections.DictionaryEntry e in dict)
                    parts.Add(pad1 + Json(e.Key.ToString(), 0) + ": " + Json(e.Value, indent + 1));
                return parts.Count == 0 ? "{}" : "{\n" + string.Join(",\n", parts) + "\n" + pad + "}";
            }
            case System.Collections.IEnumerable list:
            {
                var parts = new List<string>();
                foreach (var e in list) parts.Add(Json(e, indent + 1));
                return "[" + string.Join(", ", parts) + "]";
            }
            default: return Json(v.ToString(), indent);
        }
    }
}
