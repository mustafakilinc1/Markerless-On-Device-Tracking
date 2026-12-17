using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Offline replay of the GEOMETRY path over a recorded capture session.
///
/// Everything downstream of the network — the arc crop, the base pose it is projected
/// from, the hinge-ray triangulator, the reprojection solve, the EKF — has only ever
/// run on a headset with the arm in front of it, where every input is confounded with
/// every other and the only record afterwards is a log line. ForearmDetectorSelfTest
/// scores the model and stops there: it feeds each frame the crop the device already
/// chose, so it cannot see a crop policy failing, a pivot that never triangulates, or
/// a filter that is a pass-through.
///
/// This runs the real components over datasets/real/v003 — 3230 consecutive frames at
/// ~10 Hz with camera pose, intrinsics, base pose, rig geometry and a BLE ground-truth
/// angle stored per frame. It is not a simulation: the crop comes from
/// <see cref="ArcCropSolver"/>, the detection from <see cref="DetectionBuilder"/>, the
/// angle from a real <see cref="HingeAngleEstimator"/> and the filtering from a real
/// <see cref="ErrorStateEKF"/>, all fed a clock made of the capture timestamps.
///
/// Two facts make the replay trustworthy, and both are re-measured on every run
/// (stage A) rather than assumed:
///   * FK from the stored geometry reproduces the stored pixel labels to ~0.4 px —
///     which is the rounding floor of the integer labels themselves.
///   * The arc-crop port reproduces the recorded crop_rect EXACTLY on every frame.
/// If either drifts, the replay says so and stops, instead of reporting geometry
/// conclusions drawn from a rig that no longer matches the capture.
///
/// Run from: MR Trainer > Run Geometry Replay
/// </summary>
public class GeometryReplaySelfTest : EditorWindow
{
    // ── Settings ────────────────────────────────────────────────

    [SerializeField] private string dataRoot = "D:/data/RobotKeypointTraining/datasets/real/v003";
    /// <summary>Blank = whatever ONNX the scene's detector references, so the replay
    /// scores the asset that actually ships.</summary>
    [SerializeField] private string modelPath = "";
    [SerializeField] private int maxFrames = 400;
    [SerializeField] private bool replayAllFrames;
    [SerializeField] private bool writeCsv = true;

    /// <summary>Which rectangle to feed the network.</summary>
    private enum CropSource
    {
        /// <summary>Recompute it with the shipped arc-crop policy — the thing under test.</summary>
        ArcReplay,
        /// <summary>Use the rect the device recorded. A parity control: this reproduces
        /// ForearmDetectorSelfTest's numbers, so a mismatch means the replay's image
        /// path is broken rather than the crop policy.</summary>
        Recorded,
    }
    [SerializeField] private CropSource cropSource = CropSource.ArcReplay;

    /// <summary>Where the base pose comes from each frame.</summary>
    private enum BasePoseSource
    {
        /// <summary>The pose recorded with that frame (the device's own anchor, drift included).</summary>
        PerFrame,
        /// <summary>The FIRST frame's pose, held for the whole session. Isolates what
        /// anchor drift alone costs: any difference from PerFrame is the anchor moving.</summary>
        FrozenFirst,
    }
    [SerializeField] private BasePoseSource basePoseSource = BasePoseSource.PerFrame;

    /// <summary>Which metric scale the geometry runs at.</summary>
    private enum ScaleSource
    {
        /// <summary>base_scale as recorded in the labels — the scale the ground truth
        /// was drawn under, and the only one the pixel labels are consistent with.</summary>
        FromLabel,
        /// <summary>The scene solver's PhysicalKeypointScale today. Answers "what would
        /// the crop do now", and is expected to disagree with the labels.</summary>
        FromScene,
    }
    [SerializeField] private ScaleSource scaleSource = ScaleSource.FromLabel;

    [SerializeField] private bool runDirectAnglePath = true;
    [SerializeField] private bool runLegacyGeometryPath = true;
    [Tooltip("Replay the RUNTIME fused path (HingeAngleEstimator.useFusedAngle) through the EKF.")]
    [SerializeField] private bool runFusedAnglePath = true;
    [Tooltip("After the direct pass, re-run the filter over a grid of One-Euro smoothing " +
             "settings and print MAE / jitter / still / moving / predicted error for each.")]
    [SerializeField] private bool runSmoothingSweep = true;
    [Tooltip("Stage G: bin the raw angle head's error by viewpoint (H1) and by peak " +
             "strength / global-vs-local keypoint decode gap (H2). Diagnostic only.")]
    [SerializeField] private bool runAngleHeadDiagnostics = true;
    [Tooltip("Diagnostic: feed the network a vertically flipped crop (and map the peaks " +
             "back). Answers 'was this model trained on images the other way up?'.")]
    [SerializeField] private bool flipInputV;
    [Tooltip("Stage H: offline prototype of the fused angle estimator (keypoint reprojection " +
             "+ network angle as an uncertainty-weighted prior), scored against the network " +
             "angle alone and pure geometry on identical detections.")]
    [SerializeField] private bool runFusedPrototype = true;
    [Tooltip("Stage I: per capture session, solve the rigid base-pose correction (and BLE " +
             "zero offset) that best aligns the FK labels with confident detections, and write " +
             "it to qa/session_refinement_*.json for scripts/apply_label_refinement.py.")]
    [SerializeField] private bool runSessionRefinement = false;
    [Tooltip("Stage I: also solve a constant BLE angle offset per session.")]
    [SerializeField] private bool refineBleOffset = true;
    [Tooltip("Stage I self-check: inject a known error into every recorded base pose before " +
             "solving (x, y, z in cm along world axes; w = yaw in degrees). Zero = off. The " +
             "solver should report the inverse; recorded poses are restored afterwards.")]
    [SerializeField] private Vector4 refinementInjectedError;

    // The physical range gate, in model degrees. Filled from the session manifest's BLE
    // calibration; the estimator's serialized default is [-75, +95], which would reject a
    // third of v003 outright and make every downstream number meaningless.
    [SerializeField] private Vector2 physicalRangeDeg = new Vector2(-140f, 0f);

    private const int ModelInputSize = 192;
    private const int HeatmapSize = 48;
    private const string PreprocessShaderName = "Hidden/KeypointPreprocess";
    private const string HeatmapOutputName = "heatmaps";
    private const string AngleOutputName = "angle_degrees";
    private const string KeypointsNormOutputName = "keypoints_norm";
    private const string DefaultModelPath = "Assets/Training/rawftmodel.onnx";

    /// <summary>Above this the FK reconstruction no longer matches the capture and no
    /// geometry conclusion from the run is worth anything. The labels are stored as
    /// integers, so ~0.4 px is the floor; 2 px is generous.</summary>
    private const float MaxGeometryCheckPx = 2.0f;

    private string _status = "Ready.";
    private string _report = "";
    private Vector2 _scroll;
    private int _sessionSchemaVersion;
    private VisionCalibrationProfile _sessionVisionCalibration;

    // ── Window ──────────────────────────────────────────────────

    [MenuItem("MR Trainer/Run Geometry Replay")]
    public static void ShowWindow()
    {
        var w = GetWindow<GeometryReplaySelfTest>("Geometry Replay");
        w.minSize = new Vector2(560, 420);
        w.Show();
    }

    /// <summary>Headless entry for automation: results go to the console.</summary>
    [MenuItem("MR Trainer/Run Geometry Replay (Headless)")]
    public static void RunHeadless()
    {
        var w = CreateInstance<GeometryReplaySelfTest>();
        try { Debug.Log(w.Execute()); }
        finally { DestroyImmediate(w); }
    }

    /// <summary>
    /// One-click A/B for a newly ingested real session: the scene's model, every frame,
    /// direct vs fused (runtime code) through the EKF, plus stages G and H. The report and
    /// CSV land in &lt;dataset&gt;/qa like any replay.
    /// </summary>
    [MenuItem("MR Trainer/Run Fused vs Direct Replay (pick dataset)…")]
    public static void RunFusedVersusDirect()
    {
        string root = EditorUtility.OpenFolderPanel(
            "Dataset root (contains images/ and labels/)",
            "D:/data/RobotKeypointTraining/datasets/real", "");
        if (string.IsNullOrEmpty(root)) return;

        var w = CreateInstance<GeometryReplaySelfTest>();
        try
        {
            w.dataRoot = root;
            w.modelPath = "";
            w.replayAllFrames = true;
            w.runDirectAnglePath = true;
            w.runFusedAnglePath = true;
            w.runLegacyGeometryPath = false;
            w.runSmoothingSweep = false;
            w.runAngleHeadDiagnostics = true;
            w.runFusedPrototype = true;
            Debug.Log(w.Execute());
        }
        finally { DestroyImmediate(w); }
    }

    private void OnGUI()
    {
        EditorGUILayout.LabelField("Geometry Replay", EditorStyles.boldLabel);
        EditorGUILayout.HelpBox(
            "Replays a recorded capture session through the real arc crop, detection " +
            "mapping, hinge estimator and EKF. Nothing here needs the headset or the arm.",
            MessageType.None);

        dataRoot = EditorGUILayout.TextField("Data root", dataRoot);
        modelPath = EditorGUILayout.TextField("Model (blank = scene)", modelPath);

        EditorGUILayout.Space();
        cropSource = (CropSource)EditorGUILayout.EnumPopup("Crop source", cropSource);
        basePoseSource = (BasePoseSource)EditorGUILayout.EnumPopup("Base pose", basePoseSource);
        scaleSource = (ScaleSource)EditorGUILayout.EnumPopup("Metric scale", scaleSource);
        physicalRangeDeg = EditorGUILayout.Vector2Field("Physical range (deg)", physicalRangeDeg);

        EditorGUILayout.Space();
        runDirectAnglePath = EditorGUILayout.Toggle("Replay direct-angle path", runDirectAnglePath);
        runLegacyGeometryPath = EditorGUILayout.Toggle("Replay legacy geometry path", runLegacyGeometryPath);
        runFusedAnglePath = EditorGUILayout.Toggle("Replay fused angle path (runtime)", runFusedAnglePath);
        runSessionRefinement = EditorGUILayout.Toggle("Per-session label refinement (I)", runSessionRefinement);
        using (new EditorGUI.DisabledScope(!runSessionRefinement))
            refineBleOffset = EditorGUILayout.Toggle("   also solve BLE offset", refineBleOffset);
        runSmoothingSweep = EditorGUILayout.Toggle("Sweep hinge smoothing", runSmoothingSweep);
        runAngleHeadDiagnostics = EditorGUILayout.Toggle("Angle-head diagnostics (G)", runAngleHeadDiagnostics);

        EditorGUILayout.Space();
        replayAllFrames = EditorGUILayout.Toggle("Replay all frames", replayAllFrames);
        using (new EditorGUI.DisabledScope(replayAllFrames))
            maxFrames = EditorGUILayout.IntField("Max frames", maxFrames);
        writeCsv = EditorGUILayout.Toggle("Write CSV", writeCsv);

        EditorGUILayout.Space();
        if (GUILayout.Button("Run Replay", GUILayout.Height(30)))
        {
            _report = Execute();
            Debug.Log(_report);
        }

        EditorGUILayout.LabelField(_status, EditorStyles.miniLabel);
        _scroll = EditorGUILayout.BeginScrollView(_scroll);
        EditorGUILayout.TextArea(_report, GUILayout.ExpandHeight(true));
        EditorGUILayout.EndScrollView();
    }

    // ── Replay data ─────────────────────────────────────────────

    /// <summary>One recorded frame, with everything the geometry path needs already
    /// resolved out of the label.</summary>
    private class Frame
    {
        public string Stem;
        public string ImagePath;
        public float Timestamp;
        public float GtAngleDeg;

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

        // Filled by the detection pass.
        public ForearmDetection Detection;
        public bool HasDetection;
        public RectInt Crop;
        public ArcCropSolver.Status CropStatus;
        public bool CropWasFallback;
        public bool CropMatchedRecorded;
        public float TipErrPx = float.NaN, MidErrPx = float.NaN, HingeErrPx = float.NaN;
        public bool GtInsideCrop;
        public float GtCropMarginPx;
        public bool GtHingeClipped;

        // Filled by the detection pass for stage G. Normalized [-1, 1] crop coordinates,
        // (x, y) per keypoint in channel order tip, mid, hinge.
        public float[] KpGraph;    // keypoints_norm as the graph exported it
        public float[] KpGlobal;   // global soft-argmax recomputed here from the heatmaps
        public float[] KpLocal;    // argmax + 3x3 soft-argmax, the runtime's decode
        public float[] RawPeak;    // raw heatmap maximum per channel, before any gate

        /// <summary>Smallest 3D distance from a tracked hand joint to the labelled forearm,
        /// metres; -1 = no hand tracked or label predates the field.</summary>
        public float HandDistForearmM = -1f;

        /// <summary>capture_session from the label ("" for older labels).</summary>
        public string Session = "";
    }

    [Serializable] private class SessionCrop
    {
        public float[] hinge_range_deg;
        public int arc_samples;
        public float crop_padding;
        public int model_input_size;
        public float half_side_floor_frac;
    }
    [Serializable] private class SessionBle
    {
        public bool calibrated;
        public float angle_multiplier, angle_offset, model_min_deg, model_max_deg;
    }
    [Serializable] private class SessionManifest
    {
        public int schema_version;
        public SessionCrop crop;
        public SessionBle ble_calibration;
        public VisionCalibrationProfile vision_calibration;
    }

    /// <summary>Arc-crop settings the capture ran under. Read from the session manifest
    /// so a replay of an older session uses that session's policy, not today's defaults.</summary>
    private struct CropPolicy
    {
        public Vector2 HingeRangeDeg;
        public int ArcSamples;
        public float CropPadding;
        public int ModelInputSize;
        public float HalfSideFloorFrac;

        public static CropPolicy Default => new CropPolicy
        {
            HingeRangeDeg = new Vector2(-140f, 0f),
            ArcSamples = 10,
            CropPadding = 2f,
            ModelInputSize = GeometryReplaySelfTest.ModelInputSize,
            HalfSideFloorFrac = ForearmKeypointDetector.ArcCropHalfSideFloorFrac,
        };
    }

    // ── Orchestration ───────────────────────────────────────────

    private string Execute()
    {
        var sb = new StringBuilder();
        try
        {
            string imgDir = Path.Combine(dataRoot, "images");
            string lblDir = Path.Combine(dataRoot, "labels");
            if (!Directory.Exists(imgDir)) return $"ERROR: no images dir at {imgDir}";
            if (!Directory.Exists(lblDir)) return $"ERROR: no labels dir at {lblDir}";

            CropPolicy policy = LoadCropPolicy(dataRoot, out string policyNote);

            _status = "Loading labels…";
            var frames = LoadFrames(imgDir, lblDir, out string loadNote);
            if (frames.Count == 0) return $"ERROR: no usable label/image pairs under {dataRoot}";

            sb.AppendLine("=== Geometry Replay ===");
            sb.AppendLine($"data:   {dataRoot}");
            sb.AppendLine($"frames: {frames.Count}"
                + (replayAllFrames ? " (all)" : $" of {loadNote}"));
            sb.AppendLine($"policy: {policyNote}");
            if (_sessionSchemaVersion < 3 || _sessionVisionCalibration == null)
                sb.AppendLine("vision: session predates schema 3 — scoring under identity");
            else
                sb.AppendLine($"vision: session profile a={_sessionVisionCalibration.gain:F4} " +
                    $"b={_sessionVisionCalibration.bias:F2}° " +
                    $"τ={_sessionVisionCalibration.latency_offset_sec * 1000f:F0}ms " +
                    $"σ={_sessionVisionCalibration.noise_std_deg:F2}°");
            sb.AppendLine($"crop:   {cropSource}   basePose: {basePoseSource}   scale: {scaleSource}"
                + (flipInputV ? "   INPUT FLIPPED VERTICALLY (diagnostic)" : ""));
            sb.AppendLine($"span:   t={frames[0].Timestamp:F1}s → {frames[frames.Count - 1].Timestamp:F1}s, "
                + $"hinge {MinAngle(frames):F1}° … {MaxAngle(frames):F1}°");
            sb.AppendLine();

            // ── Stage A ─────────────────────────────────────────
            _status = "Stage A: geometry self-check…";
            if (!GeometrySelfCheck(frames, policy, sb, out Vector3 replayScale))
                return sb.ToString();

            // ── Stage B+C ───────────────────────────────────────
            _status = "Stage B/C: crop + detection…";
            if (!RunDetectionPass(frames, policy, replayScale, sb, out string modelUsed))
                return sb.ToString();

            // ── Stage G ─────────────────────────────────────────
            if (runAngleHeadDiagnostics)
            {
                _status = "Stage G: angle-head diagnostics…";
                RunAngleHeadDiagnostics(frames, replayScale, sb);
            }

            // ── Stage I ─────────────────────────────────────────
            if (runSessionRefinement)
            {
                _status = "Stage I: per-session label refinement…";
                RunSessionRefinement(frames, replayScale, sb);
            }

            // ── Stage H ─────────────────────────────────────────
            if (runFusedPrototype)
            {
                _status = "Stage H: fused-estimator prototype…";
                RunFusedPrototype(frames, replayScale, sb);
            }

            // ── Stage D+E ───────────────────────────────────────
            if (runDirectAnglePath)
            {
                _status = "Stage D: estimator (direct angle)…";
                RunEstimatorPass(frames, replayScale, preferDirect: true, sb);
                if (runSmoothingSweep)
                {
                    _status = "Stage F: smoothing sweep…";
                    RunSmoothingSweep(frames, replayScale, sb);
                }
            }
            if (runFusedAnglePath)
            {
                _status = "Stage D: estimator (fused, runtime code)…";
                RunEstimatorPass(frames, replayScale, preferDirect: true, sb, fused: true);
            }
            if (runLegacyGeometryPath)
            {
                _status = "Stage D: estimator (legacy geometry)…";
                RunEstimatorPass(frames, replayScale, preferDirect: false, sb);
            }

            if (writeCsv) sb.AppendLine(WriteCsv(frames, modelUsed, replayScale));

            _status = "Done.";
            string report = sb.ToString();
            WriteReport(report);
            return report;
        }
        catch (Exception ex)
        {
            _status = "Failed.";
            return sb + $"\nEXCEPTION: {ex}";
        }
        finally
        {
            EditorUtility.ClearProgressBar();
        }
    }

    private static float MinAngle(List<Frame> f)
    {
        float m = float.MaxValue;
        foreach (var x in f) m = Mathf.Min(m, x.GtAngleDeg);
        return m;
    }

    private static float MaxAngle(List<Frame> f)
    {
        float m = float.MinValue;
        foreach (var x in f) m = Mathf.Max(m, x.GtAngleDeg);
        return m;
    }

    // ── Loading ─────────────────────────────────────────────────

    private CropPolicy LoadCropPolicy(string root, out string note)
    {
        var p = CropPolicy.Default;
        _sessionSchemaVersion = 0;
        _sessionVisionCalibration = null;
        note = "defaults (no session.json)";
        string path = Path.Combine(root, "session.json");
        if (!File.Exists(path)) return p;

        try
        {
            var m = JsonUtility.FromJson<SessionManifest>(File.ReadAllText(path));
            _sessionSchemaVersion = m != null ? m.schema_version : 0;
            if (m?.vision_calibration != null
                && VisionBleCalibrationSolver.ValidateProfile(m.vision_calibration, out _))
                _sessionVisionCalibration = m.vision_calibration;
            if (m?.crop != null)
            {
                if (m.crop.hinge_range_deg != null && m.crop.hinge_range_deg.Length >= 2)
                    p.HingeRangeDeg = new Vector2(m.crop.hinge_range_deg[0], m.crop.hinge_range_deg[1]);
                if (m.crop.arc_samples > 0) p.ArcSamples = m.crop.arc_samples;
                if (m.crop.crop_padding > 0f) p.CropPadding = m.crop.crop_padding;
                if (m.crop.model_input_size > 0) p.ModelInputSize = m.crop.model_input_size;
                if (m.crop.half_side_floor_frac > 0f) p.HalfSideFloorFrac = m.crop.half_side_floor_frac;
            }
            // The estimator's physical range gate is set from the telemetry controller's
            // limits on device, which the BLE range calibrator writes. Offline the
            // manifest's calibration is the same number.
            if (m?.ble_calibration != null && m.ble_calibration.calibrated
                && m.ble_calibration.model_max_deg > m.ble_calibration.model_min_deg)
            {
                physicalRangeDeg = new Vector2(
                    m.ble_calibration.model_min_deg, m.ble_calibration.model_max_deg);
            }
            note = $"session.json: range [{p.HingeRangeDeg.x:F0},{p.HingeRangeDeg.y:F0}]° "
                 + $"samples={p.ArcSamples} pad={p.CropPadding:F2} floor={p.HalfSideFloorFrac:F2}, "
                 + $"gate [{physicalRangeDeg.x:F1},{physicalRangeDeg.y:F1}]°";
        }
        catch (Exception ex)
        {
            note = $"defaults (session.json unreadable: {ex.Message})";
        }
        return p;
    }

    private List<Frame> LoadFrames(string imgDir, string lblDir, out string totalNote)
    {
        var files = new List<string>(Directory.GetFiles(imgDir, "*.jpg"));
        files.AddRange(Directory.GetFiles(imgDir, "*.png"));
        files.Sort(StringComparer.Ordinal);

        var all = new List<Frame>();
        foreach (string img in files)
        {
            string stem = Path.GetFileNameWithoutExtension(img);
            string lbl = Path.Combine(lblDir, stem + ".json");
            if (!File.Exists(lbl)) continue;

            Frame f = ParseLabel(File.ReadAllText(lbl), stem, img);
            if (f != null) all.Add(f);
        }

        // Chronological, because the whole point is the temporal state: the ray buffer,
        // its age window, the EKF. Sorting by filename would be right for this dataset
        // and quietly wrong for a multi-session one.
        all.Sort((a, b) => a.Timestamp.CompareTo(b.Timestamp));
        totalNote = all.Count.ToString();

        if (replayAllFrames || all.Count <= maxFrames) return all;

        // A contiguous PREFIX, not a stride. Striding would break exactly what this
        // harness exists to measure: at 1-in-8 the triangulator sees 0.8 s between rays
        // and the EKF a 0.8 s predict step, neither of which the device ever does.
        return all.GetRange(0, Mathf.Max(1, maxFrames));
    }

    private static bool IsUsableQuaternion(Quaternion q)
    {
        float n = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        return n > 0.5f && n < 1.5f;
    }

    private Frame ParseLabel(string json, string stem, string imgPath)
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
            // Verified against the labels themselves: the recorded euler IS the delta
            // that reproduces the stored pixels (0.38 px mean over v003). Stage A
            // re-measures this every run rather than trusting the note.
            // Labels since 2026-10-13 carry the quaternion FK actually applied; the Euler
            // alone is wrong whenever the hinge transform's authored rotation is not
            // identity. A missing field deserialises as (0,0,0,0), hence the norm check.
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
            HandDistForearmM = l.min_hand_dist_forearm_m,
            Session = l.capture_session ?? "",
        };

        // Row-major, per the schema note on camera_to_world_m: m00,m01,m02,m03,m10,…
        // Matrix4x4's indexer is column-major, so this must be spelled out.
        float[] m = l.camera_to_world_m;
        var c2w = new Matrix4x4();
        c2w.m00 = m[0];  c2w.m01 = m[1];  c2w.m02 = m[2];  c2w.m03 = m[3];
        c2w.m10 = m[4];  c2w.m11 = m[5];  c2w.m12 = m[6];  c2w.m13 = m[7];
        c2w.m20 = m[8];  c2w.m21 = m[9];  c2w.m22 = m[10]; c2w.m23 = m[11];
        c2w.m30 = m[12]; c2w.m31 = m[13]; c2w.m32 = m[14]; c2w.m33 = m[15];
        f.CamToWorld = c2w;

        if (l.crop_rect != null && l.crop_rect.width > 0)
            f.RecordedCrop = new RectInt(l.crop_rect.x, l.crop_rect.y,
                l.crop_rect.width, l.crop_rect.height);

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

    // ── Stage A: does the replay's geometry match the capture? ──

    private ArcCropSolver.Input BuildCropInput(Frame f, in CropPolicy p, Vector3 scale,
        Vector3 basePos, Quaternion baseRot)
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
            BaseScale = scale,
            ForearmRotationOffsetDelta = f.ForearmDelta,
            HingeRangeDeg = p.HingeRangeDeg,
            ArcSamples = p.ArcSamples,
            CropPadding = p.CropPadding,
            ModelInputSize = p.ModelInputSize,
            HalfSideFloorFrac = p.HalfSideFloorFrac,
        };
    }

    /// <summary>The three ground-truth keypoints in world space, forward-kinematically
    /// derived exactly as the capture derived them (mid is the world midpoint, not its
    /// own local position — that is what its recorded derivation says).</summary>
    private static void GroundTruthWorld(Frame f, Vector3 scale, Vector3 basePos,
        Quaternion baseRot, float angleDeg,
        out Vector3 tip, out Vector3 mid, out Vector3 hinge)
    {
        tip = KeypointGeometry.ToWorld(
            new DetectorKeypoint3D { localPosition = f.TipLocal, group = KeypointGroup.Forearm },
            basePos, baseRot, angleDeg, f.PivotLocal, f.AxisLocal, scale, f.ForearmDelta);
        hinge = basePos + baseRot * Vector3.Scale(f.ElbowLocal, scale);
        mid = (tip + hinge) * 0.5f;
    }

    private bool GeometrySelfCheck(List<Frame> frames, CropPolicy policy,
        StringBuilder sb, out Vector3 replayScale)
    {
        Vector3 labelScale = frames[0].LabelScale;
        replayScale = labelScale;

        var solver = UnityEngine.Object.FindFirstObjectByType<SparsePoseSolver>();
        Vector3 sceneScale = solver != null ? solver.PhysicalKeypointScale : Vector3.zero;
        if (scaleSource == ScaleSource.FromScene)
        {
            if (solver == null)
            {
                sb.AppendLine("STOP: scale source is FromScene but no SparsePoseSolver is in the open scene.");
                return false;
            }
            replayScale = sceneScale;
        }

        float sumFk = 0f, maxFk = 0f;
        int nFk = 0;
        int exactCrop = 0, cropCompared = 0;
        float sumCropCenter = 0f, maxCropCenter = 0f;

        foreach (var f in frames)
        {
            GroundTruthWorld(f, labelScale, f.BasePos, f.BaseRot, f.GtAngleDeg,
                out Vector3 tw, out Vector3 mw, out Vector3 hw);

            Matrix4x4 w2c = f.CamToWorld.inverse;
            if (ArcCropSolver.TryProject(tw, w2c, f.Intrinsics, out Vector2 pt))
            { float e = Vector2.Distance(pt, f.GtTip); sumFk += e; maxFk = Mathf.Max(maxFk, e); nFk++; }
            if (ArcCropSolver.TryProject(mw, w2c, f.Intrinsics, out Vector2 pm))
            { float e = Vector2.Distance(pm, f.GtMid); sumFk += e; maxFk = Mathf.Max(maxFk, e); nFk++; }
            if (ArcCropSolver.TryProject(hw, w2c, f.Intrinsics, out Vector2 ph))
            { float e = Vector2.Distance(ph, f.GtHinge); sumFk += e; maxFk = Mathf.Max(maxFk, e); nFk++; }

            // Crop parity is only meaningful under the label's own scale and pose —
            // that is the configuration the device ran when it wrote crop_rect.
            if (f.RecordedCrop.width > 0 && !f.RecordedFallback)
            {
                var res = ArcCropSolver.Solve(BuildCropInput(f, policy, labelScale, f.BasePos, f.BaseRot));
                if (res.Ok)
                {
                    cropCompared++;
                    if (res.Rect.Equals(f.RecordedCrop)) exactCrop++;
                    float d = Vector2.Distance(res.Rect.center, f.RecordedCrop.center);
                    sumCropCenter += d;
                    maxCropCenter = Mathf.Max(maxCropCenter, d);
                }
            }
        }

        float meanFk = nFk > 0 ? sumFk / nFk : float.NaN;
        sb.AppendLine("── A. geometry self-check ───────────────────────────");
        sb.AppendLine($"  FK → label pixels : mean {meanFk:F2} px, max {maxFk:F2} px  (n={nFk})");
        sb.AppendLine($"  arc crop = recorded: {exactCrop}/{cropCompared} exact"
            + (cropCompared > 0
                ? $", center off mean {sumCropCenter / cropCompared:F2} px max {maxCropCenter:F0} px"
                : ""));
        sb.AppendLine($"  label scale        : {labelScale.x:F4}  "
            + $"(forearm {(f0Length(frames[0]) * labelScale.x):F3} m)");
        if (solver != null)
        {
            sb.AppendLine($"  scene scale        : {sceneScale.x:F4}  "
                + $"(forearm {(f0Length(frames[0]) * sceneScale.x):F3} m)"
                + (Mathf.Abs(sceneScale.x - labelScale.x) > 0.005f
                    ? "   ← DIFFERS from the labels" : ""));
        }
        else
        {
            sb.AppendLine("  scene scale        : (no SparsePoseSolver in the open scene)");
        }
        sb.AppendLine($"  replaying at       : {replayScale.x:F4} ({scaleSource})");

        if (float.IsNaN(meanFk) || meanFk > MaxGeometryCheckPx)
        {
            sb.AppendLine();
            sb.AppendLine($"STOP: FK does not reproduce the stored labels (mean {meanFk:F2} px > "
                + $"{MaxGeometryCheckPx:F1} px). The replay's rig no longer matches the capture, so "
                + "nothing downstream would be measuring the pipeline.");
            return false;
        }
        if (cropCompared > 0 && exactCrop < cropCompared)
        {
            sb.AppendLine($"  NOTE: {cropCompared - exactCrop} arc crops differ from the recorded rect. "
                + "The crop policy has changed since the capture; crop numbers below describe TODAY's policy.");
        }
        sb.AppendLine();
        return true;
    }

    /// <summary>Local elbow→tip distance, so a scale can be quoted as a forearm length
    /// in metres rather than as a bare multiplier nobody can sanity-check.</summary>
    private static float f0Length(Frame f) => Vector3.Distance(f.TipLocal, f.ElbowLocal);

    // ── Stage B+C: crop and detect ──────────────────────────────

    private string ResolveModelPath()
    {
        if (!string.IsNullOrWhiteSpace(modelPath)) return modelPath;

        var detector = UnityEngine.Object.FindFirstObjectByType<ForearmKeypointDetector>();
        if (detector != null)
        {
            var so = new SerializedObject(detector);
            var prop = so.FindProperty("modelAsset");
            if (prop != null && prop.objectReferenceValue != null)
            {
                string p = AssetDatabase.GetAssetPath(prop.objectReferenceValue);
                if (!string.IsNullOrEmpty(p)) return p;
            }
        }
        return DefaultModelPath;
    }

    private DetectionBuilder.Settings ResolveDetectionSettings()
    {
        var detector = UnityEngine.Object.FindFirstObjectByType<ForearmKeypointDetector>();
        return detector != null ? detector.DetectionSettings : DetectionBuilder.Settings.Default;
    }

    private bool RunDetectionPass(List<Frame> frames, CropPolicy policy, Vector3 scale,
        StringBuilder sb, out string modelUsed)
    {
        modelUsed = ResolveModelPath();
        var modelAsset = AssetDatabase.LoadAssetAtPath<ModelAsset>(modelUsed);
        if (modelAsset == null)
        {
            sb.AppendLine($"STOP: no ModelAsset at {modelUsed}");
            return false;
        }

        var shader = Shader.Find(PreprocessShaderName);
        if (shader == null)
        {
            sb.AppendLine($"STOP: shader {PreprocessShaderName} not found");
            return false;
        }

        var model = ModelLoader.Load(modelAsset);
        bool hasAngle = false, hasKpNorm = false;
        foreach (var o in model.outputs)
        {
            if (o.name == AngleOutputName) hasAngle = true;
            if (o.name == KeypointsNormOutputName) hasKpNorm = true;
        }

        var settings = ResolveDetectionSettings();
        // 2026-10-14+ models may take a second input, "view" (ModelViewFeatures). The
        // replay feeds it from each label's own pose fields, exactly as the device does.
        bool hasViewInput = model.inputs.Exists(i => i.name == ModelViewFeatures.InputName);
        var viewBuf = new float[ModelViewFeatures.Length];
        var worker = new Worker(model, BackendType.GPUCompute);
        var mat = new Material(shader);
        var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);

        RenderTexture frameRT = null;
        var preprocessRT = new RenderTexture(ModelInputSize, ModelInputSize, 0,
            RenderTextureFormat.ARGBHalf) { name = "ReplayPreprocessRT" };
        preprocessRT.Create();

        var stats = new DetectionStats();
        Vector3 basePos = frames[0].BasePos;
        Quaternion baseRot = frames[0].BaseRot;
        RectInt? lastValidCrop = null;
        int lastValidCropFrame = int.MinValue;
        const int LastValidCropMaxAge = 20;  // matches ForearmKeypointDetector

        try
        {
            for (int i = 0; i < frames.Count; i++)
            {
                if (i % 10 == 0 && EditorUtility.DisplayCancelableProgressBar(
                        "Geometry Replay", $"Detecting {i + 1}/{frames.Count}…",
                        (float)i / frames.Count))
                {
                    sb.AppendLine($"CANCELLED after {i} frames.");
                    break;
                }

                Frame f = frames[i];
                if (basePoseSource == BasePoseSource.PerFrame)
                {
                    basePos = f.BasePos;
                    baseRot = f.BaseRot;
                }

                // ── crop ────────────────────────────────────────
                var arc = ArcCropSolver.Solve(BuildCropInput(f, policy, scale, basePos, baseRot));
                f.CropStatus = arc.Status;

                if (cropSource == CropSource.Recorded && f.RecordedCrop.width > 0)
                {
                    f.Crop = f.RecordedCrop;
                    f.CropWasFallback = f.RecordedFallback;
                }
                else if (arc.Ok)
                {
                    f.Crop = arc.Rect;
                    f.CropWasFallback = false;
                    lastValidCrop = arc.Rect;
                    lastValidCropFrame = i;
                }
                else
                {
                    // The detector's fallback chain: reuse a recent valid crop, else a
                    // centred square. (Its full-view-scan and recovery-tile branches need
                    // live miss counters and are not replayed — see the report note.)
                    f.CropWasFallback = true;
                    f.Crop = (lastValidCrop.HasValue && i - lastValidCropFrame <= LastValidCropMaxAge)
                        ? lastValidCrop.Value
                        : CentredSquare(f.Width, f.Height);
                }
                f.CropMatchedRecorded = f.RecordedCrop.width > 0 && f.Crop.Equals(f.RecordedCrop);

                stats.Record(f, arc);

                // ── preprocess ──────────────────────────────────
                if (!tex.LoadImage(File.ReadAllBytes(f.ImagePath))) continue;

                if (frameRT == null || frameRT.width != tex.width || frameRT.height != tex.height)
                {
                    if (frameRT != null) { frameRT.Release(); DestroyImmediate(frameRT); }
                    // Mipped, like CameraFrameProvider's frame RT: the shader picks the
                    // mip that matches the crop→192 downsample, and without a chain that
                    // resample aliases — which is a real difference in model input, not a
                    // cosmetic one.
                    frameRT = new RenderTexture(tex.width, tex.height, 0, RenderTextureFormat.ARGB32)
                    {
                        useMipMap = true,
                        autoGenerateMips = false,
                        filterMode = FilterMode.Trilinear,
                        wrapMode = TextureWrapMode.Clamp,
                        name = "ReplayFrameRT",
                    };
                    frameRT.Create();
                }
                Graphics.Blit(tex, frameRT);
                frameRT.GenerateMips();

                // Texture2D.LoadImage gives a bottom-left-origin texture, while crop
                // rects (and every label pixel) are top-down. The device's passthrough RT
                // is top-origin, so it can pass crop.y straight through; here the origin
                // flip goes into the V offset instead. Same sampled region either way —
                // and this is the exact convention ForearmDetectorSelfTest is verified
                // under, which is why Recorded-crop mode reproduces its numbers.
                mat.SetVector("_Mean", new Vector3(0.45f, 0.45f, 0.45f));
                mat.SetVector("_InvStd", new Vector3(1f / 0.22f, 1f / 0.22f, 1f / 0.22f));
                mat.SetVector("_CropOffset", new Vector2(
                    (float)f.Crop.x / f.Width,
                    1f - (float)(f.Crop.y + f.Crop.height) / f.Height));
                mat.SetVector("_CropScale", new Vector2(
                    (float)f.Crop.width / f.Width, (float)f.Crop.height / f.Height));
                // The source is an sRGB-encoded JPEG, so no linear→sRGB conversion. On
                // device the passthrough is sampled linear and the conversion is ON; that
                // asymmetry is deliberate and long-settled.
                mat.SetFloat("_LinearToSrgb", 0f);
                mat.SetFloat("_FlipV", flipInputV ? 1f : 0f);
                mat.SetFloat("_TargetSize", ModelInputSize);
                Graphics.Blit(frameRT, preprocessRT, mat);

                // ── inference ───────────────────────────────────
                using (var input = new Tensor<float>(new TensorShape(1, 3, ModelInputSize, ModelInputSize)))
                {
                    TextureConverter.ToTensor(preprocessRT, input, new TextureTransform());
                    if (!hasViewInput)
                        worker.Schedule(input);
                    else
                    {
                        if (!ModelViewFeatures.Compute(f.CamToWorld, f.Intrinsics, f.Crop, f.BaseRot, viewBuf))
                            System.Array.Clear(viewBuf, 0, viewBuf.Length);
                        using var view = new Tensor<float>(new TensorShape(1, ModelViewFeatures.Length), viewBuf);
                        worker.SetInput("image", input);
                        worker.SetInput(ModelViewFeatures.InputName, view);
                        worker.Schedule();
                    }
                }

                float angleDeg = float.NaN;
                if (hasAngle && worker.PeekOutput(AngleOutputName) is Tensor<float> at)
                    using (var cpu = at.ReadbackAndClone())
                        if (cpu.shape.length > 0) angleDeg = cpu[0];

                float[] kpNorm = null;
                if (hasKpNorm && worker.PeekOutput(KeypointsNormOutputName) is Tensor<float> nt)
                    using (var cpu = nt.ReadbackAndClone())
                        if (cpu.shape.length >= 6)
                        {
                            kpNorm = new float[6];
                            for (int k = 0; k < 6; k++) kpNorm[k] = cpu[k];
                        }

                if (!(worker.PeekOutput(HeatmapOutputName) is Tensor<float> ht)) continue;
                float[] hm;
                using (var cpu = ht.ReadbackAndClone())
                {
                    hm = new float[cpu.shape.length];
                    for (int k = 0; k < hm.Length; k++) hm[k] = cpu[k];
                }

                // ── detection ───────────────────────────────────
                var frameData = new CameraFrameData
                {
                    FrameTexture = frameRT,
                    CameraToWorld = f.CamToWorld,
                    Intrinsics = f.Intrinsics,
                    Timestamp = f.Timestamp,
                    Width = f.Width,
                    Height = f.Height,
                };

                FrameTrust trust = FrameTrust.None;
                if (!f.CropWasFallback)
                {
                    trust |= FrameTrust.CropInDistribution;
                    trust |= FrameTrust.ArcCropValid;   // no scan/recovery tiles in replay
                }

                f.KpGraph = kpNorm;
                f.KpGlobal = new float[6];
                f.KpLocal = new float[6];
                f.RawPeak = new float[3];
                for (int k = 0; k < 3 && (k + 1) * HeatmapSize * HeatmapSize <= hm.Length; k++)
                {
                    DecodeNormalized(hm, k, window: -1, out f.KpGlobal[2 * k], out f.KpGlobal[2 * k + 1], out _);
                    DecodeNormalized(hm, k, window: 1, out f.KpLocal[2 * k], out f.KpLocal[2 * k + 1], out f.RawPeak[k]);
                }

                f.Detection = DetectionBuilder.Build(hm, angleDeg, hasAngle, kpNorm,
                    frameData, f.Crop, trust, usedFlip: flipInputV, settings, 0f, out _);
                f.HasDetection = true;

                if (f.Detection.TipValid) f.TipErrPx = Vector2.Distance(f.Detection.TipPixel, f.GtTip);
                if (f.Detection.MidValid) f.MidErrPx = Vector2.Distance(f.Detection.MidPixel, f.GtMid);
                if (f.Detection.HingeValid) f.HingeErrPx = Vector2.Distance(f.Detection.HingePixel, f.GtHinge);
                stats.RecordDetection(f);
            }
        }
        finally
        {
            EditorUtility.ClearProgressBar();
            worker.Dispose();
            DestroyImmediate(mat);
            DestroyImmediate(tex);
            preprocessRT.Release();
            DestroyImmediate(preprocessRT);
            if (frameRT != null) { frameRT.Release(); DestroyImmediate(frameRT); }
        }

        stats.Report(sb, modelUsed, hasAngle, hasKpNorm, cropSource == CropSource.Recorded);
        return true;
    }

    private static RectInt CentredSquare(int w, int h)
    {
        int side = Mathf.Min(w, h);
        return new RectInt((w - side) / 2, (h - side) / 2, side, side);
    }

    /// <summary>
    /// Expected coordinate of one heatmap channel in the model's normalized [-1, 1] grid
    /// (the same linspace model.py's soft_argmax uses). window &lt; 0 averages over the
    /// whole 48x48 map, as the graph does before its angle head; window = 1 averages the
    /// 3x3 around the argmax, as ForearmKeypointDetector decodes at runtime.
    /// </summary>
    private static void DecodeNormalized(float[] hm, int channel, int window,
        out float x, out float y, out float peak)
    {
        int n = HeatmapSize;
        int off = channel * n * n;
        int best = 0;
        peak = float.MinValue;
        for (int i = 0; i < n * n; i++)
            if (hm[off + i] > peak) { peak = hm[off + i]; best = i; }

        int bx = best % n, by = best / n;
        int x0 = window < 0 ? 0 : Mathf.Max(0, bx - window);
        int x1 = window < 0 ? n - 1 : Mathf.Min(n - 1, bx + window);
        int y0 = window < 0 ? 0 : Mathf.Max(0, by - window);
        int y1 = window < 0 ? n - 1 : Mathf.Min(n - 1, by + window);

        double sw = 0, sx = 0, sy = 0;
        for (int yy = y0; yy <= y1; yy++)
            for (int xx = x0; xx <= x1; xx++)
            {
                double w = Math.Max(0f, hm[off + yy * n + xx]);
                sw += w; sx += w * xx; sy += w * yy;
            }
        float cx = sw > 1e-12 ? (float)(sx / sw) : bx;
        float cy = sw > 1e-12 ? (float)(sy / sw) : by;
        x = -1f + 2f * cx / (n - 1);
        y = -1f + 2f * cy / (n - 1);
    }

    /// <summary>Normalized-grid distance → model-input pixels (47 cell steps span [-1, 1],
    /// 4 input px per heatmap cell).</summary>
    private static float NormToInputPx(float d) => d * 0.5f * (HeatmapSize - 1) * (ModelInputSize / (float)HeatmapSize);

    private static float MaxKeypointShiftPx(float[] a, float[] b)
    {
        if (a == null || b == null || a.Length < 6 || b.Length < 6) return float.NaN;
        float m = 0f;
        for (int k = 0; k < 3; k++)
        {
            float dx = a[2 * k] - b[2 * k], dy = a[2 * k + 1] - b[2 * k + 1];
            m = Mathf.Max(m, NormToInputPx(Mathf.Sqrt(dx * dx + dy * dy)));
        }
        return m;
    }

    /// <summary>Where the camera was relative to the hinge, in conventions that do not
    /// depend on the base frame's axis signs (v003 predates the identity-base scan).</summary>
    private struct ViewGeometry
    {
        /// <summary>Angle between the view ray and the hinge axis line, folded to 0..90°.
        /// 0° = looking along the axis, rotation plane seen face-on (angle best observed);
        /// 90° = rotation plane seen edge-on (flexion moves toward/away from the camera).</summary>
        public float AxisObliquityDeg;
        /// <summary>Camera elevation above the pivot, against world up.</summary>
        public float ElevationDeg;
        /// <summary>Horizontal bearing of the camera around the pivot, measured from the
        /// hinge axis' horizontal direction.</summary>
        public float AzimuthDeg;
        public float DistanceM;
    }

    private static ViewGeometry ComputeView(Frame f, Vector3 scale)
    {
        Vector3 pivot = f.BasePos + f.BaseRot * Vector3.Scale(f.PivotLocal, scale);
        Vector3 axis = (f.BaseRot * Vector3.Scale(f.AxisLocal, scale)).normalized;
        Vector3 cam = f.CamToWorld.GetColumn(3);
        Vector3 toCam = cam - pivot;

        float a = Vector3.Angle(-toCam, axis);
        var v = new ViewGeometry
        {
            AxisObliquityDeg = a > 90f ? 180f - a : a,
            ElevationDeg = Mathf.Asin(Mathf.Clamp(Vector3.Dot(toCam.normalized, Vector3.up), -1f, 1f)) * Mathf.Rad2Deg,
            DistanceM = toCam.magnitude,
        };
        Vector3 hCam = Vector3.ProjectOnPlane(toCam, Vector3.up);
        Vector3 hAxis = Vector3.ProjectOnPlane(axis, Vector3.up);
        v.AzimuthDeg = hCam.sqrMagnitude > 1e-8f && hAxis.sqrMagnitude > 1e-8f
            ? Vector3.SignedAngle(hAxis, hCam, Vector3.up)
            : float.NaN;
        return v;
    }

    // ── Stage G: what drives the angle head's error? ────────────

    /// <summary>One binned error table: per bin n, MAE, signed bias, p90, >30° share.</summary>
    private static void BinTable(StringBuilder sb, string title, List<float> key,
        List<float> signedErr, float[] edges, string unit)
    {
        sb.AppendLine($"  {title}");
        for (int b = 0; b < edges.Length - 1; b++)
        {
            var e = new List<float>();
            float bias = 0f;
            for (int i = 0; i < key.Count; i++)
            {
                if (float.IsNaN(key[i]) || key[i] < edges[b] || key[i] >= edges[b + 1]) continue;
                e.Add(Mathf.Abs(signedErr[i]));
                bias += signedErr[i];
            }
            if (e.Count == 0) continue;
            e.Sort();
            int over30 = 0;
            foreach (float x in e) if (x > 30f) over30++;
            float p90 = e[Mathf.Clamp(Mathf.RoundToInt(0.9f * (e.Count - 1)), 0, e.Count - 1)];
            sb.AppendLine($"    [{edges[b],6:F1},{edges[b + 1],6:F1}){unit,-3} n={e.Count,5}  "
                + $"MAE {Mean(e),6:F2}°  bias {bias / e.Count,+7:F2}°  p90 {p90,6:F2}°  >30° {100f * over30 / e.Count,5:F1}%");
        }
    }

    private static float Spearman(List<float> a, List<float> b)
    {
        int n = a.Count;
        if (n < 3) return float.NaN;
        float[] Rank(List<float> v)
        {
            var idx = new int[n];
            for (int i = 0; i < n; i++) idx[i] = i;
            Array.Sort(idx, (i, j) => v[i].CompareTo(v[j]));
            var r = new float[n];
            for (int i = 0; i < n;)
            {
                int j = i;
                while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) j++;
                float avg = (i + j) / 2f;
                for (int k = i; k <= j; k++) r[idx[k]] = avg;
                i = j + 1;
            }
            return r;
        }
        float[] ra = Rank(a), rb = Rank(b);
        double ma = 0, mb = 0;
        for (int i = 0; i < n; i++) { ma += ra[i]; mb += rb[i]; }
        ma /= n; mb /= n;
        double sab = 0, saa = 0, sbb = 0;
        for (int i = 0; i < n; i++)
        {
            double da = ra[i] - ma, db = rb[i] - mb;
            sab += da * db; saa += da * da; sbb += db * db;
        }
        return saa > 0 && sbb > 0 ? (float)(sab / Math.Sqrt(saa * sbb)) : float.NaN;
    }

    /// <summary>
    /// Stage G. Two hypotheses about the RAW angle head (before any vision↔BLE curve):
    /// H1 — its error depends on viewpoint, because its inputs carry none;
    /// H2 — it reads a global soft-argmax that weak peaks drag toward the crop centre,
    /// while the runtime decodes locally. Diagnostic only: nothing here changes a decision.
    /// </summary>
    private void RunAngleHeadDiagnostics(List<Frame> frames, Vector3 scale, StringBuilder sb)
    {
        sb.AppendLine("── G. angle-head diagnostics (raw head vs BLE) ──────────────");

        var err = new List<float>();
        var obl = new List<float>(); var elev = new List<float>(); var azi = new List<float>();
        var dist = new List<float>(); var gt = new List<float>();
        var minPeak = new List<float>(); var shift = new List<float>();
        var graphVsGlobal = new List<float>(); var graphVsLocal = new List<float>();

        foreach (var f in frames)
        {
            if (!f.HasDetection || !f.Detection.ModelAngleValid) continue;
            var v = ComputeView(f, scale);
            err.Add(f.Detection.ModelAngleDeg - f.GtAngleDeg);
            obl.Add(v.AxisObliquityDeg);
            elev.Add(v.ElevationDeg);
            azi.Add(v.AzimuthDeg);
            dist.Add(v.DistanceM);
            gt.Add(f.GtAngleDeg);
            minPeak.Add(f.RawPeak != null
                ? Mathf.Min(f.RawPeak[0], Mathf.Min(f.RawPeak[1], f.RawPeak[2])) : float.NaN);
            float g2l = MaxKeypointShiftPx(f.KpGraph, f.KpLocal);
            shift.Add(g2l);
            graphVsLocal.Add(g2l);
            graphVsGlobal.Add(MaxKeypointShiftPx(f.KpGraph, f.KpGlobal));
        }

        if (err.Count == 0)
        {
            sb.AppendLine("  no frames with a valid model angle — the ONNX has no angle head.");
            sb.AppendLine();
            return;
        }

        var absErr = new List<float>();
        foreach (float e in err) absErr.Add(Mathf.Abs(e));
        sb.AppendLine($"  frames with a model angle: {err.Count}   |err| {Summarise(absErr, "°")}");
        sb.AppendLine();

        // ── H2 premise: is keypoints_norm really the global soft-argmax? ──
        sb.AppendLine("  H2 premise — max per-keypoint distance, model-input px (192 grid):");
        sb.AppendLine($"    graph keypoints_norm vs GLOBAL soft-argmax recomputed : {Summarise(DropNaN(graphVsGlobal))}");
        sb.AppendLine($"    graph keypoints_norm vs runtime LOCAL 3x3 decode      : {Summarise(DropNaN(graphVsLocal))}");
        sb.AppendLine("    (first line ~0 → the head is fed a global soft-argmax; non-zero → the");
        sb.AppendLine("     exported graph decodes differently, e.g. the coordinate_conf variant)");
        sb.AppendLine();

        // ── H2: does error follow peak weakness and the global/local gap? ──
        BinTable(sb, "H2 — by weakest raw peak:", minPeak, err,
            new[] { 0f, 0.1f, 0.2f, 0.4f, 0.6f, 0.8f, 1.01f }, "");
        BinTable(sb, "H2 — by global-vs-local keypoint gap (input px):", shift, err,
            new[] { 0f, 1f, 2f, 4f, 8f, 16f, 1000f }, "px");
        sb.AppendLine($"    Spearman(|err|, gap) = {Spearman(DropNaNPairs(absErr, shift, out var s2), s2):F3}   "
            + $"Spearman(|err|, weakest peak) = {Spearman(DropNaNPairs(absErr, minPeak, out var p2), p2):F3}");
        int tail = 0, tailBigGap = 0, bigGap = 0, n = 0;
        for (int i = 0; i < absErr.Count; i++)
        {
            if (float.IsNaN(shift[i])) continue;
            n++;
            bool big = shift[i] > 4f;
            if (big) bigGap++;
            if (absErr[i] > 30f) { tail++; if (big) tailBigGap++; }
        }
        if (n > 0)
            sb.AppendLine($"    tail (|err|>30°): {tail} frames, {tailBigGap} of them with gap > 4 px "
                + $"(base rate of gap > 4 px: {100f * bigGap / n:F1}%)");
        sb.AppendLine();

        // ── H1: does error follow viewpoint? ──
        BinTable(sb, "H1 — by view-ray angle to hinge axis (0 = rotation plane face-on, 90 = edge-on):",
            obl, err, new[] { 0f, 15f, 30f, 45f, 60f, 75f, 90.01f }, "°");
        BinTable(sb, "H1 — by camera elevation above the pivot:",
            elev, err, new[] { -90f, 0f, 15f, 30f, 45f, 60f, 75f, 90.01f }, "°");
        BinTable(sb, "H1 — by camera azimuth from the hinge axis:",
            azi, err, new[] { -180f, -135f, -90f, -45f, 0f, 45f, 90f, 135f, 180.01f }, "°");
        BinTable(sb, "H1 — by camera distance to pivot:",
            dist, err, new[] { 0f, 0.3f, 0.4f, 0.5f, 0.6f, 0.8f, 5f }, "m");
        var handDist = new List<float>();
        foreach (var f in frames)
            if (f.HasDetection && f.Detection.ModelAngleValid) handDist.Add(f.HandDistForearmM);
        if (handDist.Exists(x => x >= 0f))
            BinTable(sb, "by hand-to-forearm distance (-1 = no tracked hand):",
                handDist, err, new[] { -1.01f, 0f, 0.03f, 0.06f, 0.12f, 10f }, "m");
        BinTable(sb, "context — by true hinge angle:",
            gt, err, new[] { -150f, -120f, -90f, -60f, -30f, 0.01f }, "°");
        sb.AppendLine($"    viewpoint coverage: obliquity {Range(obl)}, elevation {Range(elev)}, "
            + $"azimuth {Range(azi)}, distance {Range(dist, "m")}");
        sb.AppendLine("    (one capture session spans a narrow viewpoint range; a flat H1 table here");
        sb.AppendLine("     does not clear viewpoints this session never visited)");
        sb.AppendLine();
    }

    // ── Stage I: per-session label refinement ───────────────────

    /// <summary>Correction parameters: base-local translation (m), base-local rotation
    /// (axis-angle, deg) about the elbow keypoint, and a BLE angle offset (deg).</summary>
    private const int RefineParams = 7;

    private static void CorrectedBase(Frame f, Vector3 scale, double[] x,
        out Vector3 bp, out Quaternion br)
    {
        Vector3 c = f.BasePos + f.BaseRot * Vector3.Scale(f.ElbowLocal, scale);   // elbow world
        Vector3 rv = new Vector3((float)x[3], (float)x[4], (float)x[5]);
        Quaternion dR = rv.sqrMagnitude > 1e-12f ? Quaternion.AngleAxis(rv.magnitude, rv.normalized) : Quaternion.identity;
        Quaternion Q = f.BaseRot * dR * Quaternion.Inverse(f.BaseRot);   // local rotation mapped to world
        Vector3 T = f.BaseRot * new Vector3((float)x[0], (float)x[1], (float)x[2]);
        br = Q * f.BaseRot;
        bp = c + Q * (f.BasePos - c) + T;
    }

    /// <summary>Residuals (px, 6 per frame: tip/mid/hinge x,y) divided by σ; NaN where a
    /// keypoint was not detected.</summary>
    private static void RefineResiduals(Frame f, Vector3 scale, double[] x, float[] r)
    {
        CorrectedBase(f, scale, x, out Vector3 bp, out Quaternion br);
        GroundTruthWorld(f, scale, bp, br, f.GtAngleDeg + (float)x[6], out Vector3 tw, out Vector3 mw, out Vector3 hw);
        Matrix4x4 w2c = f.CamToWorld.inverse;
        var d = f.Detection;
        float toFull = f.Crop.width > 0 ? f.Crop.width / (float)ModelInputSize : 5f;
        void One(int k, Vector3 w, bool valid, Vector2 det, float conf)
        {
            if (!valid || conf <= 0f || !ArcCropSolver.TryProject(w, w2c, f.Intrinsics, out Vector2 px))
            { r[2 * k] = float.NaN; r[2 * k + 1] = float.NaN; return; }
            float sigma = 1.5f * toFull / Mathf.Max(conf, 0.2f);
            r[2 * k] = (px.x - det.x) / sigma;
            r[2 * k + 1] = (px.y - det.y) / sigma;
        }
        One(0, tw, d.TipValid, d.TipPixel, d.TipConfidence);
        One(1, mw, d.MidValid, d.MidPixel, d.MidConfidence);
        One(2, hw, d.HingeValid, d.HingePixel, d.HingeConfidence);
    }

    /// <summary>Mean full-frame px distance between FK labels and detections.</summary>
    private static float MeanPxResidual(List<Frame> fs, Vector3 scale, double[] x)
    {
        double sum = 0; int n = 0;
        foreach (var f in fs)
        {
            CorrectedBase(f, scale, x, out Vector3 bp, out Quaternion br);
            GroundTruthWorld(f, scale, bp, br, f.GtAngleDeg + (float)x[6], out Vector3 tw, out Vector3 mw, out Vector3 hw);
            Matrix4x4 w2c = f.CamToWorld.inverse;
            var d = f.Detection;
            void Acc(Vector3 w, bool v, Vector2 det, float conf)
            {
                if (!v || conf <= 0f || !ArcCropSolver.TryProject(w, w2c, f.Intrinsics, out Vector2 px)) return;
                sum += Vector2.Distance(px, det); n++;
            }
            Acc(tw, d.TipValid, d.TipPixel, d.TipConfidence);
            Acc(mw, d.MidValid, d.MidPixel, d.MidConfidence);
            Acc(hw, d.HingeValid, d.HingePixel, d.HingeConfidence);
        }
        return n > 0 ? (float)(sum / n) : float.NaN;
    }

    /// <summary>How far the corrected labels move from the recorded ones (full-frame px).</summary>
    private static void LabelShift(List<Frame> fs, Vector3 scale, double[] x, out float mean, out float p95)
    {
        var v = new List<float>();
        foreach (var f in fs)
        {
            Matrix4x4 w2c = f.CamToWorld.inverse;
            CorrectedBase(f, scale, x, out Vector3 bp, out Quaternion br);
            GroundTruthWorld(f, scale, bp, br, f.GtAngleDeg + (float)x[6], out Vector3 t1, out _, out Vector3 h1);
            GroundTruthWorld(f, scale, f.BasePos, f.BaseRot, f.GtAngleDeg, out Vector3 t0, out _, out Vector3 h0);
            if (ArcCropSolver.TryProject(t1, w2c, f.Intrinsics, out Vector2 a) && ArcCropSolver.TryProject(t0, w2c, f.Intrinsics, out Vector2 b))
                v.Add(Vector2.Distance(a, b));
            if (ArcCropSolver.TryProject(h1, w2c, f.Intrinsics, out a) && ArcCropSolver.TryProject(h0, w2c, f.Intrinsics, out b))
                v.Add(Vector2.Distance(a, b));
        }
        mean = Mean(v);
        v.Sort();
        p95 = v.Count > 0 ? v[Mathf.RoundToInt(0.95f * (v.Count - 1))] : float.NaN;
    }

    /// <summary>Huber-weighted Levenberg–Marquardt over the 7 correction parameters with
    /// numeric Jacobians. Small problem: ≤ a few thousand frames × 6 residuals.</summary>
    private static double[] SolveRefinement(List<Frame> fs, Vector3 scale, bool solveOffset, out int iterations)
    {
        int nActive = solveOffset ? RefineParams : RefineParams - 1;
        var x = new double[RefineParams];
        var r0 = new float[6]; var r1 = new float[6];
        double lambda = 1e-2;
        const double Huber = 3.0;
        double Cost(double[] xx)
        {
            double c = 0;
            foreach (var f in fs)
            {
                RefineResiduals(f, scale, xx, r0);
                foreach (float e in r0)
                {
                    if (float.IsNaN(e)) continue;
                    double a = Math.Abs(e);
                    c += a <= Huber ? 0.5 * a * a : Huber * (a - 0.5 * Huber);
                }
            }
            return c;
        }

        double cost = Cost(x);
        double[] steps = { 0.002, 0.002, 0.002, 0.2, 0.2, 0.2, 0.2 };   // m, m, m, deg, deg, deg, deg
        iterations = 0;
        for (int it = 0; it < 25; it++)
        {
            iterations = it + 1;
            var H = new double[nActive, nActive];
            var g = new double[nActive];
            var J = new double[6, nActive];
            foreach (var f in fs)
            {
                RefineResiduals(f, scale, x, r0);
                for (int j = 0; j < nActive; j++)
                {
                    double keep = x[j];
                    x[j] = keep + steps[j];
                    RefineResiduals(f, scale, x, r1);
                    x[j] = keep;
                    for (int k = 0; k < 6; k++)
                        J[k, j] = float.IsNaN(r0[k]) || float.IsNaN(r1[k]) ? 0 : (r1[k] - r0[k]) / steps[j];
                }
                for (int k = 0; k < 6; k++)
                {
                    if (float.IsNaN(r0[k])) continue;
                    double a = Math.Abs(r0[k]);
                    double w = a <= Huber ? 1.0 : Huber / a;     // IRLS Huber weight
                    for (int i = 0; i < nActive; i++)
                    {
                        g[i] += w * J[k, i] * r0[k];
                        for (int j = 0; j < nActive; j++) H[i, j] += w * J[k, i] * J[k, j];
                    }
                }
            }

            bool improved = false;
            for (int attempt = 0; attempt < 6 && !improved; attempt++)
            {
                var A = (double[,])H.Clone();
                var b = new double[nActive];
                for (int i = 0; i < nActive; i++) { A[i, i] *= 1 + lambda; b[i] = -g[i]; }
                if (!SolveLinear(A, b)) { lambda *= 10; continue; }
                var xn = (double[])x.Clone();
                for (int i = 0; i < nActive; i++) xn[i] += b[i];
                double cn = Cost(xn);
                if (cn < cost)
                {
                    double rel = (cost - cn) / Math.Max(cost, 1e-9);
                    x = xn; cost = cn; lambda = Math.Max(lambda * 0.3, 1e-6); improved = true;
                    if (rel < 1e-5) return x;
                }
                else lambda *= 10;
            }
            if (!improved) break;
        }
        return x;
    }

    /// <summary>Gaussian elimination with partial pivoting; solution written into b.</summary>
    private static bool SolveLinear(double[,] A, double[] b)
    {
        int n = b.Length;
        for (int c = 0; c < n; c++)
        {
            int piv = c;
            for (int r = c + 1; r < n; r++) if (Math.Abs(A[r, c]) > Math.Abs(A[piv, c])) piv = r;
            if (Math.Abs(A[piv, c]) < 1e-12) return false;
            if (piv != c)
            {
                for (int k = 0; k < n; k++) { double t = A[c, k]; A[c, k] = A[piv, k]; A[piv, k] = t; }
                double tb = b[c]; b[c] = b[piv]; b[piv] = tb;
            }
            for (int r = c + 1; r < n; r++)
            {
                double m = A[r, c] / A[c, c];
                for (int k = c; k < n; k++) A[r, k] -= m * A[c, k];
                b[r] -= m * b[c];
            }
        }
        for (int r = n - 1; r >= 0; r--)
        {
            double s = b[r];
            for (int k = r + 1; k < n; k++) s -= A[r, k] * b[k];
            b[r] = s / A[r, r];
        }
        return true;
    }

    [Serializable] private class SessionRefinement
    {
        public string session;
        public int frames_used, frames_holdout;
        public float[] translation_base_local_m;
        public float[] rotation_base_local_axis_angle_deg;
        public float ble_offset_deg;
        public bool ble_offset_solved;
        public float fit_residual_px_before, fit_residual_px_after;
        public float holdout_residual_px_before, holdout_residual_px_after;
        public float label_shift_px_mean, label_shift_px_p95;
        public string verdict;
    }
    [Serializable] private class RefinementReport
    {
        public string created_utc, data_root, model, note;
        public SessionRefinement[] sessions;
    }

    /// <summary>
    /// Stage I. Per capture session, the rigid correction of the recorded base pose (about
    /// the elbow) plus an optional BLE zero offset that best explains confident detections.
    ///
    /// CAUTION: this moves labels toward what the detector sees. With a detector whose
    /// keypoint definitions or biases differ from the labels (e.g. a model not trained on
    /// this arm), it would bake that bias into the labels. Apply only when stage C shows the
    /// model reads this arm well, and check that holdout residuals drop as much as fit ones.
    /// </summary>
    private void RunSessionRefinement(List<Frame> frames, Vector3 scale, StringBuilder sb)
    {
        sb.AppendLine("── I. per-session label refinement (rigid base correction + BLE offset) ──────────────");
        var restorePos = new Dictionary<Frame, Vector3>();
        var restoreRot = new Dictionary<Frame, Quaternion>();
        if (refinementInjectedError != Vector4.zero)
        {
            Quaternion yaw = Quaternion.AngleAxis(refinementInjectedError.w, Vector3.up);
            Vector3 dt = new Vector3(refinementInjectedError.x, refinementInjectedError.y, refinementInjectedError.z) / 100f;
            foreach (var f in frames)
            {
                restorePos[f] = f.BasePos; restoreRot[f] = f.BaseRot;
                Vector3 c = f.BasePos + f.BaseRot * Vector3.Scale(f.ElbowLocal, scale);
                f.BaseRot = yaw * f.BaseRot;
                f.BasePos = c + yaw * (f.BasePos - c) + dt;
            }
            sb.AppendLine($"  SELF-CHECK: injected {dt.magnitude * 100f:F1} cm (world {refinementInjectedError.x:F1},{refinementInjectedError.y:F1},{refinementInjectedError.z:F1}) " +
                          $"+ {refinementInjectedError.w:F1}° yaw about the elbow into every recorded base pose");
        }
        try { RunSessionRefinementCore(frames, scale, sb); }
        finally
        {
            foreach (var kv in restorePos) kv.Key.BasePos = kv.Value;
            foreach (var kv in restoreRot) kv.Key.BaseRot = kv.Value;
        }
    }

    private void RunSessionRefinementCore(List<Frame> frames, Vector3 scale, StringBuilder sb)
    {
        var bySession = new Dictionary<string, List<Frame>>();
        foreach (var f in frames)
        {
            if (!f.HasDetection || f.CropWasFallback) continue;
            var d = f.Detection;
            int peaks = (d.TipValid && d.TipConfidence >= 0.5f ? 1 : 0)
                      + (d.MidValid && d.MidConfidence >= 0.5f ? 1 : 0)
                      + (d.HingeValid && d.HingeConfidence >= 0.5f ? 1 : 0);
            if (peaks < 2) continue;
            string key = string.IsNullOrEmpty(f.Session) ? "(no capture_session)" : f.Session;
            if (!bySession.TryGetValue(key, out var list)) bySession[key] = list = new List<Frame>();
            list.Add(f);
        }

        var results = new List<SessionRefinement>();
        foreach (var kv in bySession)
        {
            var all = kv.Value;
            if (all.Count < 60)
            {
                sb.AppendLine($"  {kv.Key}: only {all.Count} confident frames — skipped (need ≥ 60)");
                continue;
            }
            var fit = new List<Frame>(); var hold = new List<Frame>();
            for (int i = 0; i < all.Count; i++) (i % 5 == 4 ? hold : fit).Add(all[i]);

            var zero = new double[RefineParams];
            double[] x = SolveRefinement(fit, scale, refineBleOffset, out int iters);
            var res = new SessionRefinement
            {
                session = kv.Key,
                frames_used = fit.Count,
                frames_holdout = hold.Count,
                translation_base_local_m = new[] { (float)x[0], (float)x[1], (float)x[2] },
                rotation_base_local_axis_angle_deg = new[] { (float)x[3], (float)x[4], (float)x[5] },
                ble_offset_deg = (float)x[6],
                ble_offset_solved = refineBleOffset,
                fit_residual_px_before = MeanPxResidual(fit, scale, zero),
                fit_residual_px_after = MeanPxResidual(fit, scale, x),
                holdout_residual_px_before = MeanPxResidual(hold, scale, zero),
                holdout_residual_px_after = MeanPxResidual(hold, scale, x),
            };
            LabelShift(all, scale, x, out res.label_shift_px_mean, out res.label_shift_px_p95);
            float tCm = new Vector3(res.translation_base_local_m[0], res.translation_base_local_m[1], res.translation_base_local_m[2]).magnitude * 100f;
            float rDeg = new Vector3(res.rotation_base_local_axis_angle_deg[0], res.rotation_base_local_axis_angle_deg[1], res.rotation_base_local_axis_angle_deg[2]).magnitude;
            bool holdoutImproved = res.holdout_residual_px_after < 0.9f * res.holdout_residual_px_before;
            bool plausible = tCm <= 8f && rDeg <= 10f && Mathf.Abs(res.ble_offset_deg) <= 10f;
            res.verdict = !plausible ? "REJECT: correction implausibly large - check the detector on this arm"
                : !holdoutImproved ? "NO GAIN: holdout residual did not drop >=10% - keep the recorded labels"
                : "APPLY: holdout residual dropped - labels can be re-derived with this correction";
            results.Add(res);

            sb.AppendLine($"  {kv.Key}: {fit.Count} fit + {hold.Count} holdout frames, {iters} LM iterations");
            sb.AppendLine($"    correction: translation {tCm:F2} cm ({res.translation_base_local_m[0] * 100f:F2}, {res.translation_base_local_m[1] * 100f:F2}, {res.translation_base_local_m[2] * 100f:F2}) base-local, " +
                          $"rotation {rDeg:F2}°, BLE offset {(refineBleOffset ? res.ble_offset_deg.ToString("F2") + "°" : "not solved")}");
            sb.AppendLine($"    label↔detection px: fit {res.fit_residual_px_before:F2} → {res.fit_residual_px_after:F2}, " +
                          $"holdout {res.holdout_residual_px_before:F2} → {res.holdout_residual_px_after:F2}");
            sb.AppendLine($"    labels would move: mean {res.label_shift_px_mean:F2} px, p95 {res.label_shift_px_p95:F2} px");
            sb.AppendLine($"    {res.verdict}");
        }

        if (results.Count > 0)
        {
            try
            {
                string dir = Path.Combine(dataRoot, "qa");
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, $"session_refinement_{DateTime.Now:yyyyMMdd_HHmmss}.json");
                var report = new RefinementReport
                {
                    created_utc = DateTime.UtcNow.ToString("o"),
                    data_root = dataRoot,
                    model = ResolveModelPath(),
                    note = "Apply with RobotKeypointTraining/scripts/apply_label_refinement.py; only sessions whose verdict starts with APPLY are applied by default.",
                    sessions = results.ToArray(),
                };
                File.WriteAllText(path, JsonUtility.ToJson(report, true));
                sb.AppendLine($"  written: {path}");
            }
            catch (Exception ex) { sb.AppendLine($"  refinement JSON not written: {ex.Message}"); }
        }
        sb.AppendLine("  NOTE: moves labels toward the detector — only trustworthy for a detector validated on this arm (stage C).");
        sb.AppendLine();
    }

    // ── Stage H: fused-estimator prototype ──────────────────────

    /// <summary>Forward model of the label FK: tip, mid, hinge pixels at hinge angle θ
    /// for a given base pose.</summary>
    private static (Vector2 tip, Vector2 mid, Vector2 hinge, bool ok) ProjectFk(Frame f, Vector3 scale,
        Vector3 bp, Quaternion br, Matrix4x4 w2c, float th)
    {
        GroundTruthWorld(f, scale, bp, br, th, out Vector3 tw, out Vector3 mw, out Vector3 hw);
        bool ok = ArcCropSolver.TryProject(tw, w2c, f.Intrinsics, out Vector2 pt)
                & ArcCropSolver.TryProject(mw, w2c, f.Intrinsics, out Vector2 pm)
                & ArcCropSolver.TryProject(hw, w2c, f.Intrinsics, out Vector2 ph);
        return (pt, pm, ph, ok);
    }

    /// <summary>How many full-frame px the tip moves per degree at the true angle.</summary>
    private static float TipPxPerDegree(Frame f, Vector3 scale, Vector3 bp, Quaternion br)
    {
        Matrix4x4 w2c = f.CamToWorld.inverse;
        var c0 = ProjectFk(f, scale, bp, br, w2c, f.GtAngleDeg - 0.5f);
        var c1 = ProjectFk(f, scale, bp, br, w2c, f.GtAngleDeg + 0.5f);
        return c0.ok && c1.ok ? Vector2.Distance(c0.tip, c1.tip) : float.NaN;
    }

    /// <summary>Signed angle error of one variant on one frame under a given base pose,
    /// or NaN when the variant produces no estimate.</summary>
    private static float EvalVariant(Frame f, Vector3 scale, FusedVariant v,
        Vector3 bp, Quaternion br, float lo, float hi)
    {
        var d = f.Detection;
        if (v.RuntimeGate && !float.IsNaN(d.AngleKeypointDisagreementPx))
        {
            bool hingeSeen = (d.Trust & FrameTrust.PeakHinge) != 0;
            if (d.AngleKeypointDisagreementPx > (hingeSeen ? 6f : 2f)) return float.NaN;
        }

        Matrix4x4 w2c = f.CamToWorld.inverse;
        float toFull = f.Crop.width > 0 ? f.Crop.width / (float)ModelInputSize : 5f;
        // Same quantities the runtime fused path reads, so tuned constants transfer:
        // kpDis (mean over valid keypoints, input px) and the gated peak confidences.
        float gap = float.IsNaN(d.AngleKeypointDisagreementPx) ? 16f : d.AngleKeypointDisagreementPx;
        float minPeak = Mathf.Min(d.TipConfidence, Mathf.Min(d.MidConfidence, d.HingeConfidence));

        Vector2 tipPx = v.GroundTruthPixels ? f.GtTip : d.TipPixel;
        Vector2 midPx = v.GroundTruthPixels ? f.GtMid : d.MidPixel;
        bool tipOk = v.GroundTruthPixels || (d.TipValid && d.TipConfidence > 0f);
        bool midOk = v.GroundTruthPixels || (d.MidValid && d.MidConfidence > 0f);
        float tipSigma = v.Geometry && tipOk
            ? v.KpSigmaInputPx * toFull / Mathf.Max(v.GroundTruthPixels ? 1f : d.TipConfidence, 0.2f) : 0f;
        float midSigma = v.Geometry && midOk
            ? v.KpSigmaInputPx * toFull / Mathf.Max(v.GroundTruthPixels ? 1f : d.MidConfidence, 0.2f) : 0f;

        Vector2 shift = Vector2.zero;
        if (v.HingeShift && d.HingeValid && d.HingeConfidence > 0f)
        {
            var atGuess = ProjectFk(f, scale, bp, br, w2c, -60f);
            if (atGuess.ok) shift = d.HingePixel - atGuess.hinge;   // hinge is angle-independent
        }

        float prior = float.NaN, priorSigma = 0f;
        if (v.Prior && d.ModelAngleValid)
        {
            prior = d.ModelAngleDeg;
            priorSigma = v.PriorSigmaDeg
                + v.PriorGapGainDeg * (float.IsNaN(gap) ? 0f : gap)
                + (minPeak < 0.4f ? v.PriorWeakPeakDeg : 0f);
        }

        return SolveFused(th => { var p = ProjectFk(f, scale, bp, br, w2c, th); return (p.tip + shift, p.mid + shift, p.ok); },
                tipPx, tipSigma, midPx, midSigma, prior, priorSigma, lo, hi, out float est)
            ? est - f.GtAngleDeg
            : float.NaN;
    }

    /// <summary>
    /// Registration sensitivity. On v003 the detector was fine-tuned on FK labels drawn
    /// from these very anchor poses, so geometry with the recorded pose is near-circular.
    /// Shifting the base pose by a known amount shows what anchor error a real session can
    /// afford, and whether the network prior and the hinge shift absorb it.
    /// </summary>
    private void RunRegistrationSensitivity(List<Frame> frames, Vector3 scale,
        List<FusedVariant> variants, StringBuilder sb)
    {
        sb.AppendLine("  registration sensitivity — base pose shifted by a constant error, every 2nd frame,");
        sb.AppendLine("  averaged over 4 horizontal directions (translation) / both signs (yaw). MAE | >15% | >30%:");
        var pert = new (float cm, float yaw)[] { (0, 0), (1, 0), (2, 0), (4, 0), (0, 2), (0, 5), (2, 2) };
        var dirs = new[] { Vector3.right, Vector3.left, Vector3.forward, Vector3.back };
        float lo = physicalRangeDeg.x, hi = physicalRangeDeg.y;

        var header = new StringBuilder("    variant".PadRight(48));
        foreach (var p in pert) header.Append($"  {p.cm:F0}cm/{p.yaw:F0}deg".PadRight(22));
        sb.AppendLine(header.ToString());

        foreach (var v in variants)
        {
            var line = new StringBuilder(("    " + v.Label).PadRight(48));
            foreach (var p in pert)
            {
                var err = new List<float>();
                int nDir = p.cm > 0 ? dirs.Length : (p.yaw > 0 ? 2 : 1);
                for (int k = 0; k < nDir; k++)
                {
                    for (int i = 0; i < frames.Count; i += 2)
                    {
                        var f = frames[i];
                        if (!f.HasDetection) continue;
                        Vector3 bp = f.BasePos + (p.cm > 0 ? dirs[k] * (p.cm / 100f) : Vector3.zero);
                        float yaw = p.yaw * (p.cm > 0 ? 1f : (k == 0 ? 1f : -1f));
                        Quaternion br = Quaternion.AngleAxis(yaw, Vector3.up) * f.BaseRot;
                        float e = EvalVariant(f, scale, v, bp, br, lo, hi);
                        if (!float.IsNaN(e)) err.Add(Mathf.Abs(e));
                    }
                }
                int o15 = 0, o30 = 0;
                foreach (float x in err) { if (x > 15f) o15++; if (x > 30f) o30++; }
                line.Append(err.Count > 0
                    ? $"  {Mean(err),5:F2}|{100f * o15 / err.Count,4:F1}|{100f * o30 / err.Count,4:F1}".PadRight(22)
                    : "  n/a".PadRight(22));
            }
            sb.AppendLine(line.ToString());
        }
        sb.AppendLine();
    }

    /// <summary>One estimator variant. Geometry = tip/mid reprojection over the hinge
    /// angle with the frame's anchor base pose; prior = the network angle with a variance
    /// that grows with the global-vs-local decode gap and with peak weakness (stage G).</summary>
    private struct FusedVariant
    {
        public string Label;
        public bool Geometry, Prior, HingeShift, GroundTruthPixels, RuntimeGate;
        public float KpSigmaInputPx;     // keypoint σ in model-input px at full confidence
        public float PriorSigmaDeg;      // network-angle σ when its decode is clean
        public float PriorGapGainDeg;    // + this many degrees per input px of decode gap
        public float PriorWeakPeakDeg;   // + this when the weakest raw peak is < 0.4
    }

    private sealed class VariantStats
    {
        public readonly List<float> Err = new List<float>();
        public readonly List<float> Cond = new List<float>();   // tip px per degree at truth
        public readonly List<float> Elev = new List<float>();
        public readonly List<float> Hand = new List<float>();
        public readonly List<float> Signed = new List<float>();
        public int Frames;
    }

    /// <summary>
    /// Per-frame MAP solve over the hinge angle. Static and allocation-light so it can be
    /// lifted into HingeAngleEstimator unchanged if it earns its place.
    /// cost(θ) = Σ_k ln(1 + (r_k(θ)/σ_k)²)  [Cauchy, keypoint reprojection]
    ///         + ((θ − θ_net)/σ_net)² / 2    [network prior]
    /// </summary>
    private static bool SolveFused(Func<float, (Vector2 tip, Vector2 mid, bool ok)> project,
        Vector2 tipPx, float tipSigma, Vector2 midPx, float midSigma,
        float priorDeg, float priorSigma, float lo, float hi, out float best)
    {
        best = float.NaN;
        bool useTip = tipSigma > 0f, useMid = midSigma > 0f, usePrior = priorSigma > 0f && !float.IsNaN(priorDeg);
        if (!useTip && !useMid && !usePrior) return false;

        float Cost(float th)
        {
            float c = 0f;
            if (useTip || useMid)
            {
                var p = project(th);
                if (!p.ok) return float.PositiveInfinity;
                if (useTip) { float r = (p.tip - tipPx).magnitude / tipSigma; c += Mathf.Log(1f + r * r); }
                if (useMid) { float r = (p.mid - midPx).magnitude / midSigma; c += Mathf.Log(1f + r * r); }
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
        best = 0.5f * (a + b);
        return true;
    }

    private void RunFusedPrototype(List<Frame> frames, Vector3 scale, StringBuilder sb)
    {
        sb.AppendLine("── H. fused-estimator prototype (identical detections, vs BLE) ──────────────");

        var variants = new List<FusedVariant>
        {
            new FusedVariant { Label = "oracle: geometry on LABEL pixels", Geometry = true, GroundTruthPixels = true, KpSigmaInputPx = 1.5f },
            new FusedVariant { Label = "network angle, no gate", Prior = true, PriorSigmaDeg = 1f },
            new FusedVariant { Label = "network angle + runtime kpDis gate", Prior = true, PriorSigmaDeg = 1f, RuntimeGate = true },
            new FusedVariant { Label = "geometry (anchor pivot)", Geometry = true, KpSigmaInputPx = 1.5f },
            new FusedVariant { Label = "geometry + hinge shift", Geometry = true, HingeShift = true, KpSigmaInputPx = 1.5f },
        };
        foreach (bool shift in new[] { false, true })
            foreach (float kp in new[] { 1.5f, 3f })
                foreach (float ps in new[] { 4f, 8f })
                    foreach (float gain in new[] { 0f, 0.5f })
                        variants.Add(new FusedVariant
                        {
                            Label = $"FUSED{(shift ? "+shift" : "")} kpσ={kp:F1} netσ={ps:F0}+{gain:F1}/px",
                            Geometry = true, Prior = true, HingeShift = shift,
                            KpSigmaInputPx = kp, PriorSigmaDeg = ps, PriorGapGainDeg = gain,
                            PriorWeakPeakDeg = 10f,
                        });

        var stats = new VariantStats[variants.Count];
        for (int v = 0; v < stats.Length; v++) stats[v] = new VariantStats();

        float lo = physicalRangeDeg.x, hi = physicalRangeDeg.y;

        foreach (var f in frames)
        {
            if (!f.HasDetection) continue;
            float cond = TipPxPerDegree(f, scale, f.BasePos, f.BaseRot);
            float elev = ComputeView(f, scale).ElevationDeg;

            for (int vi = 0; vi < variants.Count; vi++)
            {
                stats[vi].Frames++;
                float e = EvalVariant(f, scale, variants[vi], f.BasePos, f.BaseRot, lo, hi);
                if (float.IsNaN(e)) continue;
                stats[vi].Err.Add(Mathf.Abs(e));
                stats[vi].Signed.Add(e);
                stats[vi].Cond.Add(cond);
                stats[vi].Elev.Add(elev);
                stats[vi].Hand.Add(f.HandDistForearmM);
            }
        }

        int bestIdx = -1; float bestMae = float.MaxValue;
        for (int vi = 0; vi < variants.Count; vi++)
        {
            var s = stats[vi];
            if (s.Err.Count == 0) { sb.AppendLine($"  {variants[vi].Label,-44} no output"); continue; }
            int o15 = 0, o30 = 0;
            foreach (float x in s.Err) { if (x > 15f) o15++; if (x > 30f) o30++; }
            var sorted = new List<float>(s.Err); sorted.Sort();
            float p95 = sorted[Mathf.RoundToInt(0.95f * (sorted.Count - 1))];
            sb.AppendLine($"  {variants[vi].Label,-44} cover {100f * s.Err.Count / Mathf.Max(1, s.Frames),5:F1}%  "
                + $"MAE {Mean(s.Err),6:F2}°  med {sorted[sorted.Count / 2],5:F2}°  p95 {p95,6:F2}°  "
                + $">15° {100f * o15 / s.Err.Count,4:F1}%  >30° {100f * o30 / s.Err.Count,4:F2}%");
            if (variants[vi].Label.StartsWith("FUSED") && s.Err.Count == s.Frames && Mean(s.Err) < bestMae)
            { bestMae = Mean(s.Err); bestIdx = vi; }
        }
        sb.AppendLine();

        var sensVariants = new List<FusedVariant> { variants[2], variants[3], variants[4] };
        if (bestIdx >= 0)
        {
            sensVariants.Add(variants[bestIdx]);
            if (!variants[bestIdx].HingeShift)
            {
                var shifted = variants[bestIdx];
                shifted.HingeShift = true;
                shifted.Label = shifted.Label.Replace("FUSED ", "FUSED+shift ");
                sensVariants.Add(shifted);
            }
        }
        RunRegistrationSensitivity(frames, scale, sensVariants, sb);

        void Breakdown(int vi)
        {
            if (vi < 0) return;
            var s = stats[vi];
            sb.AppendLine($"  breakdown — {variants[vi].Label}:");
            BinTable(sb, "by tip motion per degree at truth (geometry strength):", s.Cond, s.Signed,
                new[] { 0f, 1f, 2f, 4f, 8f, 1000f }, "px");
            BinTable(sb, "by camera elevation:", s.Elev, s.Signed,
                new[] { -90f, 15f, 30f, 45f, 90.01f }, "°");
            if (s.Hand.Exists(x => x >= 0f))
                BinTable(sb, "by hand-to-forearm distance (-1 = no tracked hand):", s.Hand, s.Signed,
                    new[] { -1.01f, 0f, 0.03f, 0.06f, 0.12f, 10f }, "m");
        }
        Breakdown(1);          // network alone
        Breakdown(3);          // geometry alone
        Breakdown(bestIdx);    // best full-coverage fused
        sb.AppendLine("  NOTE: v003 is the August 2026 baseline's own fine-tune session — absolute numbers are optimistic;");
        sb.AppendLine("        the comparison between variants is on identical detections.");
        sb.AppendLine();
    }

    private static List<float> DropNaN(List<float> v)
    {
        var o = new List<float>(v.Count);
        foreach (float x in v) if (!float.IsNaN(x)) o.Add(x);
        return o;
    }

    private static List<float> DropNaNPairs(List<float> a, List<float> b, out List<float> bOut)
    {
        var aOut = new List<float>(a.Count);
        bOut = new List<float>(b.Count);
        for (int i = 0; i < a.Count; i++)
        {
            if (float.IsNaN(a[i]) || float.IsNaN(b[i])) continue;
            aOut.Add(a[i]); bOut.Add(b[i]);
        }
        return aOut;
    }

    private static string Range(List<float> v, string unit = "°")
    {
        var s = DropNaN(v);
        if (s.Count == 0) return "n/a";
        s.Sort();
        float p5 = s[Mathf.RoundToInt(0.05f * (s.Count - 1))];
        float p95 = s[Mathf.RoundToInt(0.95f * (s.Count - 1))];
        return $"p5–p95 {p5:F1}…{p95:F1}{unit}";
    }

    /// <summary>Crop + detection tallies. Kept apart from the loop so the loop reads as
    /// the pipeline it is replaying.</summary>
    private class DetectionStats
    {
        private int _arc, _behind, _offscreen, _fallback, _exactMatch, _cropCompared;
        private float _sumCenterOff, _maxCenterOff;
        private int _gtInside, _gtChecked;
        private float _sumMargin, _minMargin = float.MaxValue;
        private int _clipTip, _clipMid, _clipHinge;
        private int _clipWithOffImageKp, _clipAllInImage;

        private int _detFrames;
        private readonly List<float> _tip = new List<float>();
        private readonly List<float> _mid = new List<float>();
        private readonly List<float> _hinge = new List<float>();
        private int _tipSeen, _midSeen, _hingeSeen, _collinear, _threePeaks;
        private int _hingeMissClipped, _hingeMissInside, _hingeFoundClipped;
        private readonly List<float> _angleErr = new List<float>();
        private readonly List<float> _kpDis = new List<float>();
        private readonly List<float> _meanInputPx = new List<float>();

        public void Record(Frame f, in ArcCropSolver.Result arc)
        {
            switch (arc.Status)
            {
                case ArcCropSolver.Status.Arc: _arc++; break;
                case ArcCropSolver.Status.BehindCamera: _behind++; break;
                case ArcCropSolver.Status.BboxOffscreen: _offscreen++; break;
            }
            if (f.CropWasFallback) _fallback++;

            if (f.RecordedCrop.width > 0 && arc.Ok)
            {
                _cropCompared++;
                if (arc.Rect.Equals(f.RecordedCrop)) _exactMatch++;
                float d = Vector2.Distance(arc.Rect.center, f.RecordedCrop.center);
                _sumCenterOff += d;
                _maxCenterOff = Mathf.Max(_maxCenterOff, d);
            }

            // Does the crop the model is fed actually contain the arm? A crop that
            // clips a keypoint makes that keypoint undetectable no matter how good
            // the network is — a failure that per-keypoint pixel error cannot show,
            // because a clipped keypoint simply stops being scored.
            _gtChecked++;
            float mTip = Margin(f.GtTip, f.Crop);
            float mMid = Margin(f.GtMid, f.Crop);
            float mHinge = Margin(f.GtHinge, f.Crop);
            if (mTip < 0f) _clipTip++;
            if (mMid < 0f) _clipMid++;
            if (mHinge < 0f) _clipHinge++;
            f.GtHingeClipped = mHinge < 0f;
            float margin = Mathf.Min(mTip, Mathf.Min(mMid, mHinge));

            // A clipped keypoint has two causes that call for opposite responses, and
            // the clip rate alone conflates them: the keypoint was outside the CAMERA
            // IMAGE, in which case no crop policy could have kept it and the operator
            // simply was not looking at the whole arm; or it was in the image and the
            // crop cut it out anyway, which is the policy's own loss.
            if (margin < 0f)
            {
                bool anyOffImage =
                    !InImage(f.GtTip, f.Width, f.Height) ||
                    !InImage(f.GtMid, f.Width, f.Height) ||
                    !InImage(f.GtHinge, f.Width, f.Height);
                if (anyOffImage) _clipWithOffImageKp++;
                else _clipAllInImage++;
            }
            f.GtCropMarginPx = margin;
            f.GtInsideCrop = margin >= 0f;
            if (f.GtInsideCrop) _gtInside++;
            _sumMargin += margin;
            _minMargin = Mathf.Min(_minMargin, margin);
        }

        private static bool InImage(Vector2 p, int w, int h)
            => p.x >= 0f && p.x < w && p.y >= 0f && p.y < h;

        /// <summary>Signed distance from a keypoint to the crop border: positive inside,
        /// negative when the crop clipped it.</summary>
        private static float Margin(Vector2 p, RectInt r)
        {
            return Mathf.Min(
                Mathf.Min(p.x - r.xMin, r.xMax - p.x),
                Mathf.Min(p.y - r.yMin, r.yMax - p.y));
        }

        public void RecordDetection(Frame f)
        {
            _detFrames++;
            var d = f.Detection;
            if (d.TipValid)   { _tipSeen++;   _tip.Add(f.TipErrPx); }
            if (d.MidValid)   { _midSeen++;   _mid.Add(f.MidErrPx); }
            if (d.HingeValid) { _hingeSeen++; _hinge.Add(f.HingeErrPx); }

            // A missing hinge peak has two very different causes, and the detection rate
            // alone cannot tell them apart: the network failed to find a hinge that was
            // in the picture, or the crop never showed it one.
            if (!d.HingeValid && f.GtHingeClipped) _hingeMissClipped++;
            if (!d.HingeValid && !f.GtHingeClipped) _hingeMissInside++;
            if (d.HingeValid && f.GtHingeClipped) _hingeFoundClipped++;

            // The same quantity ForearmDetectorSelfTest reports: per-frame mean over the
            // detected keypoints, in MODEL-INPUT pixels. Carried so a Recorded-crop run is
            // directly comparable to that harness's established number — if the two
            // disagree, this replay's image path is wrong and nothing else it says counts.
            float sum = 0f;
            int n = 0;
            float toInput = f.Crop.width > 0 ? (float)ModelInputSize / f.Crop.width : 0f;
            if (d.TipValid)   { sum += f.TipErrPx * toInput;   n++; }
            if (d.MidValid)   { sum += f.MidErrPx * toInput;   n++; }
            if (d.HingeValid) { sum += f.HingeErrPx * toInput; n++; }
            if (n > 0) _meanInputPx.Add(sum / n);
            if ((d.Trust & FrameTrust.Collinear) != 0) _collinear++;
            if (d.TipValid && d.MidValid && d.HingeValid) _threePeaks++;
            if (d.ModelAngleValid) _angleErr.Add(Mathf.Abs(d.ModelAngleDeg - f.GtAngleDeg));
            if (!float.IsNaN(d.AngleKeypointDisagreementPx)) _kpDis.Add(d.AngleKeypointDisagreementPx);
        }

        public void Report(StringBuilder sb, string modelPath, bool hasAngle, bool hasKpNorm,
            bool recordedCrops)
        {
            sb.AppendLine("── B. arc crop ──────────────────────────────────────");
            int total = _arc + _behind + _offscreen;
            sb.AppendLine($"  status      : arc {Pct(_arc, total)}, behind-camera {Pct(_behind, total)}, "
                + $"bbox-offscreen {Pct(_offscreen, total)}");
            sb.AppendLine($"  fed to model: {(recordedCrops ? "RECORDED rects (parity control)" : "the arc crop above")}"
                + $", fallback on {Pct(_fallback, total)}");
            if (_cropCompared > 0)
                sb.AppendLine($"  vs recorded : {_exactMatch}/{_cropCompared} exact, "
                    + $"center off mean {_sumCenterOff / _cropCompared:F1} px, max {_maxCenterOff:F0} px");
            if (_gtChecked > 0)
            {
                sb.AppendLine($"  contains arm: {Pct(_gtInside, _gtChecked)} of crops hold all 3 keypoints; "
                    + $"margin mean {_sumMargin / _gtChecked:F0} px, worst {_minMargin:F0} px");
                sb.AppendLine($"  clipped out : tip {Pct(_clipTip, _gtChecked)}, "
                    + $"mid {Pct(_clipMid, _gtChecked)}, hinge {Pct(_clipHinge, _gtChecked)}");
                sb.AppendLine($"     of which : {_clipWithOffImageKp} had a keypoint off the CAMERA IMAGE "
                    + "(uncroppable — the arm was not fully in view),");
                sb.AppendLine($"                {Pct(_clipAllInImage, _gtChecked)} were fully in image "
                    + "and the crop cut one out anyway — the policy's own loss.");
            }
            sb.AppendLine("  NOTE: the full-view-scan and recovery-tile branches are NOT replayed —");
            sb.AppendLine("        they key off live detection-miss counters. Arc + its fallback only.");
            sb.AppendLine();

            sb.AppendLine("── C. detection ─────────────────────────────────────");
            sb.AppendLine($"  model : {modelPath}");
            sb.AppendLine($"  heads : heatmaps{(hasAngle ? " + angle_degrees" : " (NO angle head)")}"
                + $"{(hasKpNorm ? " + keypoints_norm" : " (no keypoints_norm)")}");
            sb.AppendLine($"  frames: {_detFrames}");
            sb.AppendLine($"  tip   : found {Pct(_tipSeen, _detFrames)}  err {Summarise(_tip)}");
            sb.AppendLine($"  mid   : found {Pct(_midSeen, _detFrames)}  err {Summarise(_mid)}");
            sb.AppendLine($"  hinge : found {Pct(_hingeSeen, _detFrames)}  err {Summarise(_hinge)}");
            sb.AppendLine($"  all 3 : {Pct(_threePeaks, _detFrames)}   collinear {Pct(_collinear, _detFrames)}");
            sb.AppendLine($"  hinge miss cause: crop clipped it {_hingeMissClipped}, "
                + $"in frame but not found {_hingeMissInside}"
                + $" (found anyway while clipped: {_hingeFoundClipped})");
            if (_meanInputPx.Count > 0)
                sb.AppendLine($"  model-input px (comparable to ForearmDetectorSelfTest): {Summarise(_meanInputPx)}");
            if (_angleErr.Count > 0)
                sb.AppendLine($"  angle : |err| vs BLE {Summarise(_angleErr, "°")}  "
                    + $">30° on {Pct(CountAbove(_angleErr, 30f), _angleErr.Count)}");
            if (_kpDis.Count > 0)
                sb.AppendLine($"  kpDis : {Summarise(_kpDis)}");
            sb.AppendLine("  (pixel errors are FULL-FRAME px, so they scale with crop size —");
            sb.AppendLine("   a 960 px crop is 5.0 full-frame px per model-input px.)");
            sb.AppendLine();
        }

        private static int CountAbove(List<float> v, float t)
        {
            int n = 0;
            foreach (float x in v) if (x > t) n++;
            return n;
        }
    }

    // ── Stage D+E: estimator and filter ─────────────────────────

    /// <summary>One visual-hinge smoothing setting. Null = take it from the scene.</summary>
    private struct SmoothingOverride
    {
        public bool Enabled;
        public float MinCutoffHz, Beta, DCutoffHz;
        public string Label => Enabled ? $"1€ min={MinCutoffHz:F2}Hz β={Beta:F3}" : "off";
    }

    private EstimatorStats RunEstimatorPass(List<Frame> frames, Vector3 scale, bool preferDirect,
        StringBuilder sb, SmoothingOverride? smoothing = null, bool fused = false)
    {
        string label = fused ? "FUSED (runtime HingeAngleEstimator)"
            : preferDirect ? "direct model angle" : "legacy reprojection geometry";
        sb.AppendLine($"── D. estimator — {label} ──────────────");

        var go = new GameObject("~GeometryReplayEstimator")
        {
            hideFlags = HideFlags.HideAndDontSave
        };
        var est = go.AddComponent<HingeAngleEstimator>();

        // The clock is the capture timeline, so the ray age window and the recent-pivot
        // window span the same wall time they did on device.
        float clockNow = frames[0].Timestamp;
        est.ConfigureForReplay(
            frames[0].PivotLocal, frames[0].AxisLocal, frames[0].TipLocal, scale,
            geometry: null,
            // Deliberately null. With a controller attached the estimator would remap
            // geometry→model degrees by its angleMultiplier/angleOffset, but this rig's
            // FK reproduces the labels using the label angle DIRECTLY (stage A), so for
            // this capture the two conventions are the same and the identity map is the
            // correct one. A controller carrying editor-default calibration would inject
            // a mapping the capture never had.
            telemetry: null,
            physicalRangeDeg.x, physicalRangeDeg.y,
            () => clockNow);
        est.SetReplayAnglePath(preferDirect, allowLegacyFallback: !preferDirect);
        est.SetReplayFusedAngle(fused);
        if (preferDirect && _sessionVisionCalibration != null)
            est.SetReplayVisionCalibration(_sessionVisionCalibration);
        else
            est.SetReplayVisionCalibration(1f, 0f);

        var ekf = new ErrorStateEKF { Clock = () => clockNow };
        var fusion = ReadFusionParams();
        if (preferDirect && _sessionVisionCalibration != null)
        {
            fusion.VisualHingeNoiseStd = _sessionVisionCalibration.noise_std_deg;
            fusion.VisionLatencyOffsetSec = _sessionVisionCalibration.latency_offset_sec;
            fusion.Origin += " + session vision_calibration";
        }
        if (smoothing.HasValue)
        {
            var s = smoothing.Value;
            fusion.SmoothVisualHinge = s.Enabled;
            fusion.SmoothMinCutoffHz = s.MinCutoffHz;
            fusion.SmoothBeta = s.Beta;
            fusion.SmoothDCutoffHz = s.DCutoffHz;
            fusion.Origin += $" + sweep({s.Label})";
        }
        ekf.VisualHingePrefilter = fusion.SmoothVisualHinge
            ? new OneEuroFilter(fusion.SmoothMinCutoffHz, fusion.SmoothBeta, fusion.SmoothDCutoffHz)
            : null;

        float emitAngle = float.NaN, emitConf = 0f;
        bool emitted = false;
        Action<float, float, float> onEmit = (a, c, t) => { emitAngle = a; emitConf = c; emitted = true; };
        est.OnHingeAngleEstimated += onEmit;

        var acc = new EstimatorStats(preferDirect);
        Vector3 basePos = frames[0].BasePos;
        Quaternion baseRot = frames[0].BaseRot;
        float prevT = frames[0].Timestamp;

        try
        {
            for (int i = 0; i < frames.Count; i++)
            {
                Frame f = frames[i];
                if (!f.HasDetection) continue;

                clockNow = f.Timestamp;
                if (basePoseSource == BasePoseSource.PerFrame)
                {
                    basePos = f.BasePos;
                    baseRot = f.BaseRot;
                }

                emitted = false;
                emitAngle = float.NaN;
                emitConf = 0f;

                est.SetBasePose(basePos, baseRot, poseTrusted: true);
                if (fused)
                {
                    Frame ff = f; Vector3 fbp = basePos; Quaternion fbr = baseRot;
                    est.SetReplayForwardKinematics((float th, out Vector3 t, out Vector3 m, out Vector3 h) =>
                        GroundTruthWorld(ff, scale, fbp, fbr, th, out t, out m, out h));
                }
                est.SubmitDetection(f.Detection);

                // ── EKF, mapped the way KalmanPoseFusion maps it ──
                // Its OnHingeAngleEstimated is private and entangled with BLE
                // authority and focus handling, so the ~6 lines of measurement mapping
                // are reproduced here — with the parameters READ OFF the scene
                // component rather than hardcoded. The filter itself is the real one.
                float dt = Mathf.Clamp(f.Timestamp - prevT, 0.0001f, 1f);
                prevT = f.Timestamp;
                if (!ekf.IsInitialised)
                {
                    // Device seeds hinge at 0 on a cold start, not at the first
                    // measurement — seeding from the measurement would hide exactly the
                    // convergence behaviour this is here to observe.
                    ekf.Initialize(basePos, baseRot, 0f,
                        fusion.InitPosStd, fusion.InitRotStdDeg,
                        fusion.InitHingeStdDeg, fusion.InitHingeRateStd);
                }
                ekf.Predict(dt, fusion.SigmaPosWalk, fusion.SigmaRotWalkDeg, fusion.SigmaHingeAccelDeg);
                // What the avatar showed just before this measurement landed: the
                // extrapolated state. Its error is where prediction overshoot shows.
                float predictedHinge = ekf.IsInitialised ? ekf.HingeAngle : float.NaN;

                bool usable = emitted && emitConf >= fusion.MinVisualHingeConfidence
                    && !float.IsNaN(emitAngle) && !float.IsInfinity(emitAngle);
                bool updated = false, rejected = false;
                if (usable)
                {
                    float noiseScale = 1f + (1f - Mathf.Max(emitConf, 0.1f))
                        * (fusion.VisualNoiseMaxMultiplier - 1f);
                    float sigma = fusion.VisualHingeNoiseStd * noiseScale;
                    // Replay applies at capture time; preserve the runtime subtraction
                    // semantics for a negative fitted offset while flooring at zero.
                    float latency = Mathf.Max(0f, -fusion.VisionLatencyOffsetSec);
                    updated = ekf.UpdateVisualHinge(emitAngle, sigma, latency);
                    rejected = !updated;
                }

                acc.Record(f, est, emitted, emitAngle, emitConf, usable, updated, rejected,
                    ekf, scale, basePos, baseRot, predictedHinge);
            }
        }
        finally
        {
            est.OnHingeAngleEstimated -= onEmit;
            DestroyImmediate(go);
        }

        acc.Report(sb, fusion);
        sb.AppendLine();
        return acc;
    }

    /// <summary>
    /// Stage F. Re-runs the direct pass over a grid of One-Euro settings. The pick
    /// minimises still-arm jitter subject to no worse overall MAE and at most
    /// <see cref="SweepMaxMovingMaeCostDeg"/> extra error while moving (i.e. lag),
    /// because tracking speed matters more here than perfect stillness.
    /// </summary>
    private const float SweepMaxMovingMaeCostDeg = 1.0f;

    private void RunSmoothingSweep(List<Frame> frames, Vector3 scale, StringBuilder sb)
    {
        sb.AppendLine("── F. hinge smoothing sweep (direct path, vs BLE) ──────────────");
        var configs = new List<SmoothingOverride> { new SmoothingOverride { Enabled = false } };
        foreach (float minCut in new[] { 0.3f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f })
            foreach (float beta in new[] { 0.005f, 0.01f, 0.02f, 0.05f, 0.1f })
                configs.Add(new SmoothingOverride
                {
                    Enabled = true, MinCutoffHz = minCut, Beta = beta, DCutoffHz = 1f,
                });

        EstimatorStats baseline = null;
        SmoothingOverride bestCfg = configs[0];
        EstimatorStats best = null;
        var scratch = new StringBuilder();
        foreach (var cfg in configs)
        {
            scratch.Clear();
            var stats = RunEstimatorPass(frames, scale, preferDirect: true, scratch, cfg);
            sb.AppendLine($"  {cfg.Label,-26} {stats.SmoothnessLine()}");
            if (baseline == null) { baseline = stats; best = stats; continue; }

            bool admissible = stats.FilteredMae <= baseline.FilteredMae + 0.05f
                && stats.MovingMae <= baseline.MovingMae + SweepMaxMovingMaeCostDeg;
            if (admissible && stats.StillJitter < best.StillJitter)
            {
                best = stats;
                bestCfg = cfg;
            }
        }
        sb.AppendLine($"  PICK: {bestCfg.Label} — still jitter {baseline.StillJitter:F2}° → {best.StillJitter:F2}°, " +
            $"MAE {baseline.FilteredMae:F2}° → {best.FilteredMae:F2}°, " +
            $"moving MAE {baseline.MovingMae:F2}° → {best.MovingMae:F2}° " +
            $"(rule: min still jitter, MAE not worse, moving MAE ≤ +{SweepMaxMovingMaeCostDeg:F1}°)");
        sb.AppendLine();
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

    /// <summary>Read the filter's tuning off the scene's KalmanPoseFusion so the replay
    /// cannot silently diverge from the shipped configuration. Falls back to the
    /// component's own serialized defaults when the scene has no fusion component.</summary>
    private FusionParams ReadFusionParams()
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

        var fusion = UnityEngine.Object.FindFirstObjectByType<KalmanPoseFusion>();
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

    /// <summary>Per-pass tallies for the estimator and the filter.</summary>
    private class EstimatorStats
    {
        private readonly bool _direct;
        public EstimatorStats(bool direct) { _direct = direct; }

        private int _frames, _emitted, _accepted;
        private readonly List<float> _err = new List<float>();
        private readonly List<float> _conf = new List<float>();
        private readonly Dictionary<HingeAngleEstimator.RejectReason, int> _rejects
            = new Dictionary<HingeAngleEstimator.RejectReason, int>();
        private readonly Dictionary<HingeAngleEstimator.PivotSource, int> _pivots
            = new Dictionary<HingeAngleEstimator.PivotSource, int>();

        private int _triReadyFrames, _firstTriFrame = -1;
        private float _firstTriSeconds;
        private readonly List<float> _triQuality = new List<float>();
        private readonly List<float> _pivotErr = new List<float>();
        private readonly List<float> _anchorDelta = new List<float>();
        private int _maxRays, _maxStreak;
        private float _maxBaseline;
        private float _t0 = float.NaN;

        private int _ekfUpdates, _ekfRejects, _ekfGated;
        private readonly List<float> _ekfErr = new List<float>();
        private float _lastHingeVar;

        // ── Smoothness vs lag (filter output against BLE truth) ──
        // jitter = RMS of the frame-to-frame change in signed error. Real motion cancels
        // (it is in the truth too), so this isolates wobble. "Still" frames are where
        // the truth moves < StillRateDegPerSec — the device's still-image case; "moving"
        // frames (> MovingRateDegPerSec) are where smoothing would show up as lag.
        private const float StillRateDegPerSec = 5f, MovingRateDegPerSec = 40f, MaxPairGapSec = 0.25f;
        private readonly List<float> _dErr = new List<float>();
        private readonly List<float> _stillDErr = new List<float>();
        private readonly List<float> _stillErr = new List<float>();
        private readonly List<float> _movingErr = new List<float>();
        private readonly List<float> _predErr = new List<float>();
        private float _prevErr = float.NaN, _prevGt, _prevT;

        public float FilteredMae => _ekfErr.Count > 0 ? Mean(_ekfErr) : float.NaN;
        public float Jitter => Rms(_dErr);
        public float StillJitter => Rms(_stillDErr);
        public float StillMae => _stillErr.Count > 0 ? Mean(_stillErr) : float.NaN;
        public float MovingMae => _movingErr.Count > 0 ? Mean(_movingErr) : float.NaN;
        public float PredictedMae => _predErr.Count > 0 ? Mean(_predErr) : float.NaN;

        private static float Rms(List<float> v)
        {
            if (v.Count == 0) return float.NaN;
            double s = 0;
            foreach (float x in v) s += x * x;
            return (float)Math.Sqrt(s / v.Count);
        }

        public void Record(Frame f, HingeAngleEstimator est, bool emitted, float angle,
            float conf, bool usable, bool updated, bool rejected, ErrorStateEKF ekf,
            Vector3 scale, Vector3 basePos, Quaternion baseRot, float predictedHinge)
        {
            if (float.IsNaN(_t0)) _t0 = f.Timestamp;
            _frames++;
            if (emitted) _emitted++;

            var reason = est.LastRejectReason;
            var pivot = est.LastPivotSource;
            _pivots[pivot] = _pivots.TryGetValue(pivot, out int pc) ? pc + 1 : 1;

            if (conf > 0f)
            {
                _accepted++;
                _err.Add(Mathf.Abs(angle - f.GtAngleDeg));
                _conf.Add(conf);
            }
            else
            {
                _rejects[reason] = _rejects.TryGetValue(reason, out int rc) ? rc + 1 : 1;
            }

            // ── triangulator ────────────────────────────────────
            _maxRays = Mathf.Max(_maxRays, est.ReplayRayCount);
            _maxStreak = Mathf.Max(_maxStreak, est.ReplayHingeRayStreak);
            _maxBaseline = Mathf.Max(_maxBaseline, est.ReplayRayBaseline);
            if (est.IsTriangulationReady)
            {
                _triReadyFrames++;
                _triQuality.Add(est.TriangulationQuality);
                if (_firstTriFrame < 0)
                {
                    _firstTriFrame = _frames;
                    _firstTriSeconds = f.Timestamp - _t0;
                }
                // The pivot the vision path solved, against the pivot the capture's own
                // geometry says is there. Not an independent truth — but it IS the frame
                // every downstream metric consumer uses, so a divergence here is real.
                Vector3 truthPivot = basePos + baseRot * Vector3.Scale(f.PivotLocal, scale);
                _pivotErr.Add(Vector3.Distance(est.ReplayTriangulatedPivot, truthPivot));
            }
            if (est.LastAnchorPivotDivergenceM > 0f)
                _anchorDelta.Add(est.LastAnchorPivotDivergenceM);

            // ── filter ──────────────────────────────────────────
            if (emitted && !usable) _ekfGated++;
            if (updated) _ekfUpdates++;
            if (rejected) _ekfRejects++;
            if (ekf.IsInitialised)
            {
                _ekfErr.Add(Mathf.Abs(ekf.HingeAngle - f.GtAngleDeg));
                _lastHingeVar = ekf.GetCovariance(6, 6);

                if (!float.IsNaN(predictedHinge))
                    _predErr.Add(Mathf.Abs(predictedHinge - f.GtAngleDeg));

                float err = ekf.HingeAngle - f.GtAngleDeg;
                float gap = f.Timestamp - _prevT;
                if (!float.IsNaN(_prevErr) && gap > 0f && gap <= MaxPairGapSec)
                {
                    float dErr = err - _prevErr;
                    float gtRate = Mathf.Abs(f.GtAngleDeg - _prevGt) / gap;
                    _dErr.Add(dErr);
                    if (gtRate < StillRateDegPerSec)
                    {
                        _stillDErr.Add(dErr);
                        _stillErr.Add(Mathf.Abs(err));
                    }
                    else if (gtRate > MovingRateDegPerSec)
                    {
                        _movingErr.Add(Mathf.Abs(err));
                    }
                }
                _prevErr = err;
                _prevGt = f.GtAngleDeg;
                _prevT = f.Timestamp;
            }
        }

        public string SmoothnessLine() =>
            $"MAE {FilteredMae,5:F2}°  jitter {Jitter,5:F2}°  still: MAE {StillMae,5:F2}° jitter {StillJitter,5:F2}° (n={_stillDErr.Count})  " +
            $"moving: MAE {MovingMae,5:F2}° (n={_movingErr.Count})  predicted MAE {PredictedMae,5:F2}°";

        public void Report(StringBuilder sb, FusionParams fusion)
        {
            sb.AppendLine($"  frames {_frames}, emitted {_emitted}, "
                + $"accepted (conf>0) {Pct(_accepted, _frames)}");
            if (_err.Count > 0)
                sb.AppendLine($"  |angle − BLE| : {Summarise(_err, "°")}  "
                    + $">30° on {Pct(CountAbove(_err, 30f), _err.Count)}");
            if (_conf.Count > 0)
                sb.AppendLine($"  confidence    : {Summarise(_conf, "")}");

            if (_rejects.Count > 0)
            {
                sb.AppendLine("  rejections    :");
                foreach (var kv in SortedDesc(_rejects))
                    sb.AppendLine($"      {kv.Key,-26} {Pct(kv.Value, _frames)}");
            }
            sb.AppendLine("  pivot source  : " + string.Join(", ",
                Describe(_pivots, _frames)));

            if (_direct)
            {
                sb.AppendLine("  triangulator  : never runs on this path — OnForearmDetected returns");
                sb.AppendLine("                  at the direct-angle branch, ABOVE the hinge-ray code.");
            }
            else
            {
                sb.AppendLine($"  triangulator  : ready on {Pct(_triReadyFrames, _frames)}"
                    + (_firstTriFrame > 0
                        ? $", first at frame {_firstTriFrame} (t+{_firstTriSeconds:F1}s)"
                        : ", NEVER converged"));
                sb.AppendLine($"                  rays max {_maxRays}, baseline max {_maxBaseline:F3} m, "
                    + $"streak max {_maxStreak}");
                if (_triQuality.Count > 0)
                    sb.AppendLine($"                  residual q {Summarise(_triQuality, " m")}");
                if (_pivotErr.Count > 0)
                    sb.AppendLine($"                  pivot vs label geometry {Summarise(_pivotErr, " m")}");
                if (_anchorDelta.Count > 0)
                    sb.AppendLine($"  anchorDelta   : {Summarise(_anchorDelta, " m")}");
            }

            sb.AppendLine($"  EKF ({fusion.Origin}): updates {_ekfUpdates}, "
                + $"NIS rejects {_ekfRejects}, gated below conf {fusion.MinVisualHingeConfidence:F2} {_ekfGated}");
            if (_ekfErr.Count > 0)
                sb.AppendLine($"  |EKF − BLE|   : {Summarise(_ekfErr, "°")}   "
                    + $"final σ_hinge {Mathf.Sqrt(Mathf.Max(_lastHingeVar, 0f)):F1}°");
            if (_err.Count > 0 && _ekfErr.Count > 0)
            {
                float raw = Mean(_err), filt = Mean(_ekfErr);
                sb.AppendLine($"  filter effect : {raw:F2}° raw → {filt:F2}° filtered "
                    + $"({(filt <= raw ? "-" : "+")}{Mathf.Abs(raw - filt):F2}°)");
            }
            if (_ekfErr.Count > 0)
                sb.AppendLine($"  smoothness    : {SmoothnessLine()}");
        }

        private static int CountAbove(List<float> v, float t)
        {
            int n = 0;
            foreach (float x in v) if (x > t) n++;
            return n;
        }

        private static IEnumerable<KeyValuePair<TK, int>> SortedDesc<TK>(Dictionary<TK, int> d)
        {
            var list = new List<KeyValuePair<TK, int>>(d);
            list.Sort((a, b) => b.Value.CompareTo(a.Value));
            return list;
        }

        private static IEnumerable<string> Describe<TK>(Dictionary<TK, int> d, int total)
        {
            foreach (var kv in SortedDesc(d))
                yield return $"{kv.Key} {Pct(kv.Value, total)}";
        }
    }

    // ── Output helpers ──────────────────────────────────────────

    private static string Pct(int n, int total)
        => total > 0 ? $"{n} ({100f * n / total:F1}%)" : $"{n}";

    private static float Mean(List<float> v)
    {
        if (v.Count == 0) return float.NaN;
        float s = 0f;
        foreach (float x in v) s += x;
        return s / v.Count;
    }

    /// <summary>Mean / median / p95 / max. The median and p95 matter more than the mean
    /// here: these distributions are heavy-tailed by construction, and a mean alone has
    /// repeatedly hidden the blow-ups that actually break tracking.</summary>
    private static string Summarise(List<float> v, string unit = " px")
    {
        if (v.Count == 0) return "n/a";
        var s = new List<float>(v);
        s.Sort();
        float p95 = s[Mathf.Clamp(Mathf.RoundToInt(0.95f * (s.Count - 1)), 0, s.Count - 1)];
        return $"mean {Mean(v):F2}{unit}, med {s[s.Count / 2]:F2}, "
            + $"p95 {p95:F2}, max {s[s.Count - 1]:F2} (n={v.Count})";
    }

    private string WriteCsv(List<Frame> frames, string modelUsed, Vector3 scale)
    {
        try
        {
            string dir = Path.Combine(dataRoot, "qa");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir,
                $"geometry_replay_{DateTime.Now:yyyyMMdd_HHmmss}.csv");

            var sb = new StringBuilder();
            sb.AppendLine("# model=" + modelUsed + " crop=" + cropSource
                + " basePose=" + basePoseSource + " scale=" + scaleSource);
            sb.AppendLine("stem,t,gt_angle,crop_status,crop_x,crop_y,crop_side,fallback,"
                + "matched_recorded,gt_inside,gt_margin_px,tip_err,mid_err,hinge_err,"
                + "tip_conf,mid_conf,hinge_conf,model_angle,kp_dis,trust,"
                + "view_axis_obliquity,view_elevation,view_azimuth,view_distance,"
                + "min_raw_peak,graph_vs_local_px,graph_vs_global_px");
            var ci = CultureInfo.InvariantCulture;
            foreach (var f in frames)
            {
                var d = f.Detection;
                var v = ComputeView(f, scale);
                float minPeak = f.RawPeak != null
                    ? Mathf.Min(f.RawPeak[0], Mathf.Min(f.RawPeak[1], f.RawPeak[2])) : float.NaN;
                sb.AppendLine(string.Join(",",
                    f.Stem,
                    f.Timestamp.ToString("F3", ci),
                    f.GtAngleDeg.ToString("F2", ci),
                    f.CropStatus.ToString(),
                    f.Crop.x.ToString(ci), f.Crop.y.ToString(ci), f.Crop.width.ToString(ci),
                    f.CropWasFallback ? "1" : "0",
                    f.CropMatchedRecorded ? "1" : "0",
                    f.GtInsideCrop ? "1" : "0",
                    f.GtCropMarginPx.ToString("F1", ci),
                    Num(f.TipErrPx), Num(f.MidErrPx), Num(f.HingeErrPx),
                    f.HasDetection ? d.TipConfidence.ToString("F3", ci) : "",
                    f.HasDetection ? d.MidConfidence.ToString("F3", ci) : "",
                    f.HasDetection ? d.HingeConfidence.ToString("F3", ci) : "",
                    f.HasDetection && d.ModelAngleValid ? d.ModelAngleDeg.ToString("F2", ci) : "",
                    f.HasDetection ? Num(d.AngleKeypointDisagreementPx) : "",
                    f.HasDetection ? ((int)d.Trust).ToString(ci) : "",
                    Num(v.AxisObliquityDeg), Num(v.ElevationDeg), Num(v.AzimuthDeg),
                    v.DistanceM.ToString("F3", ci),
                    Num(minPeak),
                    Num(MaxKeypointShiftPx(f.KpGraph, f.KpLocal)),
                    Num(MaxKeypointShiftPx(f.KpGraph, f.KpGlobal))));
            }
            File.WriteAllText(path, sb.ToString());
            return $"per-frame CSV: {path}";
        }
        catch (Exception ex)
        {
            return $"CSV write failed: {ex.Message}";
        }
    }

    /// <summary>Drop the summary next to the CSV. A full-set run is minutes of blocking
    /// work and its conclusions should outlive the editor window that triggered it.</summary>
    private void WriteReport(string report)
    {
        try
        {
            string dir = Path.Combine(dataRoot, "qa");
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir,
                $"geometry_replay_{DateTime.Now:yyyyMMdd_HHmmss}.txt"), report);
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[GeometryReplay] report not written: {ex.Message}");
        }
    }

    private static string Num(float v)
        => float.IsNaN(v) ? "" : v.ToString("F2", CultureInfo.InvariantCulture);
}
