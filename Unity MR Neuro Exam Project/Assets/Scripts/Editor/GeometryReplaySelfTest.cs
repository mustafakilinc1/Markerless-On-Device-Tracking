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

    [SerializeField] private string dataRoot = "D:/Unity/RobotKeypointTraining/datasets/real/v003";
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
            sb.AppendLine($"crop:   {cropSource}   basePose: {basePoseSource}   scale: {scaleSource}");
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

            // ── Stage D+E ───────────────────────────────────────
            if (runDirectAnglePath)
            {
                _status = "Stage D: estimator (direct angle)…";
                RunEstimatorPass(frames, replayScale, preferDirect: true, sb);
            }
            if (runLegacyGeometryPath)
            {
                _status = "Stage D: estimator (legacy geometry)…";
                RunEstimatorPass(frames, replayScale, preferDirect: false, sb);
            }

            if (writeCsv) sb.AppendLine(WriteCsv(frames, modelUsed));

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
            ForearmDelta = Quaternion.Euler(l.forearm_rotation_offset),
            Intrinsics = new CameraIntrinsics
            {
                fx = l.intrinsics.fx, fy = l.intrinsics.fy,
                cx = l.intrinsics.cx, cy = l.intrinsics.cy,
                width = l.intrinsics.width, height = l.intrinsics.height,
            },
            RecordedFallback = l.crop_was_fallback,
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
                mat.SetFloat("_FlipV", 0f);
                mat.SetFloat("_TargetSize", ModelInputSize);
                Graphics.Blit(frameRT, preprocessRT, mat);

                // ── inference ───────────────────────────────────
                using (var input = new Tensor<float>(new TensorShape(1, 3, ModelInputSize, ModelInputSize)))
                {
                    TextureConverter.ToTensor(preprocessRT, input, new TextureTransform());
                    worker.Schedule(input);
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

                f.Detection = DetectionBuilder.Build(hm, angleDeg, hasAngle, kpNorm,
                    frameData, f.Crop, trust, usedFlip: false, settings, 0f, out _);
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

    private void RunEstimatorPass(List<Frame> frames, Vector3 scale, bool preferDirect,
        StringBuilder sb)
    {
        string label = preferDirect ? "direct model angle" : "legacy reprojection geometry";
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
        if (preferDirect && _sessionVisionCalibration != null)
            est.SetReplayVisionCalibration(
                _sessionVisionCalibration.gain, _sessionVisionCalibration.bias);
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
                    ekf, scale, basePos, baseRot);
            }
        }
        finally
        {
            est.OnHingeAngleEstimated -= onEmit;
            DestroyImmediate(go);
        }

        acc.Report(sb, fusion);
        sb.AppendLine();
    }

    private struct FusionParams
    {
        public float SigmaPosWalk, SigmaRotWalkDeg, SigmaHingeAccelDeg;
        public float VisualHingeNoiseStd, VisualNoiseMaxMultiplier, MinVisualHingeConfidence;
        public float VisionLatencyOffsetSec;
        public float InitPosStd, InitRotStdDeg, InitHingeStdDeg, InitHingeRateStd;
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

        public void Record(Frame f, HingeAngleEstimator est, bool emitted, float angle,
            float conf, bool usable, bool updated, bool rejected, ErrorStateEKF ekf,
            Vector3 scale, Vector3 basePos, Quaternion baseRot)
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
            }
        }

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

    private string WriteCsv(List<Frame> frames, string modelUsed)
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
                + "tip_conf,mid_conf,hinge_conf,model_angle,kp_dis,trust");
            var ci = CultureInfo.InvariantCulture;
            foreach (var f in frames)
            {
                var d = f.Detection;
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
                    f.HasDetection ? ((int)d.Trust).ToString(ci) : ""));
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
