// ──────────────────────────────────────────────────────────────
// SyntheticKeypointDataGeneratorWindow.cs
// Editor window UI for the data generator.
// Window > MR Trainer > Generate Keypoint Dataset
// ──────────────────────────────────────────────────────────────

#if UNITY_EDITOR

using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

[FilePath("ProjectSettings/SyntheticKeypointDataGeneratorDefaults.asset", FilePathAttribute.Location.ProjectFolder)]
internal sealed class SyntheticKeypointDataGeneratorDefaults :
    ScriptableSingleton<SyntheticKeypointDataGeneratorDefaults>
{
    [SerializeField] private int schemaVersion = 1;
    [SerializeField, TextArea] private string serializedSettings = "";

    public bool HasSavedDefaults => schemaVersion == 1 && !string.IsNullOrEmpty(serializedSettings);

    public void SaveFrom(SyntheticKeypointDataGenerator generator)
    {
        schemaVersion = 1;
        serializedSettings = JsonUtility.ToJson(generator, true);
        Save(true);
    }

    public bool TryApplyTo(SyntheticKeypointDataGenerator generator)
    {
        if (!HasSavedDefaults || generator == null)
            return false;

        SyntheticKeypointDataGeneratorWindow.ApplySerializedDefaults(
            generator, serializedSettings);
        return true;
    }
}

public class SyntheticKeypointDataGeneratorWindow : EditorWindow
{
    private SyntheticKeypointDataGenerator _generator;

    // Serialized settings
    private SerializedObject _serializedGenerator;
    private Vector2 _scrollPos;
    private bool _showAdvanced;
    private string _defaultsStatus;

    // Progress samples (editor time, frame) from the last RateWindowSeconds, for the ETA.
    private const double RateWindowSeconds = 60.0;
    private readonly Queue<(double time, int frame)> _rateSamples = new Queue<(double time, int frame)>();
    private double _lastRateSampleTime;
    private double _lastRepaintTime;

    [MenuItem("Window/MR Trainer/Generate Keypoint Dataset")]
    public static void ShowWindow()
    {
        var window = GetWindow<SyntheticKeypointDataGeneratorWindow>("Keypoint Dataset Gen");
        window.minSize = new Vector2(420, 600);
    }

    private void OnEnable()
    {
        FindOrCreateGenerator();
    }

    private void OnGUI()
    {
        _scrollPos = EditorGUILayout.BeginScrollView(_scrollPos);

        GUILayout.Label("Synthetic Keypoint Dataset Generator", EditorStyles.boldLabel);
        EditorGUILayout.HelpBox(
            "Generates synthetic training data by rendering the robot arm Gaussian splats " +
            "from participant-front/top viewpoints, hinge angles, stable-session photometrics, and backgrounds.\n\n" +
            "Requires Play Mode to render. Output is saved to the RobotKeypointTraining/data/ folder.",
            MessageType.Info);

        EditorGUILayout.Space(10);

        if (_generator == null)
        {
            if (GUILayout.Button("Create Generator Component", GUILayout.Height(30)))
            {
                CreateGenerator();
            }
            EditorGUILayout.EndScrollView();
            return;
        }

        if (_serializedGenerator == null)
            _serializedGenerator = new SerializedObject(_generator);

        _serializedGenerator.Update();

        EditorGUILayout.HelpBox(
            "PRODUCTION preset (v004-wide): the v003 settings with the pose/coverage axis " +
            "widened and nothing else changed. −145…5° uniform hinge (v003 trained only " +
            "−103.2…−68.8°, while the arm operates 0…−132.4° and the median real frame at " +
            "−63.3° sits outside the trained window); ±28° azimuth, ±22° elevation, " +
            "0.6–1.6× distance clamped to 0.28–0.75 m; 2 cm look-at/translation jitter, " +
            "4° rotation jitter, 20% crop jitter; 8% full-sphere tail; 60% empirical poses.",
            MessageType.Info);
        if (!Application.isPlaying && GUILayout.Button(
            "Apply v004 Wide-Coverage Preset (production)", GUILayout.Height(32)))
        {
            Undo.RecordObject(_generator, "Apply v004 Wide-Coverage Preset");
            _generator.ApplyWideCoveragePreset();
            EditorUtility.SetDirty(_generator);
            EditorSceneManager.MarkSceneDirty(_generator.gameObject.scene);
            _serializedGenerator.Update();
        }

        EditorGUILayout.HelpBox(
            "CONTROL arm (v003) — kept for the pose-coverage 2×2, not for production. " +
            "100,000 frames; all v002 references; ±2.72171° azimuth, ±10.12524° elevation, " +
            "0.8–1.2× distance clamped to 0.35211–0.52817 m; reference-matched hinge; " +
            "0.808–1.212× brightness; fixed normal gamma/contrast/tint; retained " +
            "synthetic-v001 backgrounds and exact alpha masks. Its narrow support is the " +
            "measured cause of the 0.31 retained gain on device — do not use it to train a " +
            "shipping model.",
            MessageType.Warning);
        if (!Application.isPlaying && GUILayout.Button(
            "Apply v002 Reference-Bank 100k Preset (narrow control)", GUILayout.Height(24)))
        {
            Undo.RecordObject(_generator, "Apply v002 Reference-Bank 100k Preset");
            _generator.ApplyReferenceBank100kPreset();
            EditorUtility.SetDirty(_generator);
            EditorSceneManager.MarkSceneDirty(_generator.gameObject.scene);
            _serializedGenerator.Update();
        }

        EditorGUILayout.BeginHorizontal();
        using (new EditorGUI.DisabledScope(Application.isPlaying || _generator.IsGenerating))
        {
            if (GUILayout.Button("Save as Default", GUILayout.Height(28)))
            {
                _serializedGenerator.ApplyModifiedProperties();
                SyntheticKeypointDataGeneratorDefaults.instance.SaveFrom(_generator);
                _defaultsStatus = "Saved generator settings as the project default.";
            }

            using (new EditorGUI.DisabledScope(
                       !SyntheticKeypointDataGeneratorDefaults.instance.HasSavedDefaults))
            {
                if (GUILayout.Button("Load Default", GUILayout.Height(28)))
                {
                    Undo.RecordObject(_generator, "Load Synthetic Dataset Generator Default");
                    SyntheticKeypointDataGeneratorDefaults.instance.TryApplyTo(_generator);
                    EditorUtility.SetDirty(_generator);
                    EditorSceneManager.MarkSceneDirty(_generator.gameObject.scene);
                    _serializedGenerator.Update();
                    _defaultsStatus = "Loaded the saved project default.";
                }
            }
        }
        EditorGUILayout.EndHorizontal();

        if (!string.IsNullOrEmpty(_defaultsStatus))
            EditorGUILayout.HelpBox(_defaultsStatus, MessageType.None);

        EditorGUILayout.Space(8);

        // ── Arm References ──
        EditorGUILayout.LabelField("Arm References", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("baseRenderer"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("forearmRenderer"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("baseTransform"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("forearmTransform"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("hingeController"));

        if (GUILayout.Button("Auto-Detect from Scene", GUILayout.Height(24)))
        {
            AutoDetectSceneReferences();
        }

        EditorGUILayout.Space(5);

        // ── Tracking Rig ──
        EditorGUILayout.LabelField("Tracking Rig", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("trackingRig"));

        if (_generator.trackingRig == null)
        {
            if (GUILayout.Button("Create New TrackingRig", GUILayout.Height(24)))
            {
                CreateTrackingRig();
            }
        }

        EditorGUILayout.Space(5);

        // ── Camera Settings ──
        EditorGUILayout.LabelField("Camera Settings", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("renderCamera"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("renderResolution"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("outputResolution"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("useQuestCaptureProjection"));
        if (_serializedGenerator.FindProperty("useQuestCaptureProjection").boolValue)
        {
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("questVerticalFovDeg"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("questProjectionAspect"));
        }
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("cameraDistance"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("closeRangeBias"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("closeRangeMax"));

        EditorGUILayout.Space(3);
        EditorGUILayout.LabelField("Participant Front / Top Sector", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("frontReferenceTransform"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("frontAzimuthDeg"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("referenceElevationDeg"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("azimuthOffsetRange"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("elevationOffsetRange"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("fullSphereTailProbability"));

        EditorGUILayout.BeginHorizontal();
        if (GUILayout.Button("Derive Front From Camera", GUILayout.Height(24)))
        {
            _serializedGenerator.ApplyModifiedProperties();
            _generator.DeriveFrontFromCamera();
            _serializedGenerator.Update();
        }
        if (GUILayout.Button("Preview 200 Sampled Poses", GUILayout.Height(24)))
        {
            _serializedGenerator.ApplyModifiedProperties();
            _generator.PreviewSampledPoses(200);
        }
        EditorGUILayout.EndHorizontal();

        EditorGUILayout.Space(3);
        EditorGUILayout.LabelField("Peripheral Placement", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("offAxisProbability"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("offAxisRadiusFraction"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("centeredBandFraction"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("lookAtJitterMeters"));

        EditorGUILayout.Space(3);
        EditorGUILayout.LabelField("Empirical Real Pose Prior", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalLabelFolder"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalPoseStems"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("replayEmpiricalSequence"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("replayEmpiricalCrop"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalPoseProbability"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("maxEmpiricalSamples"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalTranslationJitterMeters"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalRotationJitterDeg"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalBaseConvention"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("replayEmpiricalForearmOffset"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("augmentEmpiricalCamera"));
        if (_serializedGenerator.FindProperty("augmentEmpiricalCamera").boolValue)
        {
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalAzimuthDeltaDeg"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalElevationDeltaDeg"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalDistanceScaleRange"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("empiricalDistanceClampMeters"));
        }
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("randomizeEmpiricalHinge"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("pairEmpiricalBackground"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("referenceRelightingStrength"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("referenceChromaStrength"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("referenceRelightingBlurPixels"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("referenceRelightingGainRange"));

        EditorGUILayout.Space(5);

        // ── Hinge Angle ──
        EditorGUILayout.LabelField("Hinge Angle", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("hingeAngleRange"));

        EditorGUILayout.Space(5);

        // ── Advanced Settings ──
        _showAdvanced = EditorGUILayout.Foldout(_showAdvanced, "Advanced Settings");
        if (_showAdvanced)
        {
            EditorGUI.indentLevel++;
            EditorGUILayout.LabelField("Legacy Full-Sphere Tail", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("cameraElevation"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("cameraAzimuth"));
            EditorGUILayout.Space(3);
            EditorGUILayout.LabelField("Stable-Session Photometrics", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("gammaRange"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("brightnessRange"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("contrastRange"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("photometricSessionFrames"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("perFrameGammaJitter"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("perFrameBrightnessJitter"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("perFrameContrastJitter"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("sessionTintRRange"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("sessionTintBRange"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("saturationMultiplier"));
            EditorGUILayout.Space(3);
            EditorGUILayout.LabelField("Backgrounds", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("backgroundFolder"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("defaultBackgroundColor"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("useFixedSolidBackground"));
            EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("backgroundProbability"));
            EditorGUI.indentLevel--;
        }

        EditorGUILayout.Space(5);

        // ── Output ──
        EditorGUILayout.LabelField("Output Settings", EditorStyles.boldLabel);
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("outputRoot"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("generationSeed"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("requireEmptyOutput"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("writeGenerationManifest"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("maxPendingPngWrites"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("totalFrames"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("framesPerPart"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("frameIndexOffset"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("timingReportInterval"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("mirrorHorizontally"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("flipVertically"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("exportForegroundMask"));
        EditorGUILayout.PropertyField(_serializedGenerator.FindProperty("orbitCamera"));

        EditorGUILayout.Space(15);

        // ── Generation Controls ──
        EditorGUILayout.LabelField("Generation", EditorStyles.boldLabel);

        if (!Application.isPlaying)
        {
            EditorGUILayout.HelpBox("Enter Play Mode to start generation.", MessageType.Warning);
            if (GUILayout.Button("Enter Play Mode", GUILayout.Height(30)))
            {
                EditorApplication.EnterPlaymode();
            }
        }
        else
        {
            if (_generator.IsGenerating)
            {
                EditorGUI.ProgressBar(
                    EditorGUILayout.GetControlRect(GUILayout.Height(24)),
                    (float)_generator.CurrentFrame / _generator.totalFrames,
                    $"Generating... {_generator.CurrentFrame}/{_generator.totalFrames}");

                EditorGUILayout.Space(5);

                if (GUILayout.Button("Stop Generation", GUILayout.Height(30)))
                {
                    _generator.StopGeneration();
                }

                EditorGUILayout.Space(5);
                EditorGUILayout.HelpBox(FormatProgressEstimate(), MessageType.None);
                if (!string.IsNullOrEmpty(_generator.LastTimingReport))
                    EditorGUILayout.HelpBox("Per-slot timing: " + _generator.LastTimingReport, MessageType.None);
            }
            else
            {
                GUI.backgroundColor = new Color(0.3f, 0.8f, 0.3f);
                if (GUILayout.Button("Start Generating", GUILayout.Height(40)))
                {
                    _generator.StartGeneration();
                }
                GUI.backgroundColor = Color.white;
            }

            // Show progress info
            if (_generator.CurrentFrame > 0 && !_generator.IsGenerating)
            {
                EditorGUILayout.HelpBox(
                    $"Last run generated {_generator.CurrentFrame} frames.\n" +
                    $"Output: {_generator.outputRoot}",
                    MessageType.None);
            }
        }

        _serializedGenerator.ApplyModifiedProperties();

        EditorGUILayout.EndScrollView();
    }

    private void Update()
    {
        if (_generator == null || !_generator.IsGenerating)
        {
            _rateSamples.Clear();
            return;
        }

        // Sample progress twice a second; the estimate uses only the recent window so it
        // follows the current speed (output drive load, background apps) rather than the
        // whole-run average.
        double now = EditorApplication.timeSinceStartup;
        int frame = _generator.CurrentFrame;
        if (_rateSamples.Count > 0 && frame < _rateSamples.Peek().frame)
            _rateSamples.Clear(); // a new run started
        if (now - _lastRateSampleTime >= 0.5)
        {
            _lastRateSampleTime = now;
            _rateSamples.Enqueue((now, frame));
            while (_rateSamples.Count > 2 && now - _rateSamples.Peek().time > RateWindowSeconds)
                _rateSamples.Dequeue();
        }

        // Repaint the progress a few times a second, not every editor frame: a full repaint
        // redraws every settings field and competes with generation for main-thread time.
        if (now - _lastRepaintTime >= 0.25)
        {
            _lastRepaintTime = now;
            Repaint();
        }
    }

    /// <summary>Frames per second over the recent sample window, or 0 while still measuring.</summary>
    private double RecentRate()
    {
        if (_rateSamples.Count < 2)
            return 0;
        var first = _rateSamples.Peek();
        var last = first;
        foreach (var sample in _rateSamples)
            last = sample;
        double span = last.time - first.time;
        return span >= 5.0 ? (last.frame - first.frame) / span : 0;
    }

    private string FormatProgressEstimate()
    {
        int done = _generator.CurrentFrame;
        int remaining = Mathf.Max(0, _generator.totalFrames - done);
        double elapsed = (System.DateTime.UtcNow - _generator.GenerationStartedUtc).TotalSeconds;
        double average = elapsed > 0 ? done / elapsed : 0;
        double recent = RecentRate();

        string rateLine = recent > 0
            ? $"Rate: {recent:F1} frames/s (last {RateWindowSeconds:F0} s), {average:F1} average"
            : $"Rate: measuring... ({average:F1} frames/s average)";
        double rate = recent > 0 ? recent : average;
        // Capped (~3 years) so a near-zero rate cannot overflow TimeSpan/DateTime.
        double secondsLeft = rate > 0 ? System.Math.Min(remaining / rate, 1e8) : 0;
        string etaLine = rate > 0
            ? $"Estimated time to finish: {FormatDuration(secondsLeft)} " +
              $"(around {System.DateTime.Now.AddSeconds(secondsLeft):ddd HH:mm})"
            : "Estimated time to finish: measuring...";
        return $"{rateLine}\nElapsed: {FormatDuration(elapsed)}\n{etaLine}";
    }

    private static string FormatDuration(double seconds)
    {
        var t = System.TimeSpan.FromSeconds(System.Math.Max(0.0, seconds));
        if (t.TotalDays >= 1)
            return $"{(int)t.TotalDays}d {t.Hours:D2}h {t.Minutes:D2}m";
        if (t.TotalHours >= 1)
            return $"{t.Hours}h {t.Minutes:D2}m";
        return $"{t.Minutes}m {t.Seconds:D2}s";
    }

    private void FindOrCreateGenerator()
    {
        _generator = FindFirstObjectByType<SyntheticKeypointDataGenerator>();
        if (_generator != null)
            _serializedGenerator = new SerializedObject(_generator);
    }

    private void CreateGenerator()
    {
        var go = new GameObject("__DataGenerator__");
        go.hideFlags = HideFlags.HideInHierarchy;
        _generator = go.AddComponent<SyntheticKeypointDataGenerator>();
        _serializedGenerator = new SerializedObject(_generator);

        // Auto-detect scene references
        AutoDetectSceneReferences();

        // Auto-create or find tracking rig
        if (_generator.trackingRig == null)
            CreateTrackingRig();

        // A saved default owns configuration values, while the references discovered
        // above remain tied to the newly created scene component.
        SyntheticKeypointDataGeneratorDefaults.instance.TryApplyTo(_generator);
        EditorUtility.SetDirty(_generator);
        EditorSceneManager.MarkSceneDirty(go.scene);
    }

    internal static void ApplySerializedDefaults(
        SyntheticKeypointDataGenerator generator, string serializedSettings)
    {
        // JsonUtility also serializes Unity object references and the two progress
        // fields. Defaults must never transplant scene objects or resurrect a run.
        var baseRenderer = generator.baseRenderer;
        var forearmRenderer = generator.forearmRenderer;
        var baseTransform = generator.baseTransform;
        var forearmTransform = generator.forearmTransform;
        var hingeController = generator.hingeController;
        var sparseSolver = generator.sparseSolver;
        var trackingRig = generator.trackingRig;
        var renderCamera = generator.renderCamera;
        var frontReferenceTransform = generator.frontReferenceTransform;

        var serializedGenerator = new SerializedObject(generator);
        int currentFrame = serializedGenerator.FindProperty("currentFrame").intValue;
        bool isGenerating = serializedGenerator.FindProperty("isGenerating").boolValue;

        JsonUtility.FromJsonOverwrite(serializedSettings, generator);

        generator.baseRenderer = baseRenderer;
        generator.forearmRenderer = forearmRenderer;
        generator.baseTransform = baseTransform;
        generator.forearmTransform = forearmTransform;
        generator.hingeController = hingeController;
        generator.sparseSolver = sparseSolver;
        generator.trackingRig = trackingRig;
        generator.renderCamera = renderCamera;
        generator.frontReferenceTransform = frontReferenceTransform;

        serializedGenerator = new SerializedObject(generator);
        serializedGenerator.FindProperty("currentFrame").intValue = currentFrame;
        serializedGenerator.FindProperty("isGenerating").boolValue = isGenerating;
        serializedGenerator.ApplyModifiedPropertiesWithoutUndo();
    }

    private void AutoDetectSceneReferences()
    {
        if (_generator == null) return;

        // Find the GaussianSplatArm (base)
        var baseObj = GameObject.Find("GaussianSplatArm");
        if (baseObj != null)
        {
            _generator.baseTransform = baseObj.transform;
            _generator.baseRenderer = baseObj.GetComponent<GaussianSplatting.Runtime.GaussianSplatRenderer>();
            Debug.Log($"[DataGenWindow] Found base: {baseObj.name}");

            // Find the Forearm (child of base)
            var forearmT = baseObj.transform.Find("Forearm");
            if (forearmT != null)
            {
                _generator.forearmTransform = forearmT;
                _generator.forearmRenderer = forearmT.GetComponent<GaussianSplatting.Runtime.GaussianSplatRenderer>();
                _generator.hingeController = forearmT.GetComponent<TelemetrySplatAvatarController>();
                Debug.Log($"[DataGenWindow] Found forearm: {forearmT.name}");
            }
            else
            {
                Debug.LogWarning("[DataGenWindow] Could not find 'Forearm' child under GaussianSplatArm.");
            }
        }
        else
        {
            Debug.LogWarning("[DataGenWindow] Could not find 'GaussianSplatArm' in scene.");
        }

        // Set default output path
        _generator.outputRoot = @"D:\data\RobotKeypointTraining\data";

        EditorUtility.SetDirty(_generator);
    }

    private void CreateTrackingRig()
    {
        // Create the asset
        var rig = CreateInstance<TrackingRig>();
        rig.PopulateDefaults();

        // Save to Assets
        string path = "Assets/Training/TrackingRig.asset";
        Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(Application.dataPath, "Training")));

        AssetDatabase.CreateAsset(rig, path);
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();

        _generator.trackingRig = rig;
        EditorUtility.SetDirty(_generator);

        Debug.Log($"[DataGenWindow] Created TrackingRig at {path}");
    }
}

#endif
