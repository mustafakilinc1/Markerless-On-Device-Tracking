using System;
using System.Collections.Generic;
using System.IO;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Editor self-test that round-trips training images through the exact runtime
/// preprocess + Sentis pipeline to determine the correct _FlipV convention.
///
/// Run from menu: MR Trainer > Run Detector Self-Test
///
/// For each training image, runs inference with both _FlipV=0 and _FlipV=1,
/// computes mean pixel error against the ground-truth labels, and reports
/// which setting wins for this PNG source. Report-only — see the note near
/// the end of ExecuteSelfTest for why the scene's flipPreprocessV field
/// (device passthrough, empirically resolved to false) is NOT overwritten here.
/// </summary>
public class ForearmDetectorSelfTest : EditorWindow
{
    // Set when the model under test has the 2026-10-14 "view" input.
    private static bool s_ModelHasViewInput;

    private const int ModelInputSize = 192;
    private const int HeatmapSize = 48;

    // WAS a const pointing at D:/data/RobotKeypointTraining/data — a 192x192 synthetic
    // set last written 2026-08-08. No deployed model was trained on it: synth_012
    // (the August 2026 baseline's pretrain) used datasets/synthetic/v004-raw, and the fine-tune's real half
    // is datasets/real/v003. Scoring the shipped model against it measured nothing. Now a
    // field, defaulting to the real set — the one that is actually present locally.
    [SerializeField] private string dataRoot =
        "D:/data/RobotKeypointTraining/datasets/real/v003";
    // Was a hardcoded const pointing at Assets/Training/checkpoints/model.onnx — a file
    // that has not been the deployed asset since at least Aug 12. The scene ships
    // Assets/Training/rawftmodel.onnx, so the self-test was validating a DIFFERENT model
    // than the build, and could never have caught the missing-angle-head defect.
    // Defaults to whatever the scene's ForearmKeypointDetector actually references; the
    // legacy path stays reachable by editing the field.
    private const string LegacyModelPath = "Assets/Training/checkpoints/model.onnx";
    private const string DefaultModelPath = "Assets/Training/rawftmodel.onnx";
    // Blank means "use whatever the scene is wired to". Set it to override, e.g. back to
    // LegacyModelPath, without touching the scene.
    [SerializeField] private string modelPath = "";

    /// <summary>
    /// The model the scene's detector is wired to, so the self-test scores the asset that
    /// actually ships. Falls back to the serialized path when no detector is in the scene.
    /// </summary>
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
                string scenePath = AssetDatabase.GetAssetPath(prop.objectReferenceValue);
                if (!string.IsNullOrEmpty(scenePath)) return scenePath;
            }
        }
        return DefaultModelPath;
    }
    private const string HeatmapOutputName = "heatmaps";
    private const string AngleOutputName = "angle_degrees";
    private const string KeypointsNormOutputName = "keypoints_norm";
    private const string PreprocessShaderName = "Hidden/KeypointPreprocess";
    // PCK radius in 192-space. Matches the "PCK@5" the training runs report, so a local
    // number can be held against the August 2026 baseline's claimed real PCK@5 of 0.935.
    private const float PckThresholdPx = 5f;
    // v003 holds 3230 labelled frames. 20 is a smoke-test size; raise it, or tick
    // testAllImages, to score the whole set without needing the arm or the cluster.
    [SerializeField] private int maxTestImages = 20;
    [SerializeField] private bool testAllImages;
    // Each image costs TWO inferences when both flip conventions are scored. _FlipV=0 won
    // 1.74 px vs 67.67 px on real frames, so for a full-set run the second pass is pure
    // cost; turning it off halves the work.
    [SerializeField] private bool compareFlipConventions = true;
    // A full run produces thousands of rows. The Editor console truncates long strings and
    // a TextArea that size is unusable, so per-image detail goes to a CSV and only the
    // summary stays on screen.
    [SerializeField] private bool writeCsv = true;

    /// <summary>Image+label pairs on disk, for the window's count display. Cheap enough to
    /// call from OnGUI: it enumerates filenames only, and only when the directory exists.</summary>
    private int CountAvailablePairs()
    {
        try
        {
            string imgDir = Path.Combine(dataRoot, "images");
            if (!Directory.Exists(imgDir)) return 0;
            return Directory.GetFiles(imgDir, "*.png").Length
                 + Directory.GetFiles(imgDir, "*.jpg").Length;
        }
        catch { return 0; }
    }

    private const float NormMeanR = 0.45f;
    private const float NormMeanG = 0.45f;
    private const float NormMeanB = 0.45f;
    private const float NormStdR = 0.22f;
    private const float NormStdG = 0.22f;
    private const float NormStdB = 0.22f;

    private string _status = "Ready.";
    private bool _running;

    [MenuItem("MR Trainer/Run Detector Self-Test")]
    public static void ShowWindow()
    {
        var window = GetWindow<ForearmDetectorSelfTest>("Detector Self-Test");
        window.Show();
    }

    /// <summary>Runs the full self-test without UI (for automation / MCP): results
    /// go to the console. Same code path as the window's Run button.</summary>
    [MenuItem("MR Trainer/Run Detector Self-Test (Headless)")]
    public static void RunHeadless()
    {
        var window = CreateInstance<ForearmDetectorSelfTest>();
        try
        {
            string result = window.ExecuteSelfTest();
            Debug.Log($"[SelfTest] Headless run complete:\n{result}");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[SelfTest] Headless run FAILED: {ex}");
        }
        finally
        {
            DestroyImmediate(window);
        }
    }

    private void OnGUI()
    {
        EditorGUILayout.LabelField("Forearm Detector V-Flip Self-Test", EditorStyles.boldLabel);
        EditorGUILayout.Space();

        dataRoot = EditorGUILayout.TextField("Training data", dataRoot);
        modelPath = EditorGUILayout.TextField("Model override (blank = scene)", modelPath);
        EditorGUILayout.LabelField($"Model in use: {ResolveModelPath()}");
        EditorGUILayout.LabelField($"Shader: {PreprocessShaderName}");

        testAllImages = EditorGUILayout.Toggle("Test every image", testAllImages);
        using (new EditorGUI.DisabledScope(testAllImages))
        {
            maxTestImages = Mathf.Max(1, EditorGUILayout.IntField("Max images", maxTestImages));
        }
        EditorGUILayout.LabelField(" ", testAllImages
            ? $"All {CountAvailablePairs()} labelled frames"
            : $"{maxTestImages} of {CountAvailablePairs()}, strided across the set");

        compareFlipConventions = EditorGUILayout.Toggle(
            "Also test _FlipV=1", compareFlipConventions);
        if (!compareFlipConventions)
            EditorGUILayout.LabelField(" ", "Halves runtime; _FlipV=0 is already settled.");

        writeCsv = EditorGUILayout.Toggle("Write CSV", writeCsv);
        EditorGUILayout.Space();

        GUI.enabled = !_running;
        if (GUILayout.Button("Run Self-Test", GUILayout.Height(40)))
        {
            _running = true;
            _status = "Running...";
            EditorApplication.delayCall += RunTest;
        }
        GUI.enabled = true;

        EditorGUILayout.Space();
        EditorGUILayout.LabelField("Status:", EditorStyles.boldLabel);
        EditorGUILayout.TextArea(_status, GUILayout.ExpandHeight(true));
    }

    private void RunTest()
    {
        try
        {
            _status = ExecuteSelfTest();
        }
        catch (Exception ex)
        {
            _status = $"ERROR: {ex.Message}\n{ex.StackTrace}";
            Debug.LogError($"[SelfTest] Failed: {ex}");
        }
        finally
        {
            _running = false;
            Repaint();
        }
    }

    private string ExecuteSelfTest()
    {
        // ── Validate paths ──────────────────────────────────────
        string imgDir = Path.Combine(dataRoot, "images");
        string lblDir = Path.Combine(dataRoot, "labels");

        if (!Directory.Exists(imgDir))
            return $"ERROR: Image directory not found: {imgDir}";

        if (!Directory.Exists(lblDir))
            return $"ERROR: Label directory not found: {lblDir}";

        // ── Collect image/label pairs ───────────────────────────
        // v003 ships full-frame .jpg; the synthetic sets ship 192-crop .png.
        var found = new List<string>(Directory.GetFiles(imgDir, "*.png"));
        found.AddRange(Directory.GetFiles(imgDir, "*.jpg"));
        found.Sort(StringComparer.Ordinal);
        var pngFiles = found.ToArray();
        // Stride rather than take the first N. v003 frames are consecutive captures from a
        // handful of sessions, so the first 20 are near-duplicates of each other at one
        // pose and one lighting — a sample that flatters any model. Striding spans the
        // whole hinge range and every capture session.
        var all = new List<(string imgPath, string lblPath)>();
        foreach (var png in pngFiles)
        {
            string stem = Path.GetFileNameWithoutExtension(png);
            string lbl = Path.Combine(lblDir, $"{stem}.json");
            if (File.Exists(lbl))
                all.Add((png, lbl));
        }

        var pairs = new List<(string imgPath, string lblPath)>();
        int wanted = testAllImages ? all.Count : Mathf.Max(1, maxTestImages);
        if (all.Count <= wanted)
        {
            pairs.AddRange(all);
        }
        else
        {
            for (int i = 0; i < wanted; i++)
                pairs.Add(all[(int)((long)i * all.Count / wanted)]);
        }

        if (pairs.Count == 0)
            return $"ERROR: No image+label pairs found in {imgDir} / {lblDir}";

        Debug.Log($"[SelfTest] Found {pairs.Count} image+label pairs.");
        _status = $"Found {pairs.Count} pairs. Loading model...";
        Repaint();

        // ── Load model ──────────────────────────────────────────
        string resolvedModelPath = ResolveModelPath();
        var modelAsset = AssetDatabase.LoadAssetAtPath<ModelAsset>(resolvedModelPath);
        if (modelAsset == null)
            return $"ERROR: ModelAsset not found at {resolvedModelPath}";

        var model = ModelLoader.Load(modelAsset);
        s_ModelHasViewInput = model.inputs.Exists(i => i.name == ModelViewFeatures.InputName);
        using var worker = new Worker(model, BackendType.GPUCompute);

        // ── Preprocess shader ───────────────────────────────────
        var shader = Shader.Find(PreprocessShaderName);
        if (shader == null)
            return $"ERROR: Shader '{PreprocessShaderName}' not found. Is KeypointPreprocess.shader in the project?";
        var preprocessMat = new Material(shader);

        // ── RenderTextures ──────────────────────────────────────
        var frameRT = new RenderTexture(ModelInputSize, ModelInputSize, 0, RenderTextureFormat.ARGB32)
        {
            enableRandomWrite = false,
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp,
            name = "SelfTestFrameRT"
        };
        frameRT.Create();

        var preprocessRT = new RenderTexture(ModelInputSize, ModelInputSize, 0, RenderTextureFormat.ARGBHalf)
        {
            name = "SelfTestPreprocessRT"
        };
        preprocessRT.Create();

        // ── Set static shader params ─────────────────────────────
        preprocessMat.SetVector("_Mean", new Vector3(NormMeanR, NormMeanG, NormMeanB));
        preprocessMat.SetVector("_InvStd", new Vector3(
            1f / NormStdR, 1f / NormStdG, 1f / NormStdB));
        preprocessMat.SetVector("_CropOffset", Vector2.zero); // full image
        preprocessMat.SetVector("_CropScale", Vector2.one);   // full image
        // OFF here, ON at runtime: the self-test source is a training PNG whose pixels
        // are already sRGB-encoded. The device passthrough texture is sampled in linear
        // space, so ForearmKeypointDetector enables _LinearToSrgb (linearToSrgbPreprocess)
        // to match the training distribution. Do not "fix" this asymmetry.
        preprocessMat.SetFloat("_LinearToSrgb", 0f);
        // Set so the self-test exercises the same explicit-LOD path as runtime. The
        // source here is already ModelInputSize with _CropScale = 1, so the computed
        // LOD is 0 and the sample is identical to the un-mipped tex2D it replaced.
        preprocessMat.SetFloat("_TargetSize", ModelInputSize);

        float totalFlip0 = 0f, totalFlip1 = 0f;
        int countFlip0 = 0, countFlip1 = 0;
        float totalAngleErr = 0f;
        var angleErrors = new List<float>();
        int testedCount = 0;
        var perImageResults = new List<string>();
        var kpAttempted = new int[3];
        var kpDetected = new int[3];
        var kpWithinPck = new int[3];

        bool cancelled = false;
        // A full 3230-frame run is minutes of blocking work. Without a progress bar the
        // Editor looks hung, and without a cancel there is no way out of a wrong dataRoot.
        bool showProgress = pairs.Count > 50;
        try
        {
            for (int i = 0; i < pairs.Count; i++)
            {
                var (imgPath, lblPath) = pairs[i];
                if (showProgress && (i % 10 == 0 || i == pairs.Count - 1))
                {
                    if (EditorUtility.DisplayCancelableProgressBar(
                            "Detector Self-Test",
                            $"Scoring {i + 1} / {pairs.Count}…",
                            (float)i / pairs.Count))
                    {
                        cancelled = true;
                        break;
                    }
                }

                string stem = Path.GetFileNameWithoutExtension(imgPath);
                string report = RunSingleImage(stem, imgPath, lblPath,
                    frameRT, preprocessRT, preprocessMat, worker,
                    out float errFlip0, out float errFlip1, out float angleErr,
                    out float[] kpErrors);

                perImageResults.Add(report);

                if (kpErrors != null)
                {
                    for (int k = 0; k < kpErrors.Length; k++)
                    {
                        kpAttempted[k]++;
                        if (float.IsNaN(kpErrors[k])) continue;
                        kpDetected[k]++;
                        // PCK@5 in the model's own 192-space, the same convention the
                        // training run reports, so the two numbers are comparable.
                        if (kpErrors[k] <= PckThresholdPx) kpWithinPck[k]++;
                    }
                }

                if (!float.IsNaN(errFlip0)) { totalFlip0 += errFlip0; countFlip0++; }
                if (!float.IsNaN(errFlip1)) { totalFlip1 += errFlip1; countFlip1++; }
                if (!float.IsNaN(angleErr))
                {
                    angleErrors.Add(angleErr);
                    totalAngleErr += angleErr;
                }
                testedCount++;
            }
        }
        finally
        {
            if (showProgress) EditorUtility.ClearProgressBar();
        }

        // ── Cleanup ─────────────────────────────────────────────
        frameRT.Release();
        DestroyImmediate(frameRT);
        preprocessRT.Release();
        DestroyImmediate(preprocessRT);
        DestroyImmediate(preprocessMat);
        worker.Dispose();

        // ── Build summary ───────────────────────────────────────
        float meanFlip0 = countFlip0 > 0 ? totalFlip0 / countFlip0 : float.NaN;
        float meanFlip1 = countFlip1 > 0 ? totalFlip1 / countFlip1 : float.NaN;

        string winner;
        bool winnerFlipV;
        if (float.IsNaN(meanFlip0) && float.IsNaN(meanFlip1))
        {
            winner = "NEITHER (all images failed)";
            winnerFlipV = false;
        }
        else if (float.IsNaN(meanFlip1))
        {
            winner = "_FlipV=0 (only valid option)";
            winnerFlipV = false;
        }
        else if (float.IsNaN(meanFlip0))
        {
            winner = "_FlipV=1 (only valid option)";
            winnerFlipV = true;
        }
        else if (meanFlip0 <= meanFlip1)
        {
            winner = $"_FlipV=0 ({meanFlip0:F2} px vs {meanFlip1:F2} px)";
            winnerFlipV = false;
        }
        else
        {
            winner = $"_FlipV=1 ({meanFlip1:F2} px vs {meanFlip0:F2} px)";
            winnerFlipV = true;
        }

        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"=== Self-Test Results ({testedCount} images"
            + (cancelled ? ", CANCELLED — partial" : "") + ") ===");
        sb.AppendLine($"model: {resolvedModelPath}");
        sb.AppendLine($"data:  {dataRoot}");
        sb.AppendLine();

        // A 3230-row dump defeats both the console (which truncates) and the TextArea.
        // Above the threshold the rows go to the CSV and only a head/tail sample is shown.
        const int MaxInlineRows = 40;
        if (perImageResults.Count <= MaxInlineRows)
        {
            foreach (var r in perImageResults)
                sb.AppendLine(r);
        }
        else
        {
            for (int i = 0; i < 15; i++) sb.AppendLine(perImageResults[i]);
            sb.AppendLine($"    … {perImageResults.Count - 30} rows omitted "
                + (writeCsv ? "(all rows are in the CSV) …" : "(enable Write CSV to keep them) …"));
            for (int i = perImageResults.Count - 15; i < perImageResults.Count; i++)
                sb.AppendLine(perImageResults[i]);
        }
        sb.AppendLine();
        sb.AppendLine("--- Summary ---");
        sb.AppendLine($"_FlipV=0 mean pixel error: {(float.IsNaN(meanFlip0) ? "N/A" : $"{meanFlip0:F2} px ({countFlip0} valid)")}");
        sb.AppendLine($"_FlipV=1 mean pixel error: {(float.IsNaN(meanFlip1) ? "N/A" : $"{meanFlip1:F2} px ({countFlip1} valid)")}");
        sb.AppendLine($"WINNER: {winner}");

        // Angle head vs BLE truth. This is the number that predicts on-device tracking
        // quality, because the direct-angle path bypasses the reprojection solver entirely.
        if (angleErrors.Count > 0)
        {
            angleErrors.Sort();
            float mae = totalAngleErr / angleErrors.Count;
            float median = angleErrors[angleErrors.Count / 2];
            float p90 = angleErrors[Mathf.Min(angleErrors.Count - 1,
                Mathf.FloorToInt(angleErrors.Count * 0.9f))];
            int within10 = 0;
            foreach (float e in angleErrors) if (e <= 10f) within10++;
            sb.AppendLine();
            sb.AppendLine($"Angle head vs BLE truth ({angleErrors.Count} frames): " +
                $"MAE {mae:F2}°  median {median:F2}°  p90 {p90:F2}°  " +
                $"within 10° {100f * within10 / angleErrors.Count:F0}%  " +
                $"worst {angleErrors[angleErrors.Count - 1]:F1}°");
        }
        else
        {
            sb.AppendLine();
            sb.AppendLine("Angle head: NOT SCORED — the model exposes no 'angle_degrees' " +
                "output, or no label carried hinge_angle_degrees.");
        }

        // ── Report only — do NOT auto-apply to the scene ────────
        // This winner is correct for a PNG source (LoadImage, upright). The
        // device passthrough texture can have the OPPOSITE vertical convention,
        // so writing this value into the scene would risk setting the wrong
        // device flip. The device value (flipPreprocessV=false) was already
        // empirically resolved via on-device confidence probing on 2026-07-07
        // and is now locked in ForearmKeypointDetector — leave the scene alone.
        sb.AppendLine();
        // Detection rate and PCK, per keypoint. A single mean hides both: it cannot say
        // whether a keypoint was missed or merely misplaced, and averaging over only the
        // detected ones silently reports a survivor statistic.
        string[] kpNames = { "tip  ", "mid  ", "hinge" };
        int totAtt = 0, totDet = 0, totPck = 0;
        sb.AppendLine();
        sb.AppendLine("Per-keypoint (PCK@5 in 192-space, comparable to the training metric):");
        for (int k = 0; k < 3; k++)
        {
            totAtt += kpAttempted[k];
            totDet += kpDetected[k];
            totPck += kpWithinPck[k];
            if (kpAttempted[k] == 0) continue;
            sb.AppendLine($"  {kpNames[k]}  detected {kpDetected[k]}/{kpAttempted[k]} " +
                $"({100f * kpDetected[k] / kpAttempted[k]:F1}%)   " +
                $"PCK@5 {(float)kpWithinPck[k] / kpAttempted[k]:F3}");
        }
        if (totAtt > 0)
        {
            sb.AppendLine($"  ALL    detected {totDet}/{totAtt} " +
                $"({100f * totDet / totAtt:F1}%)   PCK@5 {(float)totPck / totAtt:F3}");
        }

        if (writeCsv && perImageResults.Count > 0)
        {
            string csvPath = Path.Combine(dataRoot, "selftest_results.csv");
            try
            {
                var csv = new System.Text.StringBuilder();
                csv.AppendLine("row");
                foreach (var r in perImageResults) csv.AppendLine("\"" + r.Replace("\"", "\"\"") + "\"");
                File.WriteAllText(csvPath, csv.ToString());
                sb.AppendLine();
                sb.AppendLine($"Per-image rows written to: {csvPath}");
            }
            catch (Exception ex)
            {
                sb.AppendLine();
                sb.AppendLine($"CSV write FAILED ({csvPath}): {ex.Message}");
            }
        }

        sb.AppendLine();
        sb.AppendLine($"NOTE: winner _FlipV={(winnerFlipV ? 1 : 0)} is for the PNG source only. " +
            "Scene NOT modified — device flipPreprocessV is locked to the empirically-resolved value.");

        string result = sb.ToString();
        Debug.Log(result);
        return result;
    }

    private string RunSingleImage(string stem, string imgPath, string lblPath,
        RenderTexture frameRT, RenderTexture preprocessRT,
        Material preprocessMat, Worker worker,
        out float meanErrFlip0, out float meanErrFlip1, out float angleErrDeg,
        out float[] kpErrors)
    {
        meanErrFlip0 = float.NaN;
        angleErrDeg = float.NaN;
        kpErrors = null;
        meanErrFlip1 = float.NaN;

        // ── Load labels FIRST: the crop rect decides how the image is framed ──
        string jsonText = File.ReadAllText(lblPath);
        var meta = JsonUtility.FromJson<LabelMeta>(jsonText);
        if (meta.keypoints == null || meta.keypoints.Length < 3)
            return $"{stem}: SKIP — fewer than 3 keypoints in label (need tip, mid, hinge)";

        // Two dataset layouts exist and they are NOT interchangeable:
        //   * legacy synthetic — the PNG already IS the 192x192 crop, and the label's
        //     keypoints are in that same 192-space.
        //   * schema-v2 real (v003) — the JPEG is the full 1280x960 frame and the label's
        //     keypoints are in FULL-FRAME pixels, with the runtime crop in crop_rect.
        // Scoring a v003 label without applying crop_rect compares 192-space predictions
        // against full-frame ground truth and reports errors in the hundreds of pixels —
        // indistinguishable from a broken model. Map both onto 192-space explicitly.
        var crop = meta.crop_rect;
        // Synthetic labels from SyntheticKeypointDataGenerator ALSO carry crop_rect (the
        // full-frame crop they were cut from), but their image and keypoints are already the
        // 192px crop. Treating that as a full-frame label mapped every keypoint through a
        // 960px crop and reported ~145 px errors for a working model.
        bool labelIsCropSpace = meta.image_width == ModelInputSize && meta.image_height == ModelInputSize;
        bool hasCrop = crop.width > 0 && crop.height > 0 && !labelIsCropSpace;
        float cropX = hasCrop ? crop.x : 0f;
        float cropY = hasCrop ? crop.y : 0f;
        float cropW = hasCrop ? crop.width
            : (meta.image_width  > 0 ? meta.image_width  : ModelInputSize);
        float cropH = hasCrop ? crop.height
            : (meta.image_height > 0 ? meta.image_height : ModelInputSize);

        // ── Load image ──────────────────────────────────────────
        byte[] imgBytes = File.ReadAllBytes(imgPath);
        var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
        if (!tex.LoadImage(imgBytes))
        {
            DestroyImmediate(tex);
            return $"{stem}: SKIP — could not decode image";
        }

        // Blit only the crop region. Texture2D.LoadImage yields an upright image with
        // v=0 at the TOP, while Graphics.Blit's source rect is UV space with v=0 at the
        // BOTTOM, so the y offset is measured from the far edge.
        if (hasCrop && (cropW < tex.width || cropH < tex.height))
        {
            var blitScale = new Vector2(cropW / tex.width, cropH / tex.height);
            var blitOffset = new Vector2(cropX / tex.width,
                1f - (cropY + cropH) / tex.height);
            Graphics.Blit(tex, frameRT, blitScale, blitOffset);
        }
        else
        {
            Graphics.Blit(tex, frameRT);
        }
        DestroyImmediate(tex);

        // Ground truth into 192-space: subtract the crop origin, then rescale.
        float sx = ModelInputSize / cropW;
        float sy = ModelInputSize / cropH;
        float gtTipX   = (meta.keypoints[0].x - cropX) * sx;
        float gtTipY   = (meta.keypoints[0].y - cropY) * sy;
        float gtMidX   = (meta.keypoints[1].x - cropX) * sx;
        float gtMidY   = (meta.keypoints[1].y - cropY) * sy;
        float gtHingeX = (meta.keypoints[2].x - cropX) * sx;
        float gtHingeY = (meta.keypoints[2].y - cropY) * sy;

        // ── Test _FlipV=0 ──────────────────────────────────────
        preprocessMat.SetFloat("_FlipV", 0f);
        Graphics.Blit(frameRT, preprocessRT, preprocessMat);
        (float erT0, float erM0, float erH0, float angle0) = InferAndScore(out float normDis0, worker, preprocessRT,
            gtTipX, gtTipY, gtMidX, gtMidY, gtHingeX, gtHingeY, flippedV: false);

        // ── Test _FlipV=1 (optional) ───────────────────────────
        float erT1 = float.NaN, erM1 = float.NaN, erH1 = float.NaN;
        if (compareFlipConventions)
        {
            preprocessMat.SetFloat("_FlipV", 1f);
            Graphics.Blit(frameRT, preprocessRT, preprocessMat);
            (erT1, erM1, erH1, _) = InferAndScore(out float _nd1, worker, preprocessRT,
                gtTipX, gtTipY, gtMidX, gtMidY, gtHingeX, gtHingeY, flippedV: true);
        }

        // Angle head vs BLE ground truth. Every v003 label carries hinge_source="ble" and
        // alignment_confirmed=true, so this is an independent sensor reading, not a
        // vision-derived number being compared against itself. Scored on the _FlipV=0 pass
        // only — that is the device convention.
        angleErrDeg = float.IsNaN(angle0)
            ? float.NaN
            : Mathf.Abs(angle0 - meta.hinge_angle_degrees);
        string angleTxt = float.IsNaN(angle0)
            ? "  angle=NA(no head)"
            : $"  angle={angle0:F1} gt={meta.hinge_angle_degrees:F1} err={angleErrDeg:F1}"
              + $" normDis={(float.IsNaN(normDis0) ? -1f : normDis0):F1}";

        meanErrFlip0 = MeanOfDetected(erT0, erM0, erH0);
        meanErrFlip1 = MeanOfDetected(erT1, erM1, erH1);

        // Per-keypoint errors for the caller's PCK and detection-rate tallies. NaN means
        // that keypoint was not detected — a miss, not a large error, and the two must not
        // be averaged together.
        kpErrors = new[] { erT0, erM0, erH0 };

        string fmt0 = FormatTriple(erT0, erM0, erH0, meanErrFlip0);
        if (!compareFlipConventions)
            return $"{stem}: _FlipV=0 [{fmt0}]{angleTxt}";

        string fmt1 = FormatTriple(erT1, erM1, erH1, meanErrFlip1);
        return $"{stem}: _FlipV=0 [{fmt0}]  |  _FlipV=1 [{fmt1}]{angleTxt}";
    }

    /// <summary>
    /// Mean distance, in 192-space pixels, between the coordinate head's keypoints_norm and
    /// the heatmap peaks, over the keypoints the heatmap actually detected.
    /// </summary>
    /// <param name="symmetric">false = the head emits [0,1]; true = it emits [-1,1].</param>
    private static float NormDisagreementPx(float[] kpNorm, bool symmetric,
        float tipX, float tipY, float midX, float midY, float hingeX, float hingeY,
        float tipConf, float midConf, float hingeConf, float minConf)
    {
        float sum = 0f;
        int n = 0;
        for (int k = 0; k < 3; k++)
        {
            float conf = k == 0 ? tipConf : k == 1 ? midConf : hingeConf;
            if (conf < minConf) continue;

            float nx = kpNorm[k * 2];
            float ny = kpNorm[k * 2 + 1];
            float px = symmetric ? (nx * 0.5f + 0.5f) * ModelInputSize : nx * ModelInputSize;
            float py = symmetric ? (ny * 0.5f + 0.5f) * ModelInputSize : ny * ModelInputSize;

            float hx = k == 0 ? tipX : k == 1 ? midX : hingeX;
            float hy = k == 0 ? tipY : k == 1 ? midY : hingeY;
            sum += Mathf.Sqrt((px - hx) * (px - hx) + (py - hy) * (py - hy));
            n++;
        }
        return n > 0 ? sum / n : float.NaN;
    }

    /// <summary>Mean over the keypoints that were actually detected; NaN if none were.</summary>
    private static float MeanOfDetected(float a, float b, float c)
    {
        float sum = 0f;
        int n = 0;
        if (!float.IsNaN(a)) { sum += a; n++; }
        if (!float.IsNaN(b)) { sum += b; n++; }
        if (!float.IsNaN(c)) { sum += c; n++; }
        return n > 0 ? sum / n : float.NaN;
    }

    /// <summary>Prints "miss" for an undetected keypoint and the pixel error otherwise,
    /// so a partial detection never collapses into a bare "FAILED" — that formatting hid
    /// how often the model found two of three keypoints, and how far off the third was.</summary>
    private static string FormatTriple(float t, float m, float h, float mean)
    {
        string tTxt = float.IsNaN(t) ? "miss" : t.ToString("F1");
        string mTxt = float.IsNaN(m) ? "miss" : m.ToString("F1");
        string hTxt = float.IsNaN(h) ? "miss" : h.ToString("F1");
        string meanTxt = float.IsNaN(mean) ? "no detections" : $"mean {mean:F2}";
        return $"t={tTxt} m={mTxt} h={hTxt} → {meanTxt}";
    }

    /// <summary>
    /// Run inference on the preprocessed RT and compute pixel error against
    /// ground-truth labels for all 3 keypoints (tip, mid, hinge).
    /// </summary>
    /// <param name="flippedV">Whether the preprocess shader applied V-flip.
    /// When flippedV=true, heatmap Y=0 corresponds to the BOTTOM of the
    /// original image, so the mapping to image pixels must compensate.</param>
    private static (float tipErr, float midErr, float hingeErr, float modelAngleDeg) InferAndScore(
        out float normDisagreePx,
        Worker worker, RenderTexture preprocessRT,
        float gtTipX, float gtTipY, float gtMidX, float gtMidY,
        float gtHingeX, float gtHingeY,
        bool flippedV)
    {
        normDisagreePx = float.NaN;

        // ── Sentis inference ────────────────────────────────────
        using (var inputTensor = new Tensor<float>(
            new TensorShape(1, 3, ModelInputSize, ModelInputSize)))
        {
            TextureConverter.ToTensor(preprocessRT, inputTensor, new TextureTransform());
            if (!s_ModelHasViewInput)
                worker.Schedule(inputTensor);
            else
            {
                // Keypoint scoring only: feed the all-zero "view not valid" vector, which
                // the model was trained to handle (view dropout).
                using var view = new Tensor<float>(new TensorShape(1, ModelViewFeatures.Length),
                    new float[ModelViewFeatures.Length]);
                worker.SetInput("image", inputTensor);
                worker.SetInput(ModelViewFeatures.InputName, view);
                worker.Schedule();
            }
        }

        // The angle head is what actually drives tracking now: with the direct-angle path
        // enabled, HingeAngleEstimator emits angle_degrees and never runs the reprojection
        // solver. Scoring only keypoints would leave the load-bearing output unmeasured.
        // Peeked BEFORE the heatmap tensor is disposed-of below, since both alias worker
        // state that a second Schedule would invalidate.
        float modelAngleDeg = float.NaN;
        var angleTensor = worker.PeekOutput(AngleOutputName) as Tensor<float>;
        if (angleTensor != null)
        {
            using (var cpuAngle = angleTensor.ReadbackAndClone())
            {
                if (cpuAngle.shape.length > 0) modelAngleDeg = cpuAngle[0];
            }
        }

        // The coordinate head's own keypoint estimate, shape (1,3,2). angle_head is
        // "coordinate", so angle_degrees is DERIVED from this — which makes it an internal
        // consistency reference for the angle that needs no geometry, no base pose and no
        // anchor. If the head is confidently wrong about the angle, this should disagree
        // with the heatmap peaks, whose accuracy is independently established (PCK@5 0.934).
        float[] kpNorm = null;
        var normTensor = worker.PeekOutput(KeypointsNormOutputName) as Tensor<float>;
        if (normTensor != null)
        {
            using (var cpuNorm = normTensor.ReadbackAndClone())
            {
                if (cpuNorm.shape.length >= 6)
                {
                    kpNorm = new float[6];
                    for (int i = 0; i < 6; i++) kpNorm[i] = cpuNorm[i];
                }
            }
        }

        using (var outputTensor = worker.PeekOutput(HeatmapOutputName) as Tensor<float>)
        {
            if (outputTensor == null) return (float.NaN, float.NaN, float.NaN, modelAngleDeg);

            var shape = outputTensor.shape;
            if (shape.rank != 4 || shape[1] != 3)
            {
                Debug.LogWarning($"[SelfTest] Unexpected output shape: ({shape[0]},{shape[1]},{shape[2]},{shape[3]}), expected 3 channels");
                return (float.NaN, float.NaN, float.NaN, modelAngleDeg);
            }

            var cpu = outputTensor.ReadbackAndClone();
            float[] hmData = new float[cpu.shape.length];
            for (int i = 0; i < hmData.Length; i++) hmData[i] = cpu[i];
            cpu.Dispose();

            int hmLen = HeatmapSize * HeatmapSize;

            // Channel 0: forearm_tip, Channel 1: forearm_mid, Channel 2: elbow_hinge
            ForearmKeypointDetector.ExtractPeakStatic(
                hmData, 0 * hmLen, hmLen, HeatmapSize,
                out float tipHmX, out float tipHmY, out float tipConf);
            ForearmKeypointDetector.ExtractPeakStatic(
                hmData, 1 * hmLen, hmLen, HeatmapSize,
                out float midHmX, out float midHmY, out float midConf);
            ForearmKeypointDetector.ExtractPeakStatic(
                hmData, 2 * hmLen, hmLen, HeatmapSize,
                out float hingeHmX, out float hingeHmY, out float hingeConf);

            // Per-keypoint, deliberately. This used to discard the WHOLE image unless all
            // three peaks cleared the threshold, so one missed keypoint printed as
            // "FAILED" and the summary then averaged only the survivors — a
            // survivor-biased mean over a sample it never reported. A missed keypoint and
            // a badly-placed one are different failures; keep them separable.
            const float MinPeakConf = 0.01f;

            // ── Map heatmap coords → image pixel coords ─────────
            float scale = (float)ModelInputSize / HeatmapSize; // 192/48 = 4

            float tipImgX = tipHmX * scale;
            float tipImgY = flippedV
                ? ModelInputSize - tipHmY * scale
                : tipHmY * scale;

            float midImgX = midHmX * scale;
            float midImgY = flippedV
                ? ModelInputSize - midHmY * scale
                : midHmY * scale;

            float hingeImgX = hingeHmX * scale;
            float hingeImgY = flippedV
                ? ModelInputSize - hingeHmY * scale
                : hingeHmY * scale;

            float tipErr = tipConf < MinPeakConf ? float.NaN : Mathf.Sqrt(
                (tipImgX - gtTipX) * (tipImgX - gtTipX) +
                (tipImgY - gtTipY) * (tipImgY - gtTipY));
            float midErr = midConf < MinPeakConf ? float.NaN : Mathf.Sqrt(
                (midImgX - gtMidX) * (midImgX - gtMidX) +
                (midImgY - gtMidY) * (midImgY - gtMidY));
            float hingeErr = hingeConf < MinPeakConf ? float.NaN : Mathf.Sqrt(
                (hingeImgX - gtHingeX) * (hingeImgX - gtHingeX) +
                (hingeImgY - gtHingeY) * (hingeImgY - gtHingeY));

            // Disagreement between the coordinate head and the heatmap peaks, in 192-space
            // pixels, averaged over the keypoints the heatmap actually found. Scaling is
            // probed rather than assumed: a [0,1] head and a [-1,1] head are both plausible
            // exports, and picking wrong would make every frame look inconsistent. Whichever
            // convention yields the smaller disagreement is the real one — on a model whose
            // peaks are accurate to ~1.75 px the wrong convention is off by ~100 px, so this
            // is not a close call.
            if (kpNorm != null)
            {
                float d01 = NormDisagreementPx(kpNorm, false,
                    tipImgX, tipImgY, midImgX, midImgY, hingeImgX, hingeImgY,
                    tipConf, midConf, hingeConf, MinPeakConf);
                float dSym = NormDisagreementPx(kpNorm, true,
                    tipImgX, tipImgY, midImgX, midImgY, hingeImgX, hingeImgY,
                    tipConf, midConf, hingeConf, MinPeakConf);
                normDisagreePx = float.IsNaN(d01) ? dSym
                    : float.IsNaN(dSym) ? d01
                    : Mathf.Min(d01, dSym);
            }

            return (tipErr, midErr, hingeErr, modelAngleDeg);
        }
    }

    [Serializable]
    private struct LabelMeta
    {
        public int frame_index;
        public float hinge_angle_degrees;
        public CameraPose camera_position;
        public CameraPose camera_rotation;
        public LabelKeypoint[] keypoints;
        public int image_width;
        public int image_height;
        public CropRect crop_rect;
    }

    /// <summary>The runtime crop the frame was captured under. Present in schema-v2 (real)
    /// labels, which store keypoints in full-frame pixels; absent in the legacy 192-crop
    /// synthetic sets, where the image already is the crop.</summary>
    [Serializable]
    private struct CropRect
    {
        public int x;
        public int y;
        public int width;
        public int height;
    }

    [Serializable]
    private struct LabelKeypoint
    {
        public string name;
        public float x;
        public float y;
        public float confidence;
        public bool visible;
    }

    [Serializable]
    private struct CameraPose
    {
        public float x;
        public float y;
        public float z;
        public float w;
    }
}
