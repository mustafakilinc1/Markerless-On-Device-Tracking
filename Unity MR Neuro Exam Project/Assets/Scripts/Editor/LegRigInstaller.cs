using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Headless installer for the leg rig (see leg contract). Entry points (all public static, idempotent,
/// log "[LegInstall]"):
///   LegRigInstaller.CreateQuestAssets        Medium-quality leg splat assets (Quest-safe)
///   LegRigInstaller.InstallInOpenScene       install/update arm LimbRig + leg rig in the open scene
///   LegRigInstaller.InstallInRuntimeScenes   same for both runtime scenes, saving them
///   LegRigInstaller.ComputeLegLandmarks      heel/toe landmarks from the foot splat, written into both scenes
///   LegRigInstaller.RunAll                   CreateQuestAssets + InstallInRuntimeScenes
/// </summary>
public static class LegRigInstaller
{
    const string Tag = "[LegInstall] ";

    public const string SceneMain = "Assets/Scenes/MR Trainer 3DGS.unity";
    public const string SceneVp = "Assets/Scenes/MR Trainer 3DGS Virtual Patient.unity";

    const string LegPlyDir = @"C:\data\Leg Scanning\v2\split";
    const string OriginalFolder = "Assets/GaussianAssets/leg_robot";
    const string QuestFolder = "Assets/GaussianAssets/leg_robot_q";
    static readonly string[] AssetNames = { "leg_shank", "leg_foot" };

    // Visuals transform copied from "MR Trainer 3DGS Leg Dataset Generation.unity" (both visuals identical).
    static readonly Vector3 VisualsPos = new Vector3(0.5091276f, 2.4773548f, 0.4073425f);
    static readonly Quaternion VisualsRot = new Quaternion(0.77458173f, 0.145888f, -0.5773891f, 0.21298271f);
    static readonly Vector3 VisualsScale = new Vector3(-1f, 1f, 1f);
    const float LegScale = 0.252f;

    static readonly Vector3 TipKeypoint = new Vector3(-0.0813175f, -0.272166f, 0.8380127f);
    // Fallbacks (leg_unity_params.json) if the landmark computation fails.
    static readonly Vector3 FallbackHeel = new Vector3(-0.006689f, -0.028741f, -0.195398f);

    // ---------------------------------------------------------------- entry points

    public static void RunAll()
    {
        CreateQuestAssets();
        InstallInRuntimeScenes();
    }

    /// <summary>Creates Medium-quality copies of the leg assets under Assets/GaussianAssets/leg_robot_q.</summary>
    public static void CreateQuestAssets()
    {
        try
        {
            var creatorType = FindType("GaussianSplatting.Editor.GaussianSplatAssetCreator");
            if (creatorType == null) throw new Exception("GaussianSplatAssetCreator type not found (package editor assembly not loaded).");

            Directory.CreateDirectory(QuestFolder);
            AssetDatabase.Refresh();

            foreach (var name in AssetNames)
            {
                string outPath = $"{QuestFolder}/{name}.asset";
                var existing = AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>(outPath);
                if (existing != null && existing.posFormat != GaussianSplatAsset.VectorFormat.Float32 && existing.splatCount > 0)
                {
                    Debug.Log($"{Tag}{outPath} already exists (posFormat {existing.posFormat}, {existing.splatCount} splats) - skipping.");
                    continue;
                }

                string ply = Path.Combine(LegPlyDir, name + ".ply");
                if (!File.Exists(ply))
                    throw new FileNotFoundException($"Source PLY not found: {ply}. (Cleaned PLYs; '{name}_raw.ply' is the uncleaned scan and must NOT be used.)");

                var win = ScriptableObject.CreateInstance(creatorType);
                try
                {
                    const BindingFlags F = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
                    SetField(creatorType, win, "m_InputFile", ply.Replace('\\', '/'));
                    SetField(creatorType, win, "m_ImportCameras", false);
                    SetField(creatorType, win, "m_OutputFolder", QuestFolder);
                    var qField = creatorType.GetField("m_Quality", F);
                    if (qField == null) throw new Exception("m_Quality field not found on creator.");
                    qField.SetValue(win, Enum.ToObject(qField.FieldType, 2)); // DataQuality.Medium
                    var apply = creatorType.GetMethod("ApplyQualityLevel", F);
                    var create = creatorType.GetMethod("CreateAsset", F);
                    if (apply == null || create == null) throw new Exception("ApplyQualityLevel/CreateAsset not found on creator.");
                    apply.Invoke(win, null);
                    Debug.Log($"{Tag}Creating Medium asset from {ply} -> {outPath}");
                    create.Invoke(win, null);
                    string err = creatorType.GetField("m_ErrorMessage", F)?.GetValue(win) as string;
                    if (!string.IsNullOrEmpty(err)) throw new Exception($"Creator error for {name}: {err}");
                }
                finally { UnityEngine.Object.DestroyImmediate(win); }

                AssetDatabase.SaveAssets();
                AssetDatabase.Refresh();
                var made = AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>(outPath);
                var orig = AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>($"{OriginalFolder}/{name}.asset");
                if (made == null) throw new Exception($"Asset was not created at {outPath}.");
                Debug.Log($"{Tag}OK {outPath}: {made.splatCount} splats, pos {made.posFormat}, scale {made.scaleFormat}, color {made.colorFormat}, SH {made.shFormat}, " +
                          $"bounds {made.boundsMin:F3}..{made.boundsMax:F3}" +
                          (orig != null ? $" | original: {orig.splatCount} splats bounds {orig.boundsMin:F3}..{orig.boundsMax:F3}" : ""));
                if (orig != null && orig.splatCount != made.splatCount)
                    Debug.LogWarning($"{Tag}Splat count differs from the original asset ({orig.splatCount} vs {made.splatCount}): the existing asset was made from a different PLY!");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"{Tag}CreateQuestAssets failed: {e}");
            throw;
        }
    }

    public static void InstallInRuntimeScenes()
    {
        foreach (var path in new[] { SceneMain, SceneVp })
        {
            try
            {
                var scene = EditorSceneManager.OpenScene(path, OpenSceneMode.Single);
                Debug.Log($"{Tag}=== {path} ===");
                InstallInOpenScene();
                bool ok = EditorSceneManager.SaveScene(scene);
                Debug.Log($"{Tag}Saved {path}: {ok}");
            }
            catch (Exception e)
            {
                Debug.LogError($"{Tag}Install failed for {path}: {e}");
                throw;
            }
        }
    }

    /// <summary>Computes heel/toe landmarks from the foot splat and writes them into both scenes' leg rigs.</summary>
    public static void ComputeLegLandmarks()
    {
        try
        {
            if (!TryComputeLandmarks(out var heel, out var toe)) throw new Exception("Landmark computation failed (see log).");
            foreach (var path in new[] { SceneMain, SceneVp })
            {
                var scene = EditorSceneManager.OpenScene(path, OpenSceneMode.Single);
                var leg = FindLegRig();
                if (leg == null) { Debug.LogWarning($"{Tag}{path}: no leg LimbRig yet (run InstallInRuntimeScenes first)."); continue; }
                leg.proximalLandmarkLocal = heel;
                leg.distalLandmarkLocal = toe;
                leg.proximalLandmarkName = "heel";
                leg.distalLandmarkName = "toe tip";
                EditorUtility.SetDirty(leg);
                EditorSceneManager.MarkSceneDirty(scene);
                Debug.Log($"{Tag}{path}: wrote heel {heel:F4} toe {toe:F4}; saved={EditorSceneManager.SaveScene(scene)}");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"{Tag}ComputeLegLandmarks failed: {e}");
            throw;
        }
    }

    /// <summary>Installs the arm LimbRig, the leg rig and the LimbRigManager into the open scene (no save).</summary>
    public static void InstallInOpenScene()
    {
        var scene = SceneManager.GetActiveScene();

        // ---- arm
        var armBase = FindArmBase();
        if (armBase == null) throw new Exception("Arm base 'GaussianSplatArm' (under 'Level 1') not found in the open scene.");
        var level1 = armBase.parent;
        var armTel = armBase.GetComponentInChildren<TelemetrySplatAvatarController>(true);
        if (armTel == null) armTel = UnityEngine.Object.FindFirstObjectByType<TelemetrySplatAvatarController>(FindObjectsInactive.Include);
        if (armTel == null) throw new Exception("Arm TelemetrySplatAvatarController not found.");
        var armHinge = armTel.splatHingeTransform != null ? armTel.splatHingeTransform : armTel.transform;
        GaussianSplatRenderer armBaseR = null, armDistalR = null;
        foreach (var r in armBase.GetComponentsInChildren<GaussianSplatRenderer>(true))
        {
            if (r.transform.IsChildOf(armHinge)) { if (armDistalR == null) armDistalR = r; }
            else if (armBaseR == null) armBaseR = r;
        }
        if (armBaseR == null || armDistalR == null) throw new Exception("Arm renderers not found (base/distal).");

        string detectorModel = "ft_016";
        var detector = UnityEngine.Object.FindFirstObjectByType<ForearmKeypointDetector>(FindObjectsInactive.Include);
        if (detector != null)
        {
            var p = new SerializedObject(detector).FindProperty("defaultModelName");
            if (p != null && !string.IsNullOrEmpty(p.stringValue)) detectorModel = p.stringValue;
        }

        var armRig = GetOrAdd<LimbRig>(armBase.gameObject);
        armRig.limb = Limb.Arm;
        armRig.captureFromSceneOnAwake = true;
        armRig.baseTransform = armBase;
        armRig.hingeTransform = armHinge;
        armRig.baseRenderer = armBaseR;
        armRig.distalRenderer = armDistalR;
        armRig.telemetry = armTel;
        armRig.proximalLandmarkLocal = new Vector3(0f, 0f, -0.30f);
        armRig.distalLandmarkLocal = new Vector3(0.06f, -1.66f, 0.67f);
        armRig.proximalLandmarkName = "elbow";
        armRig.distalLandmarkName = "wrist";
        armRig.modelName = detectorModel;
        armRig.calibrationProfile = ReadCalibrationProfile(armTel, "final_robot");
        EditorUtility.SetDirty(armRig);
        Debug.Log($"{Tag}Arm LimbRig on '{armBase.name}': hinge '{armHinge.name}', telemetry on '{armTel.name}', model {detectorModel}, profile '{armRig.calibrationProfile}', " +
                  $"renderers base='{armBaseR.name}' distal='{armDistalR.name}'.");

        // ---- leg
        var legBase = level1.Find("LegSplat");
        bool created = false;
        if (legBase == null)
        {
            var go = new GameObject("LegSplat");
            go.layer = armBase.gameObject.layer;
            legBase = go.transform;
            legBase.SetParent(level1, false);
            legBase.localRotation = Quaternion.identity;
            legBase.localScale = Vector3.one * LegScale;
            // Default placement: 0.5 m to the arm base's right (in the stage frame), same height.
            Vector3 world = armBase.position + level1.right * 0.5f;
            legBase.position = world;
            created = true;
            Debug.Log($"{Tag}LegSplat created at stage-local {legBase.localPosition:F3} (world {legBase.position:F3}); reposition with the controllers (LegRigPlacement).");
        }
        else Debug.Log($"{Tag}LegSplat exists at {legBase.localPosition:F3}; keeping its placement.");

        var shankGo = GetOrCreateChild(legBase, "LegSplat Visuals", armBase.gameObject.layer);
        var footHingeGo = GetOrCreateChild(legBase, "LegFoot", armBase.gameObject.layer);
        footHingeGo.transform.localPosition = Vector3.zero;
        footHingeGo.transform.localRotation = Quaternion.identity;
        footHingeGo.transform.localScale = Vector3.one;
        var footGo = GetOrCreateChild(footHingeGo.transform, "LegFoot Visuals", armBase.gameObject.layer);
        foreach (var t in new[] { shankGo.transform, footGo.transform })
        {
            t.localPosition = VisualsPos;
            t.localRotation = VisualsRot;
            t.localScale = VisualsScale;
        }

        var shankAsset = LoadLegAsset("leg_shank");
        var footAsset = LoadLegAsset("leg_foot");
        var shankR = SetupRenderer(shankGo, armBaseR, shankAsset);
        var footR = SetupRenderer(footGo, armDistalR, footAsset);

        // No SplatArmOffsetController on the leg: LegRigPlacement is the only owner of the leg's
        // pose and scale (it rewrites them every LateUpdate), and a second offset controller would
        // be picked up by FindFirstObjectByType<SplatArmOffsetController> (the arm Scale slider).
        var staleOffsets = legBase.GetComponent<SplatArmOffsetController>();
        if (staleOffsets != null) UnityEngine.Object.DestroyImmediate(staleOffsets, true);

        // hinge driver, configured like the generation scene's Forearm controller
        var legTel = GetOrAdd<TelemetrySplatAvatarController>(footHingeGo);
        {
            var so = new SerializedObject(legTel);
            SetObj(so, "splatHingeTransform", footHingeGo.transform);
            SetEnum(so, "splatHingeAxis", 0);        // +X
            SetEnum(so, "avatarElbowAxis", 0);
            SetFloat(so, "angleOffset", 14f);
            SetFloat(so, "angleMultiplier", -1f);
            SetFloat(so, "minAngleLimit", -39.3f);
            SetFloat(so, "maxAngleLimit", 21.7f);
            SetFloat(so, "smoothingFactor", 15f);
            SetBool(so, "bleHingeDriveEnabled", false);
            SetFloat(so, "bleStaleTimeout", 1f);
            SetBool(so, "simulateInEditor", true);
            SetFloat(so, "simulatedAngle", 0f);
            SetString(so, "calibrationProfile", "leg");
            so.ApplyModifiedPropertiesWithoutUndo();
        }

        var legRig = GetOrAdd<LimbRig>(legBase.gameObject);
        legRig.limb = Limb.Leg;
        legRig.captureFromSceneOnAwake = false;
        legRig.baseTransform = legBase;
        legRig.hingeTransform = footHingeGo.transform;
        legRig.baseRenderer = shankR;
        legRig.distalRenderer = footR;
        legRig.telemetry = legTel;
        legRig.keypoints = new[]
        {
            new DetectorKeypoint3D { name = "elbow_pivot", localPosition = Vector3.zero, group = KeypointGroup.Base, minConfidence = 0.25f },
            new DetectorKeypoint3D { name = "forearm_tip", localPosition = TipKeypoint, group = KeypointGroup.Forearm, minConfidence = 0.25f },
        };
        legRig.hingeLocalPivot = Vector3.zero;
        legRig.hingeLocalAxis = Vector3.right;
        legRig.hingeMinAngle = -39.3f;
        legRig.hingeMaxAngle = 21.7f;
        legRig.hingeRangeDeg = new Vector2(-39.3f, 21.7f);
        legRig.physicalDistalLengthM = 0.223f;
        legRig.modelName = "synth_019";
        legRig.calibrationProfile = "leg";
        legRig.proximalLandmarkName = "heel";
        legRig.distalLandmarkName = "toe tip";
        if (TryComputeLandmarks(out var heel, out var toe))
        {
            legRig.proximalLandmarkLocal = heel;
            legRig.distalLandmarkLocal = toe;
        }
        else
        {
            legRig.proximalLandmarkLocal = FallbackHeel;
            legRig.distalLandmarkLocal = TipKeypoint;
            Debug.LogWarning($"{Tag}Using fallback landmarks heel {FallbackHeel:F4} toe {TipKeypoint:F4}.");
        }
        EditorUtility.SetDirty(legRig);

        // placement component (workstream C1) by name so this compiles either way
        var placementType = FindType("LegRigPlacement");
        if (placementType != null)
        {
            if (legBase.GetComponent(placementType) == null) legBase.gameObject.AddComponent(placementType);
            Debug.Log($"{Tag}LegRigPlacement present on LegSplat.");
        }
        else Debug.LogWarning($"{Tag}LegRigPlacement type not found - add it manually once workstream C1's file compiles.");

        // ---- manager
        var tracking = FindInScene("Tracking System");
        if (tracking == null) throw new Exception("'Tracking System' object not found.");
        var mgr = GetOrAdd<LimbRigManager>(tracking.gameObject);
        mgr.armRig = armRig;
        mgr.legRig = legRig;
        EditorUtility.SetDirty(mgr);

        EditorUtility.SetDirty(legBase.gameObject);
        EditorSceneManager.MarkSceneDirty(scene);
        Debug.Log($"{Tag}Installed in '{scene.name}' (legCreated={created}): shank asset '{shankAsset?.name}' ({AssetDatabase.GetAssetPath(shankAsset)}), " +
                  $"foot asset '{footAsset?.name}' ({AssetDatabase.GetAssetPath(footAsset)}), LimbRigManager on '{tracking.name}'.");
    }

    // ---------------------------------------------------------------- landmarks

    /// <summary>Heel (back of heel) and toe (tip) in HINGE space from the foot splat positions.</summary>
    static bool TryComputeLandmarks(out Vector3 heel, out Vector3 toe)
    {
        heel = FallbackHeel; toe = TipKeypoint;
        // Prefer the lossless original (Float32) for accuracy; positions are identical in frame to the Quest copy.
        var asset = AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>($"{OriginalFolder}/leg_foot.asset")
                    ?? AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>($"{QuestFolder}/leg_foot.asset");
        if (asset == null) { Debug.LogError($"{Tag}Foot asset not found for landmark computation."); return false; }
        var pos = ReadSplatPositions(asset);
        if (pos == null || pos.Length == 0) { Debug.LogError($"{Tag}Could not decode foot positions."); return false; }

        var m = Matrix4x4.TRS(VisualsPos, VisualsRot, VisualsScale);
        var pts = new List<Vector3>(pos.Length);
        foreach (var p in pos)
        {
            var h = m.MultiplyPoint3x4(p);
            if (float.IsNaN(h.x) || float.IsNaN(h.y) || float.IsNaN(h.z) || float.IsInfinity(h.x) || float.IsInfinity(h.y) || float.IsInfinity(h.z)) continue;
            pts.Add(h);
        }
        if (pts.Count < 100) { Debug.LogError($"{Tag}Too few foot points ({pts.Count})."); return false; }

        var ys = new float[pts.Count];
        for (int i = 0; i < ys.Length; i++) ys[i] = pts[i].y;
        Array.Sort(ys);
        float yLo = Percentile(ys, 0.01f), yHi = Percentile(ys, 0.99f);
        float soleMaxY = yLo + 0.25f * (yHi - yLo);

        var sole = new List<Vector3>();
        foreach (var p in pts) if (p.y <= soleMaxY) sole.Add(p);
        if (sole.Count < 20) { Debug.LogError($"{Tag}Sole region has only {sole.Count} points."); return false; }

        float[] SortedZ(List<Vector3> l) { var z = new float[l.Count]; for (int i = 0; i < z.Length; i++) z[i] = l[i].z; Array.Sort(z); return z; }
        var zSole = SortedZ(sole);
        var zAll = SortedZ(pts);
        float toeZ = Percentile(zSole, 0.995f);
        float heelZ = Percentile(zSole, 0.005f);
        float zRange = Percentile(zSole, 0.99f) - Percentile(zSole, 0.01f);
        float win = Mathf.Max(0.02f, 0.03f * zRange);

        toe = WindowMedian(sole, toeZ, win);
        heel = WindowMedian(sole, heelZ, win);

        Debug.Log($"{Tag}Foot points {pts.Count}/{pos.Length}; hinge-space y range [{yLo:F3},{yHi:F3}], sole y<={soleMaxY:F3} ({sole.Count} pts); " +
                  $"all-foot z 0.5/99.5 pct [{Percentile(zAll, 0.005f):F3},{Percentile(zAll, 0.995f):F3}].");
        Debug.Log($"{Tag}LANDMARKS (hinge space, splat units): heel {heel:F4}  toe tip {toe:F4}");
        Debug.Log($"{Tag}Compare: forearm_tip keypoint {TipKeypoint:F4}  (toe-keypoint delta {(toe - TipKeypoint).magnitude:F3} units = {(toe - TipKeypoint).magnitude * LegScale * 100f:F1} cm at scale {LegScale}); " +
                  $"scan-params heel {FallbackHeel:F4}; heel->toe length {(toe - heel).magnitude:F3} units = {(toe - heel).magnitude * LegScale * 100f:F1} cm.");
        return true;
    }

    static Vector3 WindowMedian(List<Vector3> pts, float z, float halfWin)
    {
        var xs = new List<float>(); var ysl = new List<float>();
        foreach (var p in pts)
            if (Mathf.Abs(p.z - z) <= halfWin) { xs.Add(p.x); ysl.Add(p.y); }
        if (xs.Count == 0) return new Vector3(0f, 0f, z);
        xs.Sort(); ysl.Sort();
        return new Vector3(xs[xs.Count / 2], ysl[ysl.Count / 2], z);
    }

    static float Percentile(float[] sorted, float q)
    {
        if (sorted.Length == 0) return 0f;
        float f = Mathf.Clamp01(q) * (sorted.Length - 1);
        int i = Mathf.FloorToInt(f);
        int j = Mathf.Min(i + 1, sorted.Length - 1);
        return Mathf.Lerp(sorted[i], sorted[j], f - i);
    }

    /// <summary>Asset-space splat centres (same decoding as SplatArmAvatarFollower.ReadSplatPositions).</summary>
    static Vector3[] ReadSplatPositions(GaussianSplatAsset asset)
    {
        if (asset == null || asset.posData == null || asset.splatCount <= 0) return null;
        int count = asset.splatCount;
        var result = new Vector3[count];

        if (asset.posFormat == GaussianSplatAsset.VectorFormat.Float32)
        {
            var f = asset.posData.GetData<float>();
            if (f.Length < count * 3) return null;
            for (int i = 0; i < count; i++) result[i] = new Vector3(f[i * 3], f[i * 3 + 1], f[i * 3 + 2]);
            return result;
        }

        if (asset.chunkData == null) return null;
        var chunks = asset.chunkData.GetData<GaussianSplatAsset.ChunkInfo>();
        var b = asset.posData.GetData<byte>();
        int size = GaussianSplatAsset.GetVectorSize(asset.posFormat);
        if (b.Length < count * size) return null;
        for (int i = 0; i < count; i++)
        {
            int o = i * size;
            Vector3 t;
            switch (asset.posFormat)
            {
                case GaussianSplatAsset.VectorFormat.Norm16:
                    t = new Vector3((b[o] | b[o + 1] << 8) / 65535f, (b[o + 2] | b[o + 3] << 8) / 65535f, (b[o + 4] | b[o + 5] << 8) / 65535f);
                    break;
                case GaussianSplatAsset.VectorFormat.Norm11:
                {
                    uint e = (uint)(b[o] | b[o + 1] << 8 | b[o + 2] << 16 | b[o + 3] << 24);
                    t = new Vector3((e & 2047) / 2047f, ((e >> 11) & 1023) / 1023f, ((e >> 21) & 2047) / 2047f);
                    break;
                }
                default:
                {
                    uint e = (uint)(b[o] | b[o + 1] << 8);
                    t = new Vector3((e & 63) / 63f, ((e >> 6) & 31) / 31f, ((e >> 11) & 31) / 31f);
                    break;
                }
            }
            var c = chunks[i / GaussianSplatAsset.kChunkSize];
            result[i] = new Vector3(Mathf.Lerp(c.posX.x, c.posX.y, t.x),
                                    Mathf.Lerp(c.posY.x, c.posY.y, t.y),
                                    Mathf.Lerp(c.posZ.x, c.posZ.y, t.z));
        }
        return result;
    }

    // ---------------------------------------------------------------- scene helpers

    static GaussianSplatAsset LoadLegAsset(string name)
    {
        var q = AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>($"{QuestFolder}/{name}.asset");
        if (q != null) return q;
        Debug.LogWarning($"{Tag}Quest asset {QuestFolder}/{name}.asset missing - falling back to the VeryHigh Editor-only asset (WILL NOT RENDER ON QUEST). Run CreateQuestAssets.");
        return AssetDatabase.LoadAssetAtPath<GaussianSplatAsset>($"{OriginalFolder}/{name}.asset");
    }

    static GaussianSplatRenderer SetupRenderer(GameObject go, GaussianSplatRenderer template, GaussianSplatAsset asset)
    {
        var r = go.GetComponent<GaussianSplatRenderer>();
        if (r == null) r = go.AddComponent<GaussianSplatRenderer>();
        var src = new SerializedObject(template);
        var dst = new SerializedObject(r);
        var it = src.GetIterator();
        bool enter = true;
        while (it.NextVisible(enter))
        {
            enter = false;
            if (it.name == "m_Script" || it.name == "m_Asset") continue;
            var d = dst.FindProperty(it.propertyPath);
            if (d != null && d.propertyType == it.propertyType) dst.CopyFromSerializedProperty(it);
        }
        var a = dst.FindProperty("m_Asset");
        if (a != null) a.objectReferenceValue = asset;
        dst.ApplyModifiedPropertiesWithoutUndo();
        EditorUtility.SetDirty(r);
        return r;
    }

    static string ReadCalibrationProfile(TelemetrySplatAvatarController tel, string fallback)
    {
        var p = new SerializedObject(tel).FindProperty("calibrationProfile");
        return p != null && !string.IsNullOrEmpty(p.stringValue) ? p.stringValue : fallback;
    }

    static Transform FindArmBase()
    {
        Transform fallback = null;
        foreach (var root in SceneManager.GetActiveScene().GetRootGameObjects())
            foreach (var t in root.GetComponentsInChildren<Transform>(true))
            {
                if (t.name != "GaussianSplatArm") continue;
                if (t.parent != null && t.parent.name == "Level 1") return t;
                if (fallback == null && t.GetComponentInChildren<TelemetrySplatAvatarController>(true) != null) fallback = t;
            }
        return fallback;
    }

    static LimbRig FindLegRig()
    {
        foreach (var r in UnityEngine.Object.FindObjectsByType<LimbRig>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (r.limb == Limb.Leg) return r;
        return null;
    }

    static Transform FindInScene(string name)
    {
        foreach (var root in SceneManager.GetActiveScene().GetRootGameObjects())
        {
            if (root.name == name) return root.transform;
            foreach (var t in root.GetComponentsInChildren<Transform>(true)) if (t.name == name) return t;
        }
        return null;
    }

    static GameObject GetOrCreateChild(Transform parent, string name, int layer)
    {
        var t = parent.Find(name);
        if (t != null) return t.gameObject;
        var go = new GameObject(name) { layer = layer };
        go.transform.SetParent(parent, false);
        return go;
    }

    static T GetOrAdd<T>(GameObject go) where T : Component
    {
        var c = go.GetComponent<T>();
        return c != null ? c : go.AddComponent<T>();
    }

    static Type FindType(string fullName)
    {
        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
        {
            var t = asm.GetType(fullName, false);
            if (t != null) return t;
        }
        return null;
    }

    static void SetField(Type type, object obj, string name, object value)
    {
        var f = type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
        if (f == null) throw new Exception($"Field {name} not found on {type.Name}.");
        f.SetValue(obj, value);
    }

    static void SetFloat(SerializedObject so, string n, float v) { var p = so.FindProperty(n); if (p != null) p.floatValue = v; else Debug.LogWarning($"{Tag}property {n} missing on {so.targetObject.GetType().Name}"); }
    static void SetBool(SerializedObject so, string n, bool v) { var p = so.FindProperty(n); if (p != null) p.boolValue = v; else Debug.LogWarning($"{Tag}property {n} missing on {so.targetObject.GetType().Name}"); }
    static void SetEnum(SerializedObject so, string n, int v) { var p = so.FindProperty(n); if (p != null) p.enumValueIndex = v; else Debug.LogWarning($"{Tag}property {n} missing on {so.targetObject.GetType().Name}"); }
    static void SetString(SerializedObject so, string n, string v) { var p = so.FindProperty(n); if (p != null) p.stringValue = v; else Debug.LogWarning($"{Tag}property {n} missing on {so.targetObject.GetType().Name}"); }
    static void SetObj(SerializedObject so, string n, UnityEngine.Object v) { var p = so.FindProperty(n); if (p != null) p.objectReferenceValue = v; else Debug.LogWarning($"{Tag}property {n} missing on {so.targetObject.GetType().Name}"); }
}
