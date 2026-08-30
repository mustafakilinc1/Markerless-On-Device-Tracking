#if UNITY_EDITOR

using UnityEditor;
using UnityEngine;
using System.IO;
using GaussianSplatting.Runtime;

public class TrainingSetupEditor : Editor
{
    [MenuItem("Window/MR Trainer/Setup Training Scene and Rig")]
    public static void Setup()
    {
        Debug.Log("[TrainingSetup] Beginning setup...");

        // 1. Load or Create TrackingRig
        string rigPath = "Assets/Training/TrackingRig.asset";
        string folderPath = "Assets/Training";
        if (!Directory.Exists(folderPath))
        {
            Directory.CreateDirectory(folderPath);
        }

        TrackingRig rig = AssetDatabase.LoadAssetAtPath<TrackingRig>(rigPath);
        if (rig == null)
        {
            rig = ScriptableObject.CreateInstance<TrackingRig>();
            AssetDatabase.CreateAsset(rig, rigPath);
            Debug.Log($"[TrainingSetup] Created TrackingRig at {rigPath}");
        }

        // Populate defaults on the rig
        rig.PopulateDefaults();

        // Find Scene Objects
        GameObject baseObj = GameObject.Find("GaussianSplatArm");
        if (baseObj == null)
        {
            Debug.LogError("[TrainingSetup] Could not find 'GaussianSplatArm' in the scene!");
            return;
        }

        Transform baseTransform = baseObj.transform;
        GaussianSplatRenderer baseRenderer = baseObj.GetComponent<GaussianSplatRenderer>();
        
        Transform forearmTransform = baseTransform.Find("Forearm");
        if (forearmTransform == null)
        {
            Debug.LogError("[TrainingSetup] Could not find 'Forearm' child under 'GaussianSplatArm'!");
            return;
        }

        GaussianSplatRenderer forearmRenderer = forearmTransform.GetComponent<GaussianSplatRenderer>();
        TelemetrySplatAvatarController hingeController = forearmTransform.GetComponent<TelemetrySplatAvatarController>();

        // Link transforms to rig
        rig.baseTransform = baseTransform;
        rig.forearmTransform = forearmTransform;
        rig.elbowPivotTransform = forearmTransform;
        EditorUtility.SetDirty(rig);
        AssetDatabase.SaveAssets();

        // 2. Find or Create Generator GameObject
        GameObject genObj = GameObject.Find("__DataGenerator__");
        if (genObj == null)
        {
            genObj = new GameObject("__DataGenerator__");
            Debug.Log("[TrainingSetup] Created new '__DataGenerator__' GameObject.");
        }

        SyntheticKeypointDataGenerator generator = genObj.GetComponent<SyntheticKeypointDataGenerator>();
        if (generator == null)
        {
            generator = genObj.AddComponent<SyntheticKeypointDataGenerator>();
            Debug.Log("[TrainingSetup] Added SyntheticKeypointDataGenerator component.");
        }

        // Configure generator properties
        generator.baseRenderer = baseRenderer;
        generator.forearmRenderer = forearmRenderer;
        generator.baseTransform = baseTransform;
        generator.forearmTransform = forearmTransform;
        generator.hingeController = hingeController;
        generator.trackingRig = rig;
        generator.renderCamera = Camera.main != null ? Camera.main : Object.FindFirstObjectByType<Camera>();
        generator.backgroundFolder = @"D:\Unity\RobotKeypointTraining\data\backgrounds";
        generator.outputRoot = @"D:\Unity\RobotKeypointTraining\data";
        generator.totalFrames = 2000;

        EditorUtility.SetDirty(generator);

        // Save scene
        UnityEditor.SceneManagement.EditorSceneManager.MarkSceneDirty(UnityEngine.SceneManagement.SceneManager.GetActiveScene());
        UnityEditor.SceneManagement.EditorSceneManager.SaveScene(UnityEngine.SceneManagement.SceneManager.GetActiveScene());

        Debug.Log("[TrainingSetup] Setup completed successfully! Rig configured and scene saved.");
    }
}

#endif
