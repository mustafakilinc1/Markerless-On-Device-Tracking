using System;
using Experiment;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Experiment.EditorTools
{
    /// <summary>
    /// Regenerates Assets/Scenes/Experiment/Experiment Headset.unity: a copy of the production Virtual
    /// Patient scene plus an ExperimentRig object. Never hand-edit the result; rebuild it.
    /// Batch: unity run "&lt;project&gt;" -executeMethod Experiment.EditorTools.ExperimentSceneBuilder.BuildBatch
    /// </summary>
    public static class ExperimentSceneBuilder
    {
        public const string SourceScene = "Assets/Scenes/MR Trainer 3DGS Virtual Patient.unity";
        public const string TargetScene = "Assets/Scenes/Experiment/Experiment Headset.unity";

        [MenuItem("Tools/Experiment/Rebuild Headset Scene")]
        public static void BuildFromMenu()
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            Build();
        }

        public static void BuildBatch()
        {
            int code = 1;
            try { Build(); code = 0; }
            catch (Exception e) { Debug.LogError("[ExperimentSceneBuilder] FAILED: " + e); }
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }

        public static void Build()
        {
            if (!System.IO.File.Exists(SourceScene)) throw new InvalidOperationException("missing " + SourceScene);
            if (!AssetDatabase.IsValidFolder("Assets/Scenes/Experiment"))
                AssetDatabase.CreateFolder("Assets/Scenes", "Experiment");
            if (System.IO.File.Exists(TargetScene)) AssetDatabase.DeleteAsset(TargetScene);
            if (!AssetDatabase.CopyAsset(SourceScene, TargetScene))
                throw new InvalidOperationException("could not copy the VP scene");
            AssetDatabase.Refresh();

            var scene = EditorSceneManager.OpenScene(TargetScene, OpenSceneMode.Single);
            var rig = new GameObject("ExperimentRig");
            rig.AddComponent<ExperimentBridge>();
            rig.AddComponent<ExperimentLuminanceProbe>();
            rig.AddComponent<ExperimentSnapshots>();
            rig.AddComponent<ExperimentHud>();
            EditorSceneManager.MarkSceneDirty(scene);
            if (!EditorSceneManager.SaveScene(scene)) throw new InvalidOperationException("could not save " + TargetScene);
            Debug.Log("[ExperimentSceneBuilder] Wrote " + TargetScene);
        }
    }
}
