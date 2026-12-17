using System;
using Experiment;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Experiment.EditorTools
{
    /// <summary>
    /// Regenerates Assets/Scenes/Experiment/Experiment Arm Display.unity: a copy of the 3DGS robot dataset
    /// generation scene with the generator's own generation disabled (component + hand occluders off) and an
    /// ExperimentArmDisplay object that drives it. Never hand-edit the result; rebuild it.
    /// Batch: unity run "&lt;project&gt;" -executeMethod Experiment.EditorTools.ExperimentDisplaySceneBuilder.BuildBatch
    /// </summary>
    public static class ExperimentDisplaySceneBuilder
    {
        public const string SourceScene = "Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity";
        public const string TargetScene = "Assets/Scenes/Experiment/Experiment Arm Display.unity";

        [MenuItem("Tools/Experiment/Rebuild Arm Display Scene")]
        public static void BuildFromMenu()
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            Build();
        }

        public static void BuildBatch()
        {
            int code = 1;
            try { Build(); code = 0; }
            catch (Exception e) { Debug.LogError("[ExperimentDisplaySceneBuilder] FAILED: " + e); }
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }

        public static void Build()
        {
            if (!System.IO.File.Exists(SourceScene)) throw new InvalidOperationException("missing " + SourceScene);
            if (!AssetDatabase.IsValidFolder("Assets/Scenes/Experiment"))
                AssetDatabase.CreateFolder("Assets/Scenes", "Experiment");
            if (System.IO.File.Exists(TargetScene)) AssetDatabase.DeleteAsset(TargetScene);
            if (!AssetDatabase.CopyAsset(SourceScene, TargetScene))
                throw new InvalidOperationException("could not copy the generation scene");
            AssetDatabase.Refresh();

            var scene = EditorSceneManager.OpenScene(TargetScene, OpenSceneMode.Single);
            var gen = UnityEngine.Object.FindFirstObjectByType<SyntheticKeypointDataGenerator>(FindObjectsInactive.Include);
            if (gen == null) throw new InvalidOperationException("no SyntheticKeypointDataGenerator in the source scene");
            if (gen.handOccluders != null) gen.handOccluders.gameObject.SetActive(false);
            gen.enabled = false;   // generation is never started; the display only borrows its fields/methods
            EditorUtility.SetDirty(gen);

            var rig = new GameObject("ExperimentArmDisplay");
            var disp = rig.AddComponent<ExperimentArmDisplay>();
            disp.generator = gen;
            EditorSceneManager.MarkSceneDirty(scene);
            if (!EditorSceneManager.SaveScene(scene)) throw new InvalidOperationException("could not save " + TargetScene);
            Debug.Log("[ExperimentDisplaySceneBuilder] Wrote " + TargetScene);
        }
    }
}
