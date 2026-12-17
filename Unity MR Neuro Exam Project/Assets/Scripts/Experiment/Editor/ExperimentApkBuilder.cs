using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace Experiment.EditorTools
{
    /// <summary>
    /// Builds ONLY the experiment headset scene as com.unity.anon.mrneuroarm.experiment ("MR Neuro Experiment"),
    /// restoring the production PlayerSettings afterwards. Build Settings scenes are not touched.
    /// Batch: unity run "&lt;project&gt;" -executeMethod Experiment.EditorTools.ExperimentApkBuilder.Build [-apkPath file.apk]
    /// Default output Builds/MRNeuroExperiment_yyyy-MM-dd_HHmm.apk. Exit code 0 on success.
    /// </summary>
    public static class ExperimentApkBuilder
    {
        public const string AppId = "com.unity.anon.mrneuroarm.experiment";
        public const string ProductName = "MR Neuro Experiment";

        [MenuItem("Tools/Experiment/Build Experiment APK")]
        public static void BuildFromMenu() => Run(false);

        public static void Build() => Run(Application.isBatchMode);

        private static void Run(bool exitWhenDone)
        {
            int code = 1;
            string oldId = null, oldProduct = null;
            bool changed = false;
            try
            {
                if (!File.Exists(ExperimentSceneBuilder.TargetScene)) ExperimentSceneBuilder.Build();
                if (EditorUserBuildSettings.activeBuildTarget != BuildTarget.Android &&
                    !EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Android, BuildTarget.Android))
                    throw new InvalidOperationException("Could not switch the active build target to Android.");

                string apk = ArgValue("-buildOutput") ?? ArgValue("-apkPath") ??
                             Path.Combine("Builds", $"MRNeuroExperiment_{DateTime.Now:yyyy-MM-dd_HHmm}.apk");
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(apk)));
                EditorUserBuildSettings.buildAppBundle = false;

                NamedBuildTarget android = NamedBuildTarget.Android;
                oldId = PlayerSettings.GetApplicationIdentifier(android);
                oldProduct = PlayerSettings.productName;
                changed = true;
                PlayerSettings.SetApplicationIdentifier(android, AppId);
                PlayerSettings.productName = ProductName;

                Debug.Log($"[ExperimentApkBuilder] Building {ExperimentSceneBuilder.TargetScene} as {AppId} -> {apk}");
                BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
                {
                    scenes = new[] { ExperimentSceneBuilder.TargetScene },
                    locationPathName = apk,
                    target = BuildTarget.Android,
                    targetGroup = BuildTargetGroup.Android,
                    options = BuildOptions.None,
                });
                BuildSummary s = report.summary;
                Debug.Log($"[ExperimentApkBuilder] {s.result}: {s.totalErrors} errors, {s.totalWarnings} warnings, " +
                          $"{s.totalSize / (1024f * 1024f):F1} MB, {s.totalTime.TotalMinutes:F1} min -> {Path.GetFullPath(apk)}");
                code = s.result == BuildResult.Succeeded ? 0 : 1;
            }
            catch (Exception e)
            {
                Debug.LogError("[ExperimentApkBuilder] FAILED: " + e);
            }
            finally
            {
                if (changed)
                {
                    PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android, oldId);
                    PlayerSettings.productName = oldProduct;
                    AssetDatabase.SaveAssets();
                }
            }
            if (exitWhenDone) EditorApplication.Exit(code);
        }

        private static string ArgValue(string name)
        {
            string[] args = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(args, name);
            return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
        }
    }
}
