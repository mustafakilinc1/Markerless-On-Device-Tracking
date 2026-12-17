using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

/// <summary>
/// Batch-mode Quest APK build of the scenes enabled in Build Settings (the Virtual Patient scene).
/// CLI: unity build "&lt;project&gt;" --target Android --execute-method HeadsetApkBuilder.Build
/// Optional: --output-path (arrives as -buildOutput) or -apkPath &lt;path&gt; (default Builds/MRNeuroVP_&lt;yyyy-MM-dd&gt;.apk).
/// Exits 0 on success, 1 on failure, so the CLI reports the result.
/// </summary>
public static class HeadsetApkBuilder
{
    [MenuItem("Tools/Build/Quest APK (Build Settings scenes)")]
    public static void BuildFromMenu() => Run(exitWhenDone: false);

    public static void Build() => Run(exitWhenDone: Application.isBatchMode);

    private static void Run(bool exitWhenDone)
    {
        int code = 1;
        try
        {
            string[] scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray();
            if (scenes.Length == 0) throw new InvalidOperationException("No scenes enabled in Build Settings.");

            if (EditorUserBuildSettings.activeBuildTarget != BuildTarget.Android &&
                !EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Android, BuildTarget.Android))
                throw new InvalidOperationException("Could not switch the active build target to Android.");

            string apk = ArgValue("-buildOutput") ?? ArgValue("-apkPath") ??Path.Combine("Builds", $"MRNeuroVP_{DateTime.Now:yyyy-MM-dd}.apk");
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(apk)));
            EditorUserBuildSettings.buildAppBundle = false;

            Debug.Log($"[HeadsetApkBuilder] Building {string.Join(", ", scenes)} → {apk}");
            BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = scenes,
                locationPathName = apk,
                target = BuildTarget.Android,
                targetGroup = BuildTargetGroup.Android,
                options = BuildOptions.None,
            });
            BuildSummary s = report.summary;
            Debug.Log($"[HeadsetApkBuilder] {s.result}: {s.totalErrors} errors, {s.totalWarnings} warnings, " +
                      $"{s.totalSize / (1024f * 1024f):F1} MB, {s.totalTime.TotalMinutes:F1} min → {Path.GetFullPath(apk)}");
            code = s.result == BuildResult.Succeeded ? 0 : 1;
        }
        catch (Exception e)
        {
            Debug.LogError($"[HeadsetApkBuilder] FAILED: {e}");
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
