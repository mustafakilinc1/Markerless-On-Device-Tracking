using System;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

/// <summary>
/// Tools/Calibration/Pull From Headset (adb): copies the per-limb calibration JSON the app wrote on the
/// headset (arm.json / leg.json) into Assets/Resources/Calibration/, where the next build bakes them into
/// the app. That is the "permanently write on the app" step.
/// </summary>
public static class LimbCalibrationPull
{
    private const string Dest = "Assets/Resources/Calibration";

    [MenuItem("Tools/Calibration/Pull From Headset (adb)")]
    public static void Pull()
    {
        // Only the two limb files are baked; the folder on the headset also holds vision
        // calibration fits and CSVs that must not end up in Resources (and in every build).
        bool any = false;
        foreach (var limb in new[] { "arm", "leg" })
            any |= PullOne(limb);
        if (!any) Debug.LogWarning("[LimbCalibrationPull] Nothing pulled. Save calibration on the headset first (Save button, ALIGN, or key F5).");
        AssetDatabase.Refresh();
        foreach (var f in new[] { "arm", "leg" })
            if (File.Exists($"{Dest}/{f}.json")) Debug.Log($"[LimbCalibrationPull] baked {f}.json present (rebuild the app to include it).");
    }

    private static bool PullOne(string limb)
    {
        string pkg = PlayerSettings.applicationIdentifier;
        string src = $"/sdcard/Android/data/{pkg}/files/calibration/{limb}.json";
        Directory.CreateDirectory(Dest);
        string adb = FindAdb();
        string args = $"pull \"{src}\" \"{Path.GetFullPath(Path.Combine(Dest, limb + ".json"))}\"";
        try
        {
            var psi = new ProcessStartInfo(adb, args)
            {
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, RedirectStandardError = true,
            };
            using var p = Process.Start(psi);
            string o = p.StandardOutput.ReadToEnd(), e = p.StandardError.ReadToEnd();
            if (!p.WaitForExit(30000)) { try { p.Kill(); } catch { } Debug.LogError("[LimbCalibrationPull] adb timed out (kill a wedged adb server?)."); return false; }
            if (p.ExitCode != 0) { Debug.LogWarning($"[LimbCalibrationPull] {limb}.json not pulled ({p.ExitCode}): {e}{o}\n  {adb} {args}"); return false; }
            Debug.Log($"[LimbCalibrationPull] {o.Trim()} -> {Dest}");
            return true;
        }
        catch (Exception ex) { Debug.LogError($"[LimbCalibrationPull] Could not run '{adb}': {ex.Message}"); return false; }
    }

    private static string FindAdb()
    {
        string exe = Application.platform == RuntimePlatform.WindowsEditor ? "adb.exe" : "adb";
        foreach (var root in new[] { Environment.GetEnvironmentVariable("ANDROID_HOME"), Environment.GetEnvironmentVariable("ANDROID_SDK_ROOT"), EditorPrefs.GetString("AndroidSdkRoot", "") })
        {
            if (string.IsNullOrEmpty(root)) continue;
            string c = Path.Combine(root, "platform-tools", exe);
            if (File.Exists(c)) return c;
        }
        return "adb"; // PATH
    }
}
