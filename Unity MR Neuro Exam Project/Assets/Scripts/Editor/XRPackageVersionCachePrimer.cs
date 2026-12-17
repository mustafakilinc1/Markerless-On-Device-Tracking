using System.Collections.Generic;
using System.Reflection;
using Unity.XR.CoreUtils.Editor;
using UnityEditor;
using UnityEngine;
using PackageInfo = UnityEditor.PackageManager.PackageInfo;

/// <summary>
/// Prevents the startup freeze in the "Hold on" dialog on
/// StarterAssetsSampleProjectValidation.AddRulesAndRunCheck.
///
/// XR Core Utils' PackageVersionUtility.GetPackageVersion fills its cache on first use with
/// <c>Client.List(...)</c> followed by <c>while (!request.IsCompleted) Thread.Sleep(50);</c> on the
/// main thread, with no timeout. On this editor (6000.3.16f1) the request never reports completion
/// while the main thread sleeps, even though upm.log shows the Package Manager answering within a
/// second, so the editor deadlocks at 0% CPU on every launch.
///
/// This fills that cache before any delayCall runs, using PackageInfo.GetAllRegisteredPackages()
/// (a synchronous, local lookup that makes no Package Manager request), so the blocking path is
/// never taken. XR Core Utils still refreshes the cache asynchronously on its own when it sees a
/// PackageCache error.
/// </summary>
[InitializeOnLoad]
internal static class XRPackageVersionCachePrimer
{
    static XRPackageVersionCachePrimer()
    {
        try
        {
            var field = typeof(PackageVersionUtility).GetField(
                "s_PackageCache", BindingFlags.Static | BindingFlags.NonPublic);
            if (field == null || field.FieldType != typeof(Dictionary<string, PackageVersion>))
            {
                Debug.LogWarning("[XRPackageVersionCachePrimer] PackageVersionUtility.s_PackageCache not found " +
                                 "(XR Core Utils changed?). Startup validation may block on Client.List again.");
                return;
            }

            if (field.GetValue(null) != null)
                return;

            var cache = new Dictionary<string, PackageVersion>();
            foreach (var package in PackageInfo.GetAllRegisteredPackages())
            {
                if (package == null || string.IsNullOrEmpty(package.name) || string.IsNullOrEmpty(package.version))
                    continue;
                cache[package.name] = new PackageVersion(package.version);
            }

            if (cache.Count == 0)
                return; // Leave it null so XR Core Utils falls back to its own (blocking) lookup.

            field.SetValue(null, cache);
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"[XRPackageVersionCachePrimer] Could not prime XR package cache: {e.Message}");
        }
    }
}
