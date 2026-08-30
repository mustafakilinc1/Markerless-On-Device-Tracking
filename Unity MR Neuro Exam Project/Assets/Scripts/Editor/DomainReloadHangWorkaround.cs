using UnityEditor;
using UnityEngine;

/// <summary>
/// Defers the post-startup domain reload past OpenXR/Meta native-plugin churn that
/// deadlocks Unity 6000.3 on this project (stuck at "Begin MonoManager ReloadAssembly").
/// Only runs once per Editor session so normal script reloads stay responsive afterward.
/// </summary>
[InitializeOnLoad]
internal static class DomainReloadHangWorkaround
{
    private const string SessionKey = "DomainReloadHangWorkaround.Armed";
    private const double LockDurationSeconds = 45.0;

    private static double _unlockTime;
    private static bool _locked;

    static DomainReloadHangWorkaround()
    {
        if (SessionState.GetBool(SessionKey, false))
            return;

        EditorApplication.delayCall += BeginDeferredReloadWindow;
    }

    private static void BeginDeferredReloadWindow()
    {
        if (_locked || SessionState.GetBool(SessionKey, false))
            return;

        SessionState.SetBool(SessionKey, true);
        EditorApplication.LockReloadAssemblies();
        _locked = true;
        _unlockTime = EditorApplication.timeSinceStartup + LockDurationSeconds;
        EditorApplication.update += TickUnlock;
        Debug.Log($"[DomainReloadHangWorkaround] Locked assembly reloads for {LockDurationSeconds:0}s to avoid startup deadlock.");
    }

    private static void TickUnlock()
    {
        if (!_locked)
            return;

        if (EditorApplication.timeSinceStartup < _unlockTime)
            return;

        EditorApplication.update -= TickUnlock;
        _locked = false;
        EditorApplication.UnlockReloadAssemblies();
        Debug.Log("[DomainReloadHangWorkaround] Unlocked assembly reloads.");
    }
}
