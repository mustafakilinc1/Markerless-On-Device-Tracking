// ──────────────────────────────────────────────────────────────
// DepthOcclusionSetup.cs
// Configures Meta EnvironmentDepthManager for real-world
// occlusion of Gaussian Splats. Handles runtime setup and
// graceful fallback on unsupported devices.
// ──────────────────────────────────────────────────────────────

using UnityEngine;

#if UNITY_ANDROID && !UNITY_EDITOR
using Meta.XR.EnvironmentDepth;
#endif

public class DepthOcclusionSetup : MonoBehaviour
{
    [Header("Occlusion Mode")]
    [Tooltip("HardOcclusion is cheaper; SoftOcclusion looks smoother but costs more GPU.")]
    public OcclusionMode occlusionMode = OcclusionMode.HardOcclusion;

    [Header("Hand Occlusion")]
    [Tooltip("If true, hands will NOT occlude the splats (splat model renders through hands).")]
    public bool removeHands = false;

    [Header("Fallback")]
    [Tooltip("If true and device doesn't support depth, warn but continue silently.")]
    public bool suppressWarnings = false;

    public enum OcclusionMode
    {
        HardOcclusion,
        SoftOcclusion
    }

    public bool IsOcclusionActive
    {
        get
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            var mgr = FindFirstObjectByType<EnvironmentDepthManager>();
            return mgr != null && mgr.enabled;
#else
            return false;
#endif
        }
    }

    private void Start()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        if (!EnvironmentDepthManager.IsSupported)
        {
            if (!suppressWarnings)
                Debug.LogWarning("[DepthOcclusion] Environment Depth not supported on this device. Splats will render without occlusion.");
            return;
        }

        var manager = FindFirstObjectByType<EnvironmentDepthManager>();
        if (manager == null)
        {
            var go = new GameObject("EnvironmentDepthManager");
            manager = go.AddComponent<EnvironmentDepthManager>();
        }

        manager.enabled = true;
        manager.RemoveHands = removeHands;

        switch (occlusionMode)
        {
            case OcclusionMode.HardOcclusion:
                manager.OcclusionShadersMode = OcclusionShadersMode.HardOcclusion;
                break;
            case OcclusionMode.SoftOcclusion:
                manager.OcclusionShadersMode = OcclusionShadersMode.SoftOcclusion;
                break;
        }

        Debug.Log($"[DepthOcclusion] Environment Depth enabled ({occlusionMode}, RemoveHands={removeHands}).");
#else
        if (!suppressWarnings)
            Debug.Log("[DepthOcclusion] Editor/unsupported platform — depth occlusion not active.");
#endif
    }

    private void OnValidate()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        if (!Application.isPlaying) return;

        var manager = FindFirstObjectByType<EnvironmentDepthManager>();
        if (manager == null) return;

        manager.RemoveHands = removeHands;
        manager.OcclusionShadersMode = occlusionMode == OcclusionMode.HardOcclusion
            ? OcclusionShadersMode.HardOcclusion
            : OcclusionShadersMode.SoftOcclusion;
#endif
    }
}
