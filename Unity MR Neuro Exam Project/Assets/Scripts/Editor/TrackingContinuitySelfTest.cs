using System;
using System.Reflection;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Regression check for the headset failure where detector keypoints continued but
/// the rendered hinge stopped when spatial-anchor validity flickered.
/// </summary>
public static class TrackingContinuitySelfTest
{
    [MenuItem("MR Trainer/Run Tracking Continuity Self-Test")]
    public static void Run()
    {
        var host = new GameObject("__TrackingContinuitySelfTest__");
        host.SetActive(false);

        try
        {
            var fusion = host.AddComponent<KalmanPoseFusion>();

            SetPrivate(fusion, "_visionTrackingEnabled", true);
            SetPrivate(fusion, "_anchorSmoothInit", false);
            Require(!fusion.IsTracking,
                "Fusion reported a usable pose before any valid anchor pose was received.");

            // Once seeded, KalmanPoseFusion coasts through temporary live-anchor loss.
            // IsTracking must describe that usable fused state, rather than the current
            // RobotBaseAnchorTracker.IsPoseValid bit that may flicker for one frame.
            SetPrivate(fusion, "_anchorSmoothInit", true);
            Require(fusion.IsTracking,
                "A seeded fused pose became unusable during an anchor-validity gap.");

            SetPrivate(fusion, "_visionTrackingEnabled", false);
            Require(!fusion.IsTracking,
                "Fusion remained active after vision tracking was switched off.");

            Debug.Log("[TrackingContinuitySelfTest] PASS: a seeded fused pose remains usable " +
                "through transient anchor-validity loss and stops when vision is disabled.");
        }
        finally
        {
            UnityEngine.Object.DestroyImmediate(host);
        }
    }

    private static void SetPrivate<T>(T target, string fieldName, object value)
    {
        FieldInfo field = typeof(T).GetField(
            fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
        if (field == null)
            throw new MissingFieldException(typeof(T).FullName, fieldName);
        field.SetValue(target, value);
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException($"[TrackingContinuitySelfTest] FAIL: {message}");
    }
}
