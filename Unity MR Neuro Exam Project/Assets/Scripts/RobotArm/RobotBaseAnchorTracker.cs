// ──────────────────────────────────────────────────────────────
// RobotBaseAnchorTracker.cs
// Drives the virtual robot base from the four spatial-anchor
// corners managed by SpatialAnchorManager.
//
//   Position / Rotation : Kabsch-optimal 6‑DOF pose from all 4
//                         corners (falls back to centroid+yaw
//                         when fewer than 2 markers are available).
//
// Calibration offsets from CalibrationUIManager are layered on
// top, applied in the base-local frame so the existing UI keeps
// behaving the same way.
// ──────────────────────────────────────────────────────────────

using UnityEngine;

/// <summary>
/// Replacement for <see cref="RobotBaseTracker"/> that uses Meta
/// Spatial Anchors instead of the controller as its source pose.
/// Inherits the public <c>positionOffset</c>, <c>rotationOffset</c>
/// and <c>smoothingSpeed</c> fields so <see cref="CalibrationUIManager"/>
/// works unchanged.
/// </summary>
public class RobotBaseAnchorTracker : BaseRobotTracker
{
    [Header("Spatial Anchor Source")]
    [Tooltip(
        "Manager that owns the four corner spatial anchors.\n" +
        "If left null, RobotBaseAnchorTracker.Instance will be used.")]
    public SpatialAnchorManager anchorManager;

    [Tooltip("If true, the robot base is hidden until all 4 anchors are bound.")]
    public bool hideUntilCalibrated = true;

    [Tooltip("Optional renderers to toggle while waiting for calibration.")]
    public Renderer[] visualsToHide;

    [Tooltip("If true, the tracker only publishes properties and does not apply the pose to its own Transform.")]
    public bool publishOnly = true;

    /// <summary>The latest calculated base position from anchors + calibration offsets.</summary>
    public Vector3 TargetPosition { get; private set; }

    /// <summary>The latest calculated base rotation from anchors + calibration offsets.</summary>
    public Quaternion TargetRotation { get; private set; }

    /// <summary>True when anchors are loaded and pose is valid.</summary>
    public bool IsPoseValid { get; private set; }

    /// <summary>
    /// Anchor-derived base pose WITHOUT the calibration display offsets — i.e.
    /// where the PHYSICAL robot base actually is.
    ///
    /// <see cref="TargetPosition"/>/<see cref="TargetRotation"/> add
    /// <c>positionOffset</c>/<c>rotationOffset</c>, which exist to place the
    /// rendered splat avatar where the operator wants to SEE it — including
    /// deliberately beside the real arm. Anything doing camera-ray geometry
    /// against the real arm (HingeAngleEstimator's pivot, its ray-admission and
    /// triangulation gates) must use this raw pose instead, or the display
    /// offset is silently interpreted as physical displacement.
    /// </summary>
    public Vector3 RawAnchorPosition { get; private set; }

    /// <inheritdoc cref="RawAnchorPosition"/>
    public Quaternion RawAnchorRotation { get; private set; }

    private bool _everValid;

    protected override void LateUpdate()
    {
        SpatialAnchorManager mgr = anchorManager != null ? anchorManager : SpatialAnchorManager.Instance;

        bool valid = mgr != null && mgr.HasValidPose;
        IsPoseValid = valid;

        if (hideUntilCalibrated && visualsToHide != null && valid != _everValid)
        {
            foreach (var r in visualsToHide)
                if (r != null) r.enabled = valid;
            _everValid = valid;
        }

        if (!valid) return;

        // ── Anchor-derived base pose (Kabsch-optimal) ──────────
        if (!mgr.GetKabschPose(out Vector3 basePos, out Quaternion baseRot))
            return;

        // ── Apply calibration offsets in base-local space ──────
        Quaternion offsetRot = Quaternion.Euler(rotationOffset);
        Quaternion targetRot = baseRot * offsetRot;

        Vector3 targetPos = basePos + baseRot * positionOffset;

        // Raw (physical) pose — published before the display offsets are layered on.
        RawAnchorPosition = basePos;
        RawAnchorRotation = baseRot;

        TargetPosition = targetPos;
        TargetRotation = targetRot;

        if (!publishOnly)
        {
            ApplyPose(targetPos, targetRot);
        }
    }

}
