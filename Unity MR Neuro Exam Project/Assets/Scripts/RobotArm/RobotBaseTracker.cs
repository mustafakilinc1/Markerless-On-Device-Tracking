// ──────────────────────────────────────────────────────────────
// RobotBaseTracker.cs
// Copies the Quest 3 controller's world pose (+ calibration
// offsets) to the virtual robot base every frame.
//
// Migrated from ArmView.swift tracking logic &
// getTransformMatrixByOffset().
// ──────────────────────────────────────────────────────────────

using UnityEngine;

/// <summary>
/// Attach to the virtual robot base (the stand-static equivalent).
/// Drag the controller anchor Transform from your XR rig into
/// <see cref="controllerTransform"/>.
///
/// <para><b>XR Interaction Toolkit rig:</b>
///   XR Origin ▸ Camera Offset ▸ Right Controller</para>
/// <para><b>Oculus Integration rig (if installed):</b>
///   OVRCameraRig ▸ TrackingSpace ▸ RightControllerAnchor</para>
///
/// The offset is applied in <b>controller-local space</b>, matching
/// the AVP <c>getTransformMatrixByOffset</c> function: the rotation
/// offset is composed after the controller rotation, and the
/// position offset is rotated by the controller's orientation before
/// being added.
/// </summary>
public class RobotBaseTracker : BaseRobotTracker
{
    // ── Controller Source ────────────────────────────────────────

    [Header("Controller Source")]
    [Tooltip(
        "Drag the controller anchor Transform here.\n" +
        "• XR Origin:     Camera Offset ▸ Right Controller\n" +
        "• OVRCameraRig:  TrackingSpace ▸ RightControllerAnchor")]
    public Transform controllerTransform;

    // ── Calibration Offsets ─────────────────────────────────────


    // ── Runtime ─────────────────────────────────────────────────

    protected override void LateUpdate()
    {
        if (!TryComputeTargetPose(out Vector3 targetPos, out Quaternion targetRot))
            return;

        ApplyPose(targetPos, targetRot);
    }

    /// <summary>
    /// Computes the desired world-space pose for the robot base.
    /// Override in subclasses to change the tracking source.
    /// Returns false when no valid source is available this frame.
    /// </summary>
    protected virtual bool TryComputeTargetPose(out Vector3 targetPos, out Quaternion targetRot)
    {
        targetPos = transform.position;
        targetRot = transform.rotation;

        if (controllerTransform == null)
            return false;

        Quaternion ctrlRot   = controllerTransform.rotation;
        Quaternion offsetRot = Quaternion.Euler(rotationOffset);
        targetRot = ctrlRot * offsetRot;

        targetPos = controllerTransform.position
                  + ctrlRot * positionOffset;

        return true;
    }


    // ── Public helpers (called by CalibrationUIManager) ─────────

}
