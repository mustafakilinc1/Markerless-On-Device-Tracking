using UnityEngine;

/// <summary>
/// Abstract base for robot base tracking sources (controller or spatial anchors).
/// Provides the common calibration offset fields used by CalibrationUIManager.
/// </summary>
public abstract class BaseRobotTracker : MonoBehaviour
{
    [Header("Calibration Offsets")]
    [Tooltip("XYZ offset from the tracking source to the robot's pivot centre.")]
    public Vector3 positionOffset = Vector3.zero;

    [Tooltip("Euler rotation applied after the source's own rotation.")]
    public Vector3 rotationOffset = Vector3.zero;

    [Header("Smoothing")]
    [Tooltip("Exponential smoothing speed. 0 = instant (no smoothing).")]
    [Range(0f, 50f)]
    public float smoothingSpeed = 0f;

    [Header("User-Relative Repositioning")]
    [Tooltip("Default distance (metres) from the user's head when repositioning in front.")]
    [SerializeField] private float defaultFrontDistance = 1.5f;
    [Tooltip("Height (metres) above the head's horizontal plane for repositioned content.")]
    [SerializeField] private float repositionYOffset = -0.2f;

    protected virtual void LateUpdate() { }

    protected void ApplyPose(Vector3 targetPos, Quaternion targetRot)
    {
        if (smoothingSpeed > 0f && Application.isPlaying)
        {
            float t = 1f - Mathf.Exp(-smoothingSpeed * Time.deltaTime);
            transform.SetPositionAndRotation(
                Vector3.Lerp(transform.position, targetPos, t),
                Quaternion.Slerp(transform.rotation, targetRot, t));
        }
        else
        {
            transform.SetPositionAndRotation(targetPos, targetRot);
        }
    }

    public virtual void ResetOffsets()
    {
        positionOffset = Vector3.zero;
        rotationOffset = Vector3.zero;
    }

    // ── User-Relative Repositioning (Meta Spatial SDK patterns) ─

    /// <summary>
    /// Repositions this object in front of the user's head at the given distance.
    /// Mirrors SplatSample's <c>positionPanelInFrontOfUser(distance)</c>:
    ///   1. Resolves the user's head pose (position + rotation)
    ///   2. Extracts forward direction, flattened to horizontal (Y = 0)
    ///   3. Positions the object at <c>headPos + forward * distance</c>
    ///   4. Rotates the object to face the user (lookRotation on -forward)
    /// </summary>
    public void RepositionInFrontOfUser(float distance)
    {
        var provider = FindFirstObjectByType<CameraFrameProvider>();
        if (provider == null)
        {
            var cam = Camera.main;
            if (cam == null) return;
            RepositionInFrontOfTransform(cam.transform, distance);
            return;
        }

        Pose frontPose = provider.GetPoseInFrontOfHead(distance, repositionYOffset);
        ApplyPose(frontPose.position, frontPose.rotation);
    }

    /// <summary>
    /// Repositions in front of an arbitrary transform (fallback when CameraFrameProvider is unavailable).
    /// </summary>
    public void RepositionInFrontOfTransform(Transform reference, float distance)
    {
        Vector3 forward = reference.forward;
        forward.y = 0f;
        if (forward.sqrMagnitude < 0.0001f) forward = Vector3.forward;
        forward.Normalize();

        Vector3 targetPos = reference.position + forward * distance;
        targetPos.y += repositionYOffset;
        Quaternion targetRot = Quaternion.LookRotation(-forward);

        ApplyPose(targetPos, targetRot);
    }

    /// <summary>
    /// Repositions in front of the user at the default distance.
    /// Call from a controller button or UI to snap the robot base to the user's view.
    /// </summary>
    public void RepositionInFrontOfUser() => RepositionInFrontOfUser(defaultFrontDistance);
}
