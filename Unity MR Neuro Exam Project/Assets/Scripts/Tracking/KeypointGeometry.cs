using UnityEngine;
using GaussianSplatting.Runtime;

/// <summary>
/// Shared 3D keypoint geometry: hinge transforms, splat-bounds → base-local conversion.
/// Used by SparsePoseSolver, KeypointDetector2D, and editor gizmos.
/// </summary>
public static class KeypointGeometry
{
    /// <summary>
    /// Applies hinge rotation to a keypoint in the robot base's local frame.
    /// Base-group keypoints are unchanged; forearm-group keypoints rotate about the pivot.
    /// </summary>
    public static Vector3 ApplyHingeInBaseLocal(
        DetectorKeypoint3D kp,
        float hingeAngleDeg,
        Vector3 hingeLocalPivot,
        Vector3 hingeLocalAxis)
    {
        if (kp.group != KeypointGroup.Forearm)
            return kp.localPosition;

        Quaternion R = Quaternion.AngleAxis(hingeAngleDeg, hingeLocalAxis.normalized);
        Vector3 rel = kp.localPosition - hingeLocalPivot;
        return hingeLocalPivot + (R * rel);
    }

    /// <summary>
    /// World position of a keypoint given the EKF prior pose and hinge angle.
    /// Applies the base transform's world scale so that CAD-measured keypoints
    /// match the rendered 3DGS model when there is a scale offset between them.
    /// </summary>
    public static Vector3 ToWorld(
        DetectorKeypoint3D kp,
        Vector3 priorWorldPos,
        Quaternion priorWorldRot,
        float hingeAngleDeg,
        Vector3 hingeLocalPivot,
        Vector3 hingeLocalAxis,
        Vector3 baseScale)
    {
        return ToWorld(kp, priorWorldPos, priorWorldRot, hingeAngleDeg,
            hingeLocalPivot, hingeLocalAxis, baseScale, Quaternion.identity);
    }

    /// <summary>
    /// World position of a keypoint with an additional calibrated forearm rotation.
    /// The offset is applied after the hinge rotation, matching the rendered transform's
    /// <c>calibratedZero * jointRotation</c> composition. Base-group keypoints remain
    /// fixed because the calibration rotates only the forearm about the hinge pivot.
    /// </summary>
    public static Vector3 ToWorld(
        DetectorKeypoint3D kp,
        Vector3 priorWorldPos,
        Quaternion priorWorldRot,
        float hingeAngleDeg,
        Vector3 hingeLocalPivot,
        Vector3 hingeLocalAxis,
        Vector3 baseScale,
        Quaternion forearmRotationOffsetDelta)
    {
        Vector3 baseLocal = ApplyHingeInBaseLocal(kp, hingeAngleDeg, hingeLocalPivot, hingeLocalAxis);
        if (kp.group == KeypointGroup.Forearm)
        {
            Vector3 relativeToPivot = baseLocal - hingeLocalPivot;
            baseLocal = hingeLocalPivot + forearmRotationOffsetDelta * relativeToPivot;
        }

        // Scale from CAD units → world units (baseTransform.lossyScale accounts for
        // 5–10 % scale mismatches between the 3DGS model and the physical robot).
        if (baseScale != Vector3.one)
            baseLocal = Vector3.Scale(baseLocal, baseScale);
        return priorWorldPos + priorWorldRot * baseLocal;
    }

    /// <summary>
    /// Overload without scale (assumes unit scale, backwards-compatible).
    /// </summary>
    public static Vector3 ToWorld(
        DetectorKeypoint3D kp,
        Vector3 priorWorldPos,
        Quaternion priorWorldRot,
        float hingeAngleDeg,
        Vector3 hingeLocalPivot,
        Vector3 hingeLocalAxis)
    {
        return ToWorld(kp, priorWorldPos, priorWorldRot, hingeAngleDeg,
            hingeLocalPivot, hingeLocalAxis, Vector3.one);
    }

    /// <summary>
    /// Converts a point in Gaussian splat asset space to the robot base's local frame.
    /// </summary>
    public static Vector3 AssetPointToBaseLocal(Vector3 assetPoint, GaussianSplatRenderer renderer, Transform baseTransform)
    {
        Vector3 world = renderer.transform.TransformPoint(assetPoint);
        return baseTransform.InverseTransformPoint(world);
    }

    /// <summary>
    /// Finds the AABB corner of a splat asset that is farthest along a given direction
    /// from a reference point in world space.  Uses dot-product projection, not pure distance,
    /// so the result follows the handle direction rather than whichever axis the asset AABB
    /// is largest in.
    /// </summary>
    public static Vector3 FarthestBoundsCornerAlongDirection(GaussianSplatRenderer renderer, Vector3 referenceWorld, Vector3 direction)
    {
        var asset = renderer.asset;
        if (asset == null) return referenceWorld;

        Vector3 min = asset.boundsMin;
        Vector3 max = asset.boundsMax;
        Vector3 best = referenceWorld;
        float bestDot = float.MinValue;
        Vector3 dir = direction.normalized;

        for (int ix = 0; ix < 2; ix++)
        for (int iy = 0; iy < 2; iy++)
        for (int iz = 0; iz < 2; iz++)
        {
            var corner = new Vector3(ix == 0 ? min.x : max.x, iy == 0 ? min.y : max.y, iz == 0 ? min.z : max.z);
            Vector3 world = renderer.transform.TransformPoint(corner);
            float dot = Vector3.Dot(world - referenceWorld, dir);
            if (dot > bestDot)
            {
                bestDot = dot;
                best = world;
            }
        }
        return best;
    }

    /// <summary>
    /// Farthest AABB corner by pure distance (fallback when direction is unknown).
    /// </summary>
    public static Vector3 FarthestBoundsCornerWorld(GaussianSplatRenderer renderer, Vector3 referenceWorld)
    {
        var asset = renderer.asset;
        if (asset == null) return referenceWorld;

        Vector3 min = asset.boundsMin;
        Vector3 max = asset.boundsMax;
        Vector3 best = referenceWorld;
        float bestDist = 0f;

        for (int ix = 0; ix < 2; ix++)
        for (int iy = 0; iy < 2; iy++)
        for (int iz = 0; iz < 2; iz++)
        {
            var corner = new Vector3(ix == 0 ? min.x : max.x, iy == 0 ? min.y : max.y, iz == 0 ? min.z : max.z);
            Vector3 world = renderer.transform.TransformPoint(corner);
            float d = (world - referenceWorld).sqrMagnitude;
            if (d > bestDist)
            {
                bestDist = d;
                best = world;
            }
        }
        return best;
    }

    /// <summary>
    /// Forearm tip in base-local coordinates, derived from the forearm splat bounds.
    /// Uses the direction from the hinge toward the forearm AABB center as the handle
    /// direction, then finds the AABB corner farthest along that direction.
    /// </summary>
    public static bool TryGetForearmTipBaseLocal(
        Transform baseTransform,
        Transform hingeTransform,
        GaussianSplatRenderer forearmRenderer,
        out Vector3 tipBaseLocal)
    {
        tipBaseLocal = Vector3.zero;
        if (baseTransform == null || hingeTransform == null || forearmRenderer == null || forearmRenderer.asset == null)
            return false;

        // Handle direction: from hinge toward the forearm AABB center — this points along the handle
        Vector3 aabbCenterAsset = (forearmRenderer.asset.boundsMin + forearmRenderer.asset.boundsMax) * 0.5f;
        Vector3 aabbCenterWorld = forearmRenderer.transform.TransformPoint(aabbCenterAsset);
        Vector3 hingePos = hingeTransform.position;
        Vector3 handleDir = (aabbCenterWorld - hingePos).normalized;

        if (handleDir.sqrMagnitude < 0.0001f)
        {
            // Degenerate case — hinge and forearm center coincide; use renderer's +X axis
            handleDir = forearmRenderer.transform.right.normalized;
        }

        Vector3 tipWorld = FarthestBoundsCornerAlongDirection(forearmRenderer, hingePos, handleDir);
        tipBaseLocal = baseTransform.InverseTransformPoint(tipWorld);
        return true;
    }

    /// <summary>
    /// Base-local position of the hinge pivot.
    /// </summary>
    public static Vector3 HingePivotBaseLocal(Transform baseTransform, Transform hingeTransform)
    {
        return baseTransform.InverseTransformPoint(hingeTransform.position);
    }
}
