using UnityEngine;

/// <summary>
/// The per-frame viewpoint vector fed to the keypoint model's optional second input,
/// "view". C# twin of RobotKeypointTraining/scripts/view_features.py — the two MUST stay
/// identical: training computes the vector from the label fields that the runtime state
/// below was written to (camera_to_world_m, intrinsics, crop_rect, base_pose).
///
///   [ ray_base(3), up_base(3), crop_width / fx, valid ]          Length = 8
///
///   ray_base   unit ray through the CROP CENTRE, in the arm-base frame (rotation only)
///   up_base    the camera's up axis (+Y, image up), in the arm-base frame
///   crop/fx    angular size of the crop
///   valid      1 when computed; all zeros when the base pose is unknown — exactly what
///              training shows the head for "no viewpoint" (view dropout)
///
/// Why: the angle head otherwise sees only the 2D tip/mid/hinge triple, and the same
/// triple comes from different hinge angles at different viewpoints. Phase 0 measured
/// the resulting bias (10-13 deg below 30 deg elevation vs 5 deg at 45-60).
///
/// Pixel conventions are ForearmKeypointDetector.ProjectToFrame's: top-down full-frame
/// pixels, u = X/Z*fx + cx, v = height - (Y/Z*fy + cy), camera +Z forward.
/// Base frame = base ROTATION only; the -1 X mirror lives on the splat visuals, never on
/// the base transform that keypoints and labels are defined in.
/// </summary>
public static class ModelViewFeatures
{
    public const int Length = 8;
    public const string InputName = "view";

    /// <summary>Writes the vector into dst[0..8). Returns false (and writes zeros) when
    /// any input is degenerate.</summary>
    public static bool Compute(Matrix4x4 cameraToWorld, float fx, float fy, float cx, float cy,
        float imageHeight, float cropX, float cropY, float cropW, float cropH,
        Quaternion baseRotation, float[] dst)
    {
        for (int i = 0; i < Length; i++) dst[i] = 0f;
        float qn = Mathf.Sqrt(baseRotation.x * baseRotation.x + baseRotation.y * baseRotation.y
            + baseRotation.z * baseRotation.z + baseRotation.w * baseRotation.w);
        if (!(fx > 0f) || !(fy > 0f) || !(imageHeight > 0f) || !(cropW > 0f) || !(cropH > 0f)
            || float.IsNaN(qn) || qn < 0.5f)
            return false;
        Quaternion q = new Quaternion(baseRotation.x / qn, baseRotation.y / qn,
            baseRotation.z / qn, baseRotation.w / qn);
        Quaternion qInv = Quaternion.Inverse(q);

        float u = cropX + 0.5f * cropW;
        float v = cropY + 0.5f * cropH;
        Vector3 rayCam = new Vector3((u - cx) / fx, ((imageHeight - v) - cy) / fy, 1f).normalized;
        Vector3 rayWorld = cameraToWorld.MultiplyVector(rayCam).normalized;
        Vector3 upWorld = cameraToWorld.MultiplyVector(Vector3.up).normalized;
        if (!IsFinite(rayWorld) || !IsFinite(upWorld)) return false;

        Vector3 rayBase = qInv * rayWorld;
        Vector3 upBase = qInv * upWorld;
        dst[0] = rayBase.x; dst[1] = rayBase.y; dst[2] = rayBase.z;
        dst[3] = upBase.x; dst[4] = upBase.y; dst[5] = upBase.z;
        dst[6] = cropW / fx;
        dst[7] = 1f;
        return true;
    }

    public static bool Compute(Matrix4x4 cameraToWorld, in CameraIntrinsics intr, RectInt crop,
        Quaternion baseRotation, float[] dst)
        => Compute(cameraToWorld, intr.fx, intr.fy, intr.cx, intr.cy, intr.height,
            crop.x, crop.y, crop.width, crop.height, baseRotation, dst);

    static bool IsFinite(Vector3 a)
        => !(float.IsNaN(a.x) || float.IsNaN(a.y) || float.IsNaN(a.z)
             || float.IsInfinity(a.x) || float.IsInfinity(a.y) || float.IsInfinity(a.z));
}
