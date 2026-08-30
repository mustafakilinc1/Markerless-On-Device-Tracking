// ──────────────────────────────────────────────────────────────
// KabschSolver.cs
// Computes the optimal rigid-body transformation (rotation +
// translation) that minimises RMS error between two sets of
// corresponding 3D points.
//
// Source: https://github.com/zalo/MathUtilities
// Algorithm: Muller et al. 2016, "Stable Rotation Decomposition"
//            RWTH Aachen — iterative quaternion torque method.
//
// Notes:
//   - solveScale = false (1 Unity unit = 1 meter real-world).
//   - Iterative rotation extraction converges in ≤ 9 steps.
// ──────────────────────────────────────────────────────────────

using UnityEngine;

public static class KabschSolver
{
    /// <summary>
    /// Compute the optimal rigid transform from sourcePoints to
    /// targetPoints, minimising least-squares error.
    /// </summary>
    /// <param name="sourcePoints">Virtual / model-space points.</param>
    /// <param name="targetPoints">Real-world tracked points.  Vector4.w
    ///   is the per-point weight (set to 1.0 for unweighted).</param>
    /// <param name="solveRotation">Include rotation in the fit.</param>
    /// <param name="solveScale">Include uniform scale in the fit.
    ///   (Usually false — real-world metre = Unity unit.)</param>
    /// <returns>4×4 transform mapping source to target.</returns>
    public static Matrix4x4 SolveKabsch(
        Vector3[] sourcePoints,
        Vector4[] targetPoints,
        bool solveRotation = true,
        bool solveScale = false)
    {
        var quatBasis = new Vector3[3];
        var dataCovariance = new Vector3[3];
        var optimalRotation = Quaternion.identity;
        float scaleRatio = 1f;

        if (sourcePoints.Length != targetPoints.Length)
            return Matrix4x4.identity;

        // ── Centroids ─────────────────────────────────────────
        Vector3 sourceCentroid = Vector3.zero;
        Vector3 targetCentroid = Vector3.zero;
        for (int i = 0; i < sourcePoints.Length; i++)
        {
            sourceCentroid += sourcePoints[i];
            targetCentroid += new Vector3(targetPoints[i].x, targetPoints[i].y, targetPoints[i].z);
        }
        sourceCentroid /= sourcePoints.Length;
        targetCentroid /= sourcePoints.Length;

        // ── Uniform scale (optional) ──────────────────────────
        if (solveScale)
        {
            float inScale = 0f, refScale = 0f;
            for (int i = 0; i < sourcePoints.Length; i++)
            {
                inScale += (sourcePoints[i] - sourceCentroid).magnitude;
                refScale += (new Vector3(targetPoints[i].x, targetPoints[i].y, targetPoints[i].z) - targetCentroid).magnitude;
            }
            scaleRatio = refScale / inScale;
        }

        // ── Optimal rotation ──────────────────────────────────
        if (solveRotation)
        {
            ExtractRotation(
                TransposeMultSubtract(sourcePoints, targetPoints, sourceCentroid, targetCentroid, dataCovariance),
                ref optimalRotation,
                quatBasis);
        }

        // Compose final matrix:  T_target * R * T_source⁻¹
        return Matrix4x4.TRS(targetCentroid, Quaternion.identity, Vector3.one * scaleRatio) *
               Matrix4x4.TRS(Vector3.zero, optimalRotation, Vector3.one) *
               Matrix4x4.TRS(-sourceCentroid, Quaternion.identity, Vector3.one);
    }

    /// <summary>
    /// Compute the mean per-point residual distance after alignment.
    /// Lower is better.  Useful as a calibration quality metric.
    /// </summary>
    public static float MeanResidualDistance(Vector3[] sourcePoints, Vector4[] targetPoints, Matrix4x4 transform)
    {
        if (sourcePoints == null || targetPoints == null || sourcePoints.Length != targetPoints.Length)
            return float.MaxValue;

        float sum = 0f;
        int n = sourcePoints.Length;
        for (int i = 0; i < n; i++)
        {
            Vector3 transformed = transform.MultiplyPoint3x4(sourcePoints[i]);
            sum += (transformed - (Vector3)targetPoints[i]).magnitude;
        }
        return n > 0 ? sum / n : float.MaxValue;
    }

    // ── Iterative quaternion extraction ───────────────────────
    // Iteratively applies torque to the basis using cross products
    // (in place of SVD).  Converges in ≤ 9 iterations.
    private static void ExtractRotation(Vector3[] A, ref Quaternion q, Vector3[] quatBasis)
    {
        for (int iter = 0; iter < 9; iter++)
        {
            q.FillMatrixFromQuaternion(ref quatBasis);
            Vector3 omega = (Vector3.Cross(quatBasis[0], A[0]) +
                             Vector3.Cross(quatBasis[1], A[1]) +
                             Vector3.Cross(quatBasis[2], A[2])) *
                            (1f / Mathf.Abs(Vector3.Dot(quatBasis[0], A[0]) +
                                            Vector3.Dot(quatBasis[1], A[1]) +
                                            Vector3.Dot(quatBasis[2], A[2]) + 0.000000001f));

            float w = omega.magnitude;
            if (w < 0.000000001f)
                break;

            q = Quaternion.AngleAxis(w * Mathf.Rad2Deg, omega / w) * q;
            q = Quaternion.Lerp(q, q, 0f); // Normalise; critical for error suppression
        }
    }

    // ── Weighted covariance matrix ────────────────────────────
    // Builds the 3×3 matrix H = Σ w_i · (s_i − sc) · (t_i − tc)ᵀ
    private static Vector3[] TransposeMultSubtract(
        Vector3[] vec1, Vector4[] vec2,
        Vector3 vec1Centroid, Vector3 vec2Centroid,
        Vector3[] covariance)
    {
        for (int i = 0; i < 3; i++)
            covariance[i] = Vector3.zero;

        for (int k = 0; k < vec1.Length; k++)
        {
            Vector3 left = (vec1[k] - vec1Centroid) * vec2[k].w;
            Vector3 right = (new Vector3(vec2[k].x, vec2[k].y, vec2[k].z) - vec2Centroid) * Mathf.Abs(vec2[k].w);

            covariance[0][0] += left[0] * right[0];
            covariance[1][0] += left[1] * right[0];
            covariance[2][0] += left[2] * right[0];
            covariance[0][1] += left[0] * right[1];
            covariance[1][1] += left[1] * right[1];
            covariance[2][1] += left[2] * right[1];
            covariance[0][2] += left[0] * right[2];
            covariance[1][2] += left[1] * right[2];
            covariance[2][2] += left[2] * right[2];
        }

        return covariance;
    }

    /// <summary>
    /// Compute the per-point residual distances after alignment.
    /// Returns an array of distances (same length as sourcePoints).
    /// </summary>
    public static float[] PerPointResiduals(Vector3[] sourcePoints, Vector4[] targetPoints, Matrix4x4 transform)
    {
        if (sourcePoints == null || targetPoints == null || sourcePoints.Length != targetPoints.Length)
            return new float[0];

        float[] residuals = new float[sourcePoints.Length];
        for (int i = 0; i < sourcePoints.Length; i++)
        {
            Vector3 transformed = transform.MultiplyPoint3x4(sourcePoints[i]);
            residuals[i] = (transformed - (Vector3)targetPoints[i]).magnitude;
        }
        return residuals;
    }

    // ── Quaternion → rotation basis vectors ───────────────────
    private static void FillMatrixFromQuaternion(this Quaternion q, ref Vector3[] basis)
    {
        basis[0] = q * Vector3.right;
        basis[1] = q * Vector3.up;
        basis[2] = q * Vector3.forward;
    }
}
