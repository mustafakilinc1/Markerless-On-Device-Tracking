using System.Collections.Generic;
using System.Text;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Edit-mode checks for <see cref="HingeAngleEstimator.SolveFusedAngle"/> on a synthetic
/// arm (0.28 m forearm hinged about world X) seen by a Quest-like pinhole camera. Each case
/// states the behaviour the fused path exists for: geometry wins where it is well
/// conditioned, the network prior wins where it is not, and one bad keypoint cannot drag
/// the answer far.
/// </summary>
public static class FusedAngleSelfTest
{
    private const float Forearm = 0.28f;
    private static readonly CameraIntrinsics Intr = new CameraIntrinsics
    {
        fx = 865.6f, fy = 865.6f, cx = 634.6f, cy = 478.2f, width = 1280, height = 960,
    };

    private static Vector3 Tip(float deg) => Quaternion.AngleAxis(deg, Vector3.right) * new Vector3(0f, Forearm, 0f);
    private static Vector3 Mid(float deg) => 0.5f * Tip(deg);

    private static Matrix4x4 WorldToCam(Vector3 camPos)
        => Matrix4x4.TRS(camPos, Quaternion.LookRotation(-camPos, Vector3.up), Vector3.one).inverse;

    private static bool Project(Matrix4x4 w2c, float deg, out Vector2 tip, out Vector2 mid)
    {
        bool a = ArcCropSolver.TryProject(Tip(deg), w2c, Intr, out tip);
        bool b = ArcCropSolver.TryProject(Mid(deg), w2c, Intr, out mid);
        return a & b;
    }

    [MenuItem("MR Trainer/Run Fused Angle Self-Test")]
    public static void Run()
    {
        var sb = new StringBuilder("=== Fused angle self-test ===\n");
        int fails = 0;
        var rng = new System.Random(1234);
        float Gauss() // Box–Muller
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            return (float)(System.Math.Sqrt(-2.0 * System.Math.Log(u1)) * System.Math.Cos(2.0 * System.Math.PI * u2));
        }

        // Face-on: camera off the hinge axis, rotation plane well conditioned.
        Matrix4x4 faceOn = WorldToCam(new Vector3(0.45f, 0.15f, -0.1f));
        // Edge-on: camera in the rotation plane, flexion moves toward/away from it.
        Matrix4x4 edgeOn = WorldToCam(new Vector3(0f, 0.25f, -0.5f));

        float Case(string name, Matrix4x4 w2c, float noisePx, float tipOutlierPx,
            bool useKeypoints, float priorErr, float priorSigma, float maxMae, bool expectPriorDominant = false)
        {
            var errs = new List<float>();
            float sigmaSum = 0f;
            int solved = 0;
            for (float truth = -135f; truth <= -5f; truth += 10f)
            {
                Project(w2c, truth, out Vector2 tip, out Vector2 mid);
                tip += new Vector2(Gauss(), Gauss()) * noisePx + new Vector2(tipOutlierPx, 0f);
                mid += new Vector2(Gauss(), Gauss()) * noisePx;
                float prior = priorSigma > 0f ? truth + priorErr : float.NaN;

                if (!HingeAngleEstimator.SolveFusedAngle(
                        (float th, out Vector2 t, out Vector2 m) => Project(w2c, th, out t, out m),
                        tip, useKeypoints ? 3f : 0f, mid, useKeypoints ? 3f : 0f,
                        prior, priorSigma, -140f, 0f,
                        out float est, out float postSigma, out _))
                    continue;
                solved++;
                errs.Add(Mathf.Abs(est - truth));
                sigmaSum += postSigma;
            }
            float mae = 0f;
            foreach (float e in errs) mae += e;
            mae = errs.Count > 0 ? mae / errs.Count : float.NaN;
            float meanSigma = solved > 0 ? sigmaSum / solved : float.NaN;
            bool pass = solved == 14 && mae <= maxMae
                && (!expectPriorDominant || Mathf.Abs(mae - Mathf.Abs(priorErr)) < 0.5f * Mathf.Abs(priorErr) + 1f);
            if (!pass) fails++;
            sb.AppendLine($"  {(pass ? "PASS" : "FAIL")}  {name,-58} MAE {mae,6:F2}° (≤ {maxMae:F1})  σpost {meanSigma,6:F2}°  solved {solved}/14");
            return mae;
        }

        Case("face-on, noiseless, no prior", faceOn, 0f, 0f, true, 0f, 0f, 0.2f);
        Case("face-on, 3 px noise, no prior", faceOn, 3f, 0f, true, 0f, 0f, 1.5f);
        Case("face-on, 3 px noise, prior 15° off (σ 8): geometry wins", faceOn, 3f, 0f, true, 15f, 8f, 2.0f);
        Case("face-on, tip outlier 200 px, prior on truth (σ 8)", faceOn, 3f, 200f, true, 0f, 8f, 4.0f);
        Case("edge-on, 3 px noise, prior 5° off (σ 8): prior holds", edgeOn, 3f, 0f, true, 5f, 8f, 8.0f);
        Case("prior only (no keypoints): returns the prior", faceOn, 0f, 0f, false, 7f, 8f, 7.01f, expectPriorDominant: true);

        sb.AppendLine(fails == 0 ? "RESULT: PASS" : $"RESULT: {fails} FAILED");
        if (fails == 0) Debug.Log(sb.ToString()); else Debug.LogError(sb.ToString());
    }
}
