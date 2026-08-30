using System;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Regression check for the visual hinge prediction path. Run from
/// MR Trainer > Run Hinge Prediction Self-Test.
/// </summary>
public static class HingePredictionSelfTest
{
    [MenuItem("MR Trainer/Run Hinge Prediction Self-Test")]
    public static void Run()
    {
        var ekf = new ErrorStateEKF();
        ekf.Initialize(Vector3.zero, Quaternion.identity, 0f,
            0.1f, 5f, 10f, 30f);

        // First trusted sample establishes a baseline without extrapolating.
        ekf.Predict(0.2f, 0.01f, 1f, 400f);
        ekf.UpdateVisualHinge(10f, 3f);
        Require(Mathf.Abs(ekf.HingeVelocity) < 0.01f,
            "First visual sample extrapolated without a measured trend.");

        // A second sample moving in the same direction establishes velocity.
        ekf.Predict(0.2f, 0.01f, 1f, 400f);
        ekf.UpdateVisualHinge(20f, 3f);

        float learnedVelocity = ekf.HingeVelocity;
        Require(Mathf.Abs(learnedVelocity) > 1f,
            $"Trusted visual update did not retain motion velocity ({learnedVelocity:F2} deg/s).");

        float angleAfterMeasurement = ekf.HingeAngle;
        ekf.Predict(1f / 72f, 0.01f, 1f, 400f);
        Require(ekf.HingeAngle > angleAfterMeasurement,
            "Hinge did not predict forward between visual samples.");

        // An impossible immediate jump is rejected and must not erase valid motion.
        float velocityBeforeOutlier = ekf.HingeVelocity;
        ekf.UpdateVisualHinge(140f, 3f);
        Require(Mathf.Approximately(ekf.HingeVelocity, velocityBeforeOutlier),
            "Rejected visual outlier changed the retained hinge velocity.");

        // One opposite delta is applied as an angle correction but must not
        // immediately reverse prediction and create a visible back-and-forth.
        ekf.UpdateVisualHinge(16f, 3f);
        Require(Mathf.Abs(ekf.HingeVelocity) < 0.01f,
            "Single opposite visual delta immediately reversed prediction.");

        // A stable small change remains inside the motion deadband.
        ekf.UpdateVisualHinge(17f, 3f);
        Require(Mathf.Abs(ekf.HingeVelocity) < 0.01f,
            "Stable visual jitter produced predictive velocity.");

        // Even if editor time does not advance, repeated prediction cannot exceed
        // the 10-degree visual lead bound around the last trusted sample.
        for (int i = 0; i < 240; i++)
            ekf.Predict(1f / 72f, 0.01f, 1f, 400f);

        Require(ekf.HingeAngle <= 27.01f,
            $"Visual prediction exceeded its lead bound ({ekf.HingeAngle:F2} deg).");

        Debug.Log("[HingePredictionSelfTest] PASS: trusted motion predicts between samples, " +
            "outliers preserve motion state, and prediction remains bounded.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException($"[HingePredictionSelfTest] FAIL: {message}");
    }
}
