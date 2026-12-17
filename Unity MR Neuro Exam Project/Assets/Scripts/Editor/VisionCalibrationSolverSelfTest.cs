using System;
using UnityEditor;
using UnityEngine;

/// <summary>Seeded, scene-free regression suite for BLE-grounded vision calibration.</summary>
public static class VisionCalibrationSolverSelfTest
{
    private const float TruthGain = 1.06f;
    private const float TruthBias = -4.5f;
    private const float TruthTau = 0.045f;
    private const float TruthVisionSigma = 4f;

    private sealed class SyntheticData
    {
        public VisionCalibrationObservation[] Observations;
        public VisionBleSample[] Ble;
    }

    [MenuItem("MR Trainer/Run Vision Calibration Self-Test")]
    public static void Run()
    {
        Execute();
        Debug.Log("[VisionCalibrationSolverSelfTest] PASS: recovery, curved-error recovery, rejection, " +
            "gate-rejected flips, slow sweep, pre-existing gap, serialization, observation contract, " +
            "mapping, and EKF latency sign checks passed.");
    }

    // Command-line/headless entry point: -executeMethod VisionCalibrationSolverSelfTest.RunHeadless
    public static void RunHeadless() => Execute();

    private static void Execute()
    {
        RecoveryAndDeterminism();
        CurvedErrorRecovery();
        NegativeCases();
        GateRejectedFlipsIgnored();
        SlowSweep();
        PreexistingGapIsNotBlamedOnTheCorrection();
        SerializationAndValidation();
        ObservationContract();
        MappingContract();
        EkfLatencySign();
    }

    private static void RecoveryAndDeterminism()
    {
        SyntheticData data = Generate(seed: 73421, gain: TruthGain, bias: TruthBias,
            tau: TruthTau, visionSigma: TruthVisionSigma, blowupFraction: 0.04f,
            trajectory: RichTrajectory);
        VisionCalibrationSolveResult first = Solve(data);
        VisionCalibrationSolveResult second = Solve(Generate(seed: 73421,
            gain: TruthGain, bias: TruthBias, tau: TruthTau,
            visionSigma: TruthVisionSigma, blowupFraction: 0.04f,
            trajectory: RichTrajectory));

        Require(first.Profile.accepted, $"Recovery rejected: {first.Profile.rejection_reason}");
        Require(Mathf.Abs(first.Profile.gain - TruthGain) < 0.03f,
            $"gain {first.Profile.gain:F4}, expected {TruthGain:F4}");
        Require(Mathf.Abs(first.Profile.bias - TruthBias) < 2f,
            $"bias {first.Profile.bias:F3}, expected {TruthBias:F3}");
        Require(Mathf.Abs(first.Profile.latency_offset_sec - TruthTau) < 0.012f,
            $"tau {first.Profile.latency_offset_sec:F4}, expected {TruthTau:F4}");
        Require(Mathf.Abs(first.Profile.noise_std_deg - TruthVisionSigma) < 1.5f,
            $"sigma {first.Profile.noise_std_deg:F3}, expected {TruthVisionSigma:F3}");
        Require(first.Profile.holdout_improvement_fraction >= 0.20f,
            $"holdout improved only {first.Profile.holdout_improvement_fraction:P1}");
        Require(!first.Profile.curve_applied,
            "A purely linear error was given an angle curve; the simpler fit must win ties.");
        Require(BitConverter.SingleToInt32Bits(first.Profile.gain)
                == BitConverter.SingleToInt32Bits(second.Profile.gain)
            && BitConverter.SingleToInt32Bits(first.Profile.bias)
                == BitConverter.SingleToInt32Bits(second.Profile.bias)
            && BitConverter.SingleToInt32Bits(first.Profile.latency_offset_sec)
                == BitConverter.SingleToInt32Bits(second.Profile.latency_offset_sec),
            "Two seeded runs were not bitwise reproducible.");
    }

    /// <summary>
    /// The error shape measured with synth_014 against BLE (raw - truth): about -12 deg near
    /// extension, +19 deg at -90, near 0 at -50 and deep flexion. No gain/bias can remove
    /// it; the per-10-deg curve must, to within the vision noise, across the swept range.
    /// </summary>
    private static void CurvedErrorRecovery()
    {
        SyntheticData data = Generate(seed: 90210, gain: 1f, bias: 0f, tau: TruthTau,
            visionSigma: 2.5f, blowupFraction: 0.03f, trajectory: StopToStopTrajectory,
            visionOf: CurvedVision);
        VisionCalibrationSolveResult result = Solve(data);
        VisionCalibrationProfile p = result.Profile;
        Require(p.accepted, $"Curved error rejected: {p.rejection_reason} / curve: {p.curve_rejection_reason}");
        Require(p.curve_applied, $"Curved error was not given an angle curve (verdict {p.verdict}).");
        // Where the sweep supported the curve it must remove the error; at the thinly swept
        // ends (held constant by design) it must at least not be worse than no correction.
        // The synthetic error has a mathematically sharp V at -90 where the vision angle moves
        // only ~0.55 deg per true deg (local correction gain ~1.8), so samples are thinnest in
        // raw-angle terms exactly there: worst case < 3.5 deg, typical (median) < 1 deg.
        float worst = 0f, worstEdge = 0f;
        var inside = new System.Collections.Generic.List<float>();
        for (float truth = -135f; truth <= -1f; truth += 2f)
        {
            float raw = CurvedVision(truth);
            float error = Mathf.Abs(p.Correct(raw) - truth);
            if (raw >= p.curve_raw_min_deg && raw <= p.curve_raw_max_deg) { worst = Mathf.Max(worst, error); inside.Add(error); }
            else worstEdge = Mathf.Max(worstEdge, error - Mathf.Abs(raw - truth));
        }
        inside.Sort();
        float median = inside.Count > 0 ? inside[inside.Count / 2] : float.NaN;
        Require(inside.Count > 40, $"Curve supported only {inside.Count} of 68 test angles " +
            $"({p.curve_raw_min_deg:F0}..{p.curve_raw_max_deg:F0}).");
        Require(worst < 3.5f && median < 1f, $"Curve left worst {worst:F2}° / median {median:F2}° " +
            $"inside its supported range {p.curve_raw_min_deg:F0}..{p.curve_raw_max_deg:F0}.");
        Require(worstEdge <= 0.5f, $"Curve made the unsupported ends worse than no correction by {worstEdge:F2}°.");
        Require(p.holdout_median_abs_fitted < p.holdout_median_abs_identity * 0.5f,
            $"Curve holdout {p.holdout_median_abs_identity:F1}→{p.holdout_median_abs_fitted:F1}° did not halve the error.");
        Require(Mathf.Abs(p.latency_offset_sec - TruthTau) < 0.02f,
            $"tau {p.latency_offset_sec:F4} with a curved error, expected {TruthTau:F4}");

        string json = JsonUtility.ToJson(p);
        VisionCalibrationProfile back = JsonUtility.FromJson<VisionCalibrationProfile>(json);
        Require(back.curve_applied && back.curve_knots_raw_deg.Length == p.curve_knots_raw_deg.Length
            && Mathf.Approximately(back.Correct(-90f), p.Correct(-90f)),
            "Curve did not survive JSON serialization.");
        Require(VisionBleCalibrationSolver.ValidateProfile(back, out string reason),
            $"Accepted curve profile failed validation: {reason}");
    }

    /// <summary>What the calibration procedure asks for: brisk swings from stop to stop.</summary>
    private static float StopToStopTrajectory(float t)
    {
        float value = -68f + 72f * Mathf.Sin(2f * Mathf.PI * 0.32f * t)
            + 6f * Mathf.Sin(2f * Mathf.PI * 1.3f * t + 0.7f);
        return Mathf.Clamp(value, -138f, -1f);
    }

    private static float CurvedVision(float truth)
    {
        float[] at = { -140f, -130f, -110f, -90f, -70f, -50f, -30f, -10f, 0f };
        float[] err = { 4f, 5f, 13f, 19f, 10f, 3f, -4f, -12f, -12f };
        return truth + VisionAngleCorrection.Interpolate(at, err, truth);
    }

    private static void NegativeCases()
    {
        VisionCalibrationSolveResult tooFew = Solve(Generate(1, TruthGain, TruthBias,
            TruthTau, 4f, 0f, RichTrajectory, durationSec: 12f));
        Require(tooFew.RejectReason == VisionCalibrationRejectReason.TooFewSamples
            || tooFew.RejectReason == VisionCalibrationRejectReason.HoldoutInadequate,
            $"too-few case returned {tooFew.RejectReason}");

        VisionCalibrationSolveResult smallSpan = Solve(Generate(2, TruthGain, TruthBias,
            TruthTau, 4f, 0f, t => -70f + 10f * Mathf.Sin(t * 3f)));
        Require(smallSpan.RejectReason == VisionCalibrationRejectReason.InsufficientSpan,
            $"small-span case returned {smallSpan.RejectReason}");

        VisionCalibrationSolveResult oneWay = Solve(Generate(3, TruthGain, TruthBias,
            TruthTau, 2f, 0f, OneWaySegmentTrajectory));
        Require(oneWay.RejectReason == VisionCalibrationRejectReason.SingleDirectionSweep
            || oneWay.RejectReason == VisionCalibrationRejectReason.ArmTooStill,
            $"one-direction case returned {oneWay.RejectReason}");

        VisionCalibrationSolveResult negative = Solve(Generate(4, -1f, -140f,
            TruthTau, 2f, 0f, RichTrajectory));
        Require(negative.RejectReason == VisionCalibrationRejectReason.NegativeGain,
            $"negative-gain case returned {negative.RejectReason}");
        Require(negative.Profile.rejection_reason.Contains("Flip Direction"),
            "negative-gain message did not name Flip Direction.");

        VisionCalibrationSolveResult implausible = Solve(Generate(5, 1.5f, 0f,
            TruthTau, 2f, 0f, RichTrajectory));
        Require(implausible.RejectReason == VisionCalibrationRejectReason.ImplausibleGain,
            $"implausible-gain case returned {implausible.RejectReason}");

        // Outliers the runtime gates catch are never corrected, so they must not steer the fit.
        // (At 40% the remaining samples fall below minimumFitSamples, a correct TooFewSamples.)
        VisionCalibrationSolveResult flagged = Solve(Generate(6, TruthGain, TruthBias,
            TruthTau, 4f, 0.25f, RichTrajectory));
        Require(flagged.Profile.accepted && Mathf.Abs(flagged.Profile.gain - TruthGain) < 0.05f,
            $"25% gate-rejected outliers were not ignored: {flagged.Profile.verdict} " +
            $"gain {flagged.Profile.gain:F3} ({flagged.Profile.rejection_reason})");

        // Confidently-wrong outliers that pass the gates are what the user would see.
        VisionCalibrationSolveResult unflagged = Solve(Generate(6, TruthGain, TruthBias,
            TruthTau, 4f, 0.40f, RichTrajectory, flagBlowups: false));
        Require(!unflagged.Profile.accepted,
            "40% catastrophic outliers that passed the gates were accepted.");
    }

    /// <summary>
    /// 10/24 device failure: 30–60° flips near full extension that the kp/peak gate rejects.
    /// Fitted, they bent the angle curve non-monotonic; they must be ignored.
    /// </summary>
    private static void GateRejectedFlipsIgnored()
    {
        SyntheticData data = Generate(seed: 4242, gain: 1f, bias: 0f, tau: TruthTau,
            visionSigma: 2.5f, blowupFraction: 0f, trajectory: StopToStopTrajectory,
            visionOf: CurvedVision);
        var random = new System.Random(99);
        int flips = 0;
        for (int i = 0; i < data.Observations.Length; i++)
        {
            float truth = StopToStopTrajectory(data.Observations[i].CaptureTimestamp);
            if (truth < -15f || random.NextDouble() > 0.5) continue;
            data.Observations[i].RawAngleDeg = truth - Uniform(random, 30f, 60f);
            data.Observations[i].RejectReason = HingeAngleEstimator.RejectReason.AngleKeypointMismatch;
            data.Observations[i].PassedEstimatorGates = false;
            data.Observations[i].ScaledConfidence = 0f;
            flips++;
        }
        Require(flips > 40, $"only {flips} flips injected");
        VisionCalibrationProfile p = Solve(data).Profile;
        Require(p.accepted && p.curve_applied,
            $"Curve with {flips} gate-rejected flips was not accepted: {p.rejection_reason} / {p.curve_rejection_reason}");
        float worst = 0f;
        for (float truth = -120f; truth <= -10f; truth += 2f)
        {
            float raw = CurvedVision(truth);
            if (raw < p.curve_raw_min_deg || raw > p.curve_raw_max_deg) continue;
            worst = Mathf.Max(worst, Mathf.Abs(p.Correct(raw) - truth));
        }
        Require(worst < 4f, $"Flips bent the curve: worst {worst:F2}° inside the supported range.");
    }

    /// <summary>A slow sweep cannot identify latency but must still calibrate the angle at tau = 0;
    /// with rejectSlowSweeps it is rejected as before.</summary>
    private static void SlowSweep()
    {
        // "Slow" is relative to minimumRateP90DegPerSec; raising it makes this sweep slow
        // without depending on how BLE noise inflates the rate estimate of a slow trajectory.
        SyntheticData data = Generate(seed: 515, gain: TruthGain, bias: TruthBias, tau: TruthTau,
            visionSigma: 4f, blowupFraction: 0.02f, trajectory: RichTrajectory);
        VisionCalibrationSolveResult slow = VisionBleCalibrationSolver.Solve(data.Observations,
            data.Observations.Length, data.Ble, data.Ble.Length,
            new VisionCalibrationSettings { minimumRateP90DegPerSec = 500f });
        Require(slow.Profile.accepted && Mathf.Abs(slow.Profile.gain - TruthGain) < 0.05f,
            $"Slow sweep was not calibrated: {slow.RejectReason} {slow.Profile.rejection_reason}");
        Require(slow.Profile.latency_offset_sec == 0f && slow.Profile.tau_unidentifiable,
            $"Slow sweep searched latency ({slow.Profile.latency_offset_sec:F3}s).");
        VisionCalibrationSolveResult strict = VisionBleCalibrationSolver.Solve(data.Observations,
            data.Observations.Length, data.Ble, data.Ble.Length,
            new VisionCalibrationSettings { minimumRateP90DegPerSec = 500f, rejectSlowSweeps = true });
        Require(strict.RejectReason == VisionCalibrationRejectReason.ArmTooStill,
            $"rejectSlowSweeps returned {strict.RejectReason}");
    }

    /// <summary>A no-update gap already in the recording must not fail the gap rule; one the
    /// correction creates still must (covered by the stored-profile validation below).</summary>
    private static void PreexistingGapIsNotBlamedOnTheCorrection()
    {
        SyntheticData data = Generate(seed: 7070, gain: TruthGain, bias: TruthBias, tau: TruthTau,
            visionSigma: 4f, blowupFraction: 0.03f, trajectory: RichTrajectory);
        var kept = new System.Collections.Generic.List<VisionCalibrationObservation>();
        foreach (VisionCalibrationObservation o in data.Observations)
            if (o.CaptureTimestamp < 100f || o.CaptureTimestamp > 102.6f) kept.Add(o);
        data.Observations = kept.ToArray();
        VisionCalibrationSolveResult r = Solve(data);
        Require(r.Profile.accepted, $"A 2.6 s gap in the recording failed the fit: {r.RejectReason} {r.Profile.rejection_reason}");
        Require(r.Profile.holdout_identity_max_gap_sec > 2f,
            $"test did not create a gap ({r.Profile.holdout_identity_max_gap_sec:F2}s)");

        var p = new VisionCalibrationProfile
        {
            accepted = true, gain = 1f, noise_std_deg = 5f, holdout_improvement_fraction = 0.5f,
            holdout_p95_abs_identity = 10f, holdout_p95_abs_fitted = 8f,
            holdout_identity_yield = 0.9f, holdout_fitted_yield = 0.9f,
            holdout_signed_bias_identity = 3f, holdout_signed_bias_fitted = 1f,
            holdout_identity_max_gap_sec = 2.6f, holdout_fitted_max_gap_sec = 2.6f,
        };
        Require(VisionBleCalibrationSolver.ValidateProfile(p, out string why),
            $"Stored profile with an unchanged 2.6 s gap failed validation: {why}");
        p.holdout_fitted_max_gap_sec = 4f;
        Require(!VisionBleCalibrationSolver.ValidateProfile(p, out _),
            "Stored profile whose correction lengthened the gap 2.6→4 s passed validation.");
    }


    private static void SerializationAndValidation()
    {
        var profile = new VisionCalibrationProfile
        {
            schema_version = 3,
            accepted = true,
            gain = 1.07f,
            bias = -3.25f,
            latency_offset_sec = 0.055f,
            noise_std_deg = 7.5f,
            holdout_improvement_fraction = 0.42f,
            holdout_p95_abs_identity = 10f,
            holdout_p95_abs_fitted = 8f,
            holdout_identity_yield = 0.9f,
            holdout_fitted_yield = 0.9f,
            holdout_identity_max_gap_sec = 0.5f,
            holdout_fitted_max_gap_sec = 0.5f,
            holdout_signed_bias_identity = 3f,
            holdout_signed_bias_fitted = 1f,
            onnx_sha256 = "distinctive-sha",
            crop_policy_version = "crop-hash",
            ble_revision = 17,
            stage2_complete = true,
            stage2_ratio = 1.23f,
            fit_angle_bin_mae_csv = "1,2,3",
        };
        string json = JsonUtility.ToJson(profile);
        VisionCalibrationProfile roundTrip = JsonUtility.FromJson<VisionCalibrationProfile>(json);
        Require(roundTrip.schema_version == profile.schema_version
            && roundTrip.accepted == profile.accepted
            && roundTrip.gain == profile.gain
            && roundTrip.bias == profile.bias
            && roundTrip.latency_offset_sec == profile.latency_offset_sec
            && roundTrip.noise_std_deg == profile.noise_std_deg
            && roundTrip.onnx_sha256 == profile.onnx_sha256
            && roundTrip.crop_policy_version == profile.crop_policy_version
            && roundTrip.ble_revision == profile.ble_revision
            && roundTrip.stage2_complete == profile.stage2_complete
            && roundTrip.stage2_ratio == profile.stage2_ratio
            && roundTrip.fit_angle_bin_mae_csv == profile.fit_angle_bin_mae_csv,
            "JsonUtility round-trip dropped or changed a profile field.");

        Require(!VisionBleCalibrationSolver.ValidateProfile(
            JsonUtility.FromJson<VisionCalibrationProfile>("{}"), out _),
            "Empty JSON profile was accepted.");
        profile.gain = 9f;
        Require(!VisionBleCalibrationSolver.ValidateProfile(profile, out _), "gain=9 was accepted.");
        profile.gain = -1f;
        Require(!VisionBleCalibrationSolver.ValidateProfile(profile, out _), "negative gain was accepted.");
        profile.gain = 1f; profile.latency_offset_sec = 5f;
        Require(!VisionBleCalibrationSolver.ValidateProfile(profile, out _), "latency=5 was accepted.");
        profile.latency_offset_sec = 0f; profile.schema_version = 2;
        Require(!VisionBleCalibrationSolver.ValidateProfile(profile, out _), "wrong schema was accepted.");
    }

    private static void ObservationContract()
    {
        var gameObject = new GameObject("VisionCalibrationObservationSelfTest")
        {
            hideFlags = HideFlags.HideAndDontSave,
        };
        try
        {
            var estimator = gameObject.AddComponent<HingeAngleEstimator>();
            estimator.ConfigureForReplay(Vector3.zero, Vector3.right, Vector3.forward,
                Vector3.one, null, null, -140f, 0f, () => 1f);
            estimator.SetReplayAnglePath(true, false);
            estimator.SetBasePose(Vector3.zero, Quaternion.identity, true);
            estimator.SetReplayVisionCalibration(1.1f, 2f);
            int count = 0;
            HingeObservation accepted = default, rejected = default;
            estimator.OnHingeObservation += observation =>
            {
                if (count == 0) accepted = observation; else rejected = observation;
                count++;
            };
            var detection = new ForearmDetection
            {
                ModelAngleAvailable = true,
                ModelAngleDeg = -50f,
                ModelAngleConfidence = 0.8f,
                AngleKeypointDisagreementPx = 1f,
                CaptureTimestamp = 0.9f,
                CropRect = new RectInt(1, 2, 192, 192),
                TipConfidence = 0.7f,
                MidConfidence = 0.8f,
                HingeConfidence = 0.9f,
                Trust = FrameTrust.ArcCropValid | FrameTrust.CropInDistribution
                    | FrameTrust.PeakTip | FrameTrust.PeakMid | FrameTrust.PeakHinge,
            };
            estimator.SubmitDetection(detection);
            detection.ModelAngleDeg = 100f;
            estimator.SubmitDetection(detection);

            Require(count == 2, $"expected one observation per detection, got {count}");
            Require(accepted.RawDirectModelAngleDeg == -50f,
                "raw direct angle changed under an applied affine calibration.");
            Require(Mathf.Approximately(accepted.CorrectedAngleDeg, -53f)
                && accepted.PassedEstimatorGates,
                "accepted observation did not snapshot corrected/passed state.");
            Require(!rejected.PassedEstimatorGates
                && rejected.RejectReason == HingeAngleEstimator.RejectReason.OutsidePhysicalRange,
                "rejected observation lost its exact reason.");
        }
        finally
        {
            UnityEngine.Object.DestroyImmediate(gameObject);
        }
    }

    private static void MappingContract()
    {
        var mapping = new BleMappingParams(-1f, 14f, 2.5f, -140f, 0f);
        for (int raw = -40; raw <= 200; raw += 5)
        {
            BleAngleMapping.ToModelSpace(raw, in mapping, out float unclamped, out float clamped);
            Require(Mathf.Approximately(unclamped, raw * -1f + 14f + 2.5f),
                "central BLE mapping changed the legacy formula.");
            Require(Mathf.Approximately(clamped, Mathf.Clamp(unclamped, -140f, 0f)),
                "central BLE mapping clamp is inconsistent.");
        }
    }

    private static void EkfLatencySign()
    {
        float corrected = RunEkfLatencyTrial(TruthTau);
        float wrong = RunEkfLatencyTrial(-TruthTau);
        float uncorrected = RunEkfLatencyTrial(0f);
        Require(corrected < uncorrected && corrected < wrong,
            $"τ subtraction sign did not reduce EKF RMS (correct={corrected:F3}, " +
            $"zero={uncorrected:F3}, wrong={wrong:F3}).");

        // The public mapping floors a correction larger than measured age at zero;
        // ErrorStateEKF also clamps any supplied age at 0.5 s. Both calls must stay finite.
        var ekf = new ErrorStateEKF();
        float clock = 1f;
        ekf.Clock = () => clock;
        ekf.Initialize(Vector3.zero, Quaternion.identity, -30f, 0.1f, 5f, 10f, 30f);
        Require(ekf.UpdateVisualHinge(-29f, 4f, Mathf.Max(0f, 0.02f - 0.10f)),
            "latency floor produced an invalid update.");
        clock += 0.1f;
        ekf.Predict(0.1f, 0.01f, 1f, 400f);
        ekf.UpdateVisualHinge(-28f, 4f, 5f);
        Require(!float.IsNaN(ekf.HingeAngle) && !float.IsInfinity(ekf.HingeAngle),
            "EKF latency clamp produced a non-finite state.");
    }

    private static float RunEkfLatencyTrial(float appliedTau)
    {
        var ekf = new ErrorStateEKF();
        float clock = 0f;
        ekf.Clock = () => clock;
        const float emitDelay = 0.18f;
        const float dt = 0.25f;
        float firstCapture = 0f;
        clock = firstCapture + emitDelay;
        ekf.Initialize(Vector3.zero, Quaternion.identity,
            LinearTruth(clock), 0.1f, 5f, 20f, 60f);
        double squared = 0; int n = 0;
        float previousClock = clock;
        for (int i = 1; i < 80; i++)
        {
            float capture = i * dt;
            clock = capture + emitDelay;
            ekf.Predict(clock - previousClock, 0.01f, 1f, 400f);
            previousClock = clock;
            float measurement = LinearTruth(capture + TruthTau);
            float latency = Mathf.Max(0f, clock - capture - appliedTau);
            ekf.UpdateVisualHinge(measurement, 3f, latency);
            if (i > 10)
            {
                float error = ekf.HingeAngle - LinearTruth(clock);
                squared += error * error; n++;
            }
        }
        return Mathf.Sqrt((float)(squared / n));
    }

    private static float LinearTruth(float t) => -120f + 45f * t;

    private static VisionCalibrationSolveResult Solve(SyntheticData data)
    {
        return VisionBleCalibrationSolver.Solve(data.Observations, data.Observations.Length,
            data.Ble, data.Ble.Length, new VisionCalibrationSettings());
    }

    private static SyntheticData Generate(int seed, float gain, float bias, float tau,
        float visionSigma, float blowupFraction, Func<float, float> trajectory,
        float durationSec = 120f, Func<float, float> visionOf = null, bool flagBlowups = true)
    {
        var random = new System.Random(seed);
        int bleCapacity = Mathf.CeilToInt((durationSec + 2f) * 60f);
        var ble = new VisionBleSample[bleCapacity];
        int bleCount = 0;
        for (float physicalTime = -0.5f; physicalTime <= durationSec + 0.5f; physicalTime += 1f / 60f)
        {
            float timestamp = physicalTime + tau + Uniform(random, -0.003f, 0.003f);
            float value = trajectory(Mathf.Clamp(physicalTime, 0f, durationSec))
                + Normal(random, 2f);
            float clamped = Mathf.Clamp(value, -140f, 0f);
            ble[bleCount++] = new VisionBleSample
            {
                Timestamp = timestamp,
                RawDeg = value,
                ModelUnclampedDeg = value,
                ModelClampedDeg = clamped,
                WasClamped = !Mathf.Approximately(value, clamped),
            };
        }
        Array.Resize(ref ble, bleCount);
        Array.Sort(ble, (left, right) => left.Timestamp.CompareTo(right.Timestamp));

        var observations = new VisionCalibrationObservation[Mathf.CeilToInt(durationSec * 4.2f)];
        int observationCount = 0;
        float capture = 0f;
        while (capture <= durationSec && observationCount < observations.Length)
        {
            float truth = trajectory(capture);
            float raw = visionOf != null
                ? visionOf(truth) + Normal(random, visionSigma)
                : (truth - bias + Normal(random, visionSigma)) / gain;
            bool blowup = random.NextDouble() < blowupFraction;
            if (blowup) raw += (random.Next(0, 2) == 0 ? -1f : 1f) * Uniform(random, 45f, 70f);
            observations[observationCount++] = new VisionCalibrationObservation
            {
                CaptureTimestamp = capture,
                EmitTimestamp = capture + 0.18f,
                RawAngleDeg = raw,
                RawConfidence = blowup ? Uniform(random, 0.6f, 0.85f) : Uniform(random, 0.45f, 0.95f),
                ScaledConfidence = 0.7f,
                KeypointDisagreementPx = blowup ? Uniform(random, 7f, 14f) : Uniform(random, 0.5f, 5f),
                Source = HingeObservationSource.DirectModel,
                RejectReason = blowup && flagBlowups
                    ? HingeAngleEstimator.RejectReason.AngleKeypointMismatch
                    : HingeAngleEstimator.RejectReason.None,
                PassedEstimatorGates = !(blowup && flagBlowups),
                CropRect = new RectInt(0, 0, 192, 192),
                Trust = FrameTrust.ArcCropValid | FrameTrust.CropInDistribution,
            };
            capture += (1f / 3.5f) * Uniform(random, 0.85f, 1.15f);
        }
        Array.Resize(ref observations, observationCount);
        return new SyntheticData { Observations = observations, Ble = ble };
    }

    private static float RichTrajectory(float t)
    {
        float value = -70f
            + 42f * Mathf.Sin(2f * Mathf.PI * 0.35f * t)
            + 20f * Mathf.Sin(2f * Mathf.PI * 0.9f * t + 0.4f)
            + 8f * Mathf.Sin(2f * Mathf.PI * 1.7f * t + 1.2f);
        return Mathf.Clamp(value, -139f, -1f);
    }

    private static float OneWaySegmentTrajectory(float t)
    {
        float local = t < 90f ? t / 90f : (t - 90f) / 30f;
        return Mathf.Lerp(-130f, -10f, Mathf.Clamp01(local));
    }

    private static float Uniform(System.Random random, float min, float max)
        => min + (float)random.NextDouble() * (max - min);

    private static float Normal(System.Random random, float sigma)
    {
        double u1 = Math.Max(1e-12, random.NextDouble());
        double u2 = random.NextDouble();
        return sigma * (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException($"[VisionCalibrationSolverSelfTest] FAIL: {message}");
    }
}
