using System;
using System.Globalization;
using System.Text;
using UnityEngine;

public enum VisionCalibrationRejectReason
{
    None,
    TooFewSamples,
    InsufficientSpan,
    ArmTooStill,
    SingleDirectionSweep,
    HoldoutInadequate,
    NegativeGain,
    ImplausibleGain,
    ImplausibleBias,
    ImplausibleLatency,
    EstimatorDisagreement,
    ResidualTooHigh,
    HoldoutDidNotImprove,
    HoldoutTailDegraded,
    AcceptedYieldDropped,
    UpdateGapTooLong,
    SignedBiasDidNotImprove,
    BleMappingChanged,
    InvalidInput,
}

[Serializable]
public class VisionCalibrationProfile
{
    public int schema_version = 3;
    public bool accepted;
    public bool tau_only;
    public string verdict = "identity";
    public string rejection_reason = "";
    public string created_at_utc = "";

    public float gain = 1f;
    public float bias;
    public float latency_offset_sec;
    public float noise_std_deg = 1.5f;
    public bool tau_unidentifiable;
    public float tau_objective_depth;
    public float theil_sen_gain;
    public float theil_sen_bias;
    public float huber_gain;
    public float huber_bias;
    public float blocked_cv_gain_spread;
    public int fit_sample_count;
    public int holdout_sample_count;
    public int inlier_count;
    public float direct_model_share;
    public float observed_ble_rate_hz;
    public float observed_detection_rate_hz;

    public float fit_ble_span_deg;
    public float fit_vision_span_deg;
    public float fit_rate_p90_deg_s;
    public int fit_rate_over_30_count;
    public int fit_positive_direction_count;
    public int fit_negative_direction_count;
    public float fit_signed_bias_identity;
    public float fit_signed_bias_fitted;
    public float fit_median_abs_identity;
    public float fit_median_abs_fitted;
    public float fit_rmse_identity;
    public float fit_rmse_fitted;
    public float fit_p95_abs_identity;
    public float fit_p95_abs_fitted;
    public float fit_flex_mae;
    public float fit_extend_mae;
    public float fit_slow_mae;
    public float fit_fast_mae;
    public float fit_identity_yield;
    public float fit_fitted_yield;
    public float fit_identity_max_gap_sec;
    public float fit_fitted_max_gap_sec;

    public float holdout_ble_span_deg;
    public float holdout_vision_span_deg;
    public float holdout_rate_p90_deg_s;
    public int holdout_rate_over_30_count;
    public int holdout_positive_direction_count;
    public int holdout_negative_direction_count;
    public float holdout_signed_bias_identity;
    public float holdout_signed_bias_fitted;
    public float holdout_median_abs_identity;
    public float holdout_median_abs_fitted;
    public float holdout_rmse_identity;
    public float holdout_rmse_fitted;
    public float holdout_p95_abs_identity;
    public float holdout_p95_abs_fitted;
    public float holdout_flex_mae;
    public float holdout_extend_mae;
    public float holdout_slow_mae;
    public float holdout_fast_mae;
    public float holdout_identity_yield;
    public float holdout_fitted_yield;
    public float holdout_identity_max_gap_sec;
    public float holdout_fitted_max_gap_sec;
    public float holdout_improvement_fraction;
    public float residual_rms_deg;
    public float residual_mad_sigma_deg;
    public float blowup_rate;
    public int blowup_count;
    public float vision_clamp_rate;
    public float ble_clamp_rate;
    public string fit_angle_bin_mae_csv = "";
    public string holdout_angle_bin_mae_csv = "";
    public string confidence_bin_sigma_csv = "";

    public string onnx_sha256 = "";
    public string angle_head = "";
    public string predict_angle = "";
    public string outputs = "";
    public float ble_multiplier;
    public float ble_offset_baseline;
    public float ble_manual_nudge_deg;
    public int ble_revision;
    public float model_min_limit;
    public float model_max_limit;
    public string crop_policy_version = "";
    public string source = "DirectModel";

    public bool stage2_complete;
    public float stage2_median_abs_deg;
    public float stage2_p95_abs_deg;
    public float stage2_max_gap_sec;
    public float stage2_ratio;
    public float stage2_final_hinge_covariance;
    public float stage2_final_kalman_gain;
    public string stage2_verdict = "";
}

public struct VisionBleSample
{
    public float Timestamp;
    public float RawDeg;
    public float ModelUnclampedDeg;
    public float ModelClampedDeg;
    public bool WasClamped;
}

public struct VisionCalibrationObservation
{
    public float CaptureTimestamp;
    public float EmitTimestamp;
    public float RawAngleDeg;
    public float RawConfidence;
    public float ScaledConfidence;
    public float KeypointDisagreementPx;
    public float TipConfidence;
    public float MidConfidence;
    public float HingeConfidence;
    public HingeObservationSource Source;
    public HingeAngleEstimator.RejectReason RejectReason;
    public bool PassedEstimatorGates;
    public bool WasClamped;
    public RectInt CropRect;
    public FrameTrust Trust;
}

public struct VisionCalibrationPairedSample
{
    public int ObservationIndex;
    public bool Holdout;
    public float BleTimestampUsed;
    public float GapBeforeSec;
    public float GapAfterSec;
    public float BleRawDeg;
    public float BleModelUnclampedDeg;
    public float BleModelClampedDeg;
    public float IdentityBleModelUnclampedDeg;
    public bool BleWasClamped;
    public float BleRateDegPerSec;
    public float IdentityResidualDeg;
    public float FittedResidualDeg;
    public float HuberWeight;
    public bool Inlier;
    public bool UsedInFit;
}

[Serializable]
public class VisionCalibrationSettings
{
    public float fitDurationSec = 90f;
    public float holdoutDurationSec = 30f;
    public float tauMinSec = -0.30f;
    public float tauMaxSec = 0.30f;
    public float tauStepSec = 0.005f;
    public float tauMinObjectiveDepth = 0.15f;
    public float interpolationGapSec = 0.05f;
    public float physicalRangePaddingDeg = 5f;
    public float physicalMinDeg = -140f;
    public float physicalMaxDeg = 0f;
    public float bleNoiseStdDeg = 2f;
    public int minimumFitSamples = 200;
    public int minimumHoldoutSamples = 60;
    public int minimumInliers = 120;
    public float minimumBleSpanDeg = 60f;
    public float minimumVisionSpanDeg = 40f;
    public int minimumFastSamples = 60;
    public int minimumDirectionSamples = 25;
    public float minimumRateP90DegPerSec = 60f;
    public float minimumDirectShare = 0.95f;
}

public sealed class VisionCalibrationSolveResult
{
    public VisionCalibrationProfile Profile;
    public VisionCalibrationRejectReason RejectReason;
    public VisionCalibrationPairedSample[] PairedSamples;
    public int PairedSampleCount;
    public float[] TauSeconds;
    public float[] TauObjective;
}

/// <summary>Pure deterministic robust solver for BLE-aligned direct-model calibration.</summary>
public static class VisionBleCalibrationSolver
{
    private const float HuberObjectiveDelta = 2f;
    private const float HuberFitDelta = 1.345f;
    private const float Epsilon = 1e-6f;

    private struct AffineFit
    {
        public float Gain;
        public float Bias;
        public float Scale;
        public float TheilGain;
        public float TheilBias;
        public float HuberGain;
        public float HuberBias;
        public int Count;
    }

    private struct SegmentMetrics
    {
        public int Count, FastCount, PositiveCount, NegativeCount;
        public float BleSpan, VisionSpan, RateP90;
        public float BiasIdentity, BiasFitted, MedianIdentity, MedianFitted;
        public float RmseIdentity, RmseFitted, P95Identity, P95Fitted;
        public float FlexMae, ExtendMae, SlowMae, FastMae;
        public float IdentityYield, FittedYield, IdentityMaxGap, FittedMaxGap;
        public string AngleBins;
    }

    public static VisionCalibrationSolveResult Solve(
        VisionCalibrationObservation[] observations, int observationCount,
        VisionBleSample[] bleSamples, int bleCount,
        VisionCalibrationSettings settings)
    {
        var result = new VisionCalibrationSolveResult
        {
            Profile = NewIdentityProfile(),
            RejectReason = VisionCalibrationRejectReason.InvalidInput,
            PairedSamples = new VisionCalibrationPairedSample[Mathf.Max(0, observationCount)],
        };
        if (observations == null || bleSamples == null || settings == null
            || observationCount <= 0 || bleCount < 2)
            return Reject(result, VisionCalibrationRejectReason.InvalidInput, "No usable vision/BLE stream.");

        float start = observations[0].CaptureTimestamp;
        float split = start + settings.fitDurationSec;
        float end = split + settings.holdoutDurationSec;
        int eligible = 0, direct = 0;
        for (int i = 0; i < observationCount; i++)
        {
            if (observations[i].CaptureTimestamp > end) continue;
            eligible++;
            if (observations[i].Source == HingeObservationSource.DirectModel) direct++;
        }
        result.Profile.direct_model_share = eligible > 0 ? (float)direct / eligible : 0f;
        if (result.Profile.direct_model_share < settings.minimumDirectShare)
            return Reject(result, VisionCalibrationRejectReason.TooFewSamples,
                "Direct-model observations were below 95%; check the deployed ONNX angle output.");

        int tauNodes = Mathf.RoundToInt((settings.tauMaxSec - settings.tauMinSec)
            / settings.tauStepSec) + 1;
        result.TauSeconds = new float[tauNodes];
        result.TauObjective = new float[tauNodes];
        float[] x = new float[observationCount];
        float[] y = new float[observationCount];
        float[] rates = new float[observationCount];
        int[] obsIndices = new int[observationCount];
        float[] scratch = new float[Mathf.Max(observationCount,
            observationCount * Mathf.Max(1, observationCount - 1) / 2)];

        int zeroCount = BuildPairs(observations, observationCount, bleSamples, bleCount,
            settings, 0f, false, x, y, rates, obsIndices, null);
        if (zeroCount == 0)
            return Reject(result, VisionCalibrationRejectReason.TooFewSamples,
                "No BLE/vision pairs survived interpolation and clamp guards.");
        float fixedScale = RobustScaleIdentity(x, y, zeroCount, scratch);

        float bestObjective = float.PositiveInfinity;
        float objectiveAtZero = float.PositiveInfinity;
        float bestTau = 0f;
        AffineFit bestFit = default;
        for (int node = 0; node < tauNodes; node++)
        {
            float tau = settings.tauMinSec + node * settings.tauStepSec;
            result.TauSeconds[node] = tau;
            int count = BuildPairs(observations, observationCount, bleSamples, bleCount,
                settings, tau, false, x, y, rates, obsIndices, null);
            if (count < 2)
            {
                result.TauObjective[node] = float.PositiveInfinity;
                continue;
            }
            AffineFit fit = FitAffine(x, y, count, scratch);
            float objective = Objective(x, y, count, fit.Gain, fit.Bias, fixedScale);
            result.TauObjective[node] = objective;
            if (Mathf.Abs(tau) < settings.tauStepSec * 0.25f) objectiveAtZero = objective;
            if (objective < bestObjective)
            {
                bestObjective = objective;
                bestTau = tau;
                bestFit = fit;
            }
        }

        float depth = objectiveAtZero > Epsilon && IsFinite(objectiveAtZero)
            ? (objectiveAtZero - bestObjective) / objectiveAtZero : 0f;
        result.Profile.tau_objective_depth = depth;
        if (depth < settings.tauMinObjectiveDepth)
        {
            bestTau = 0f;
            result.Profile.tau_unidentifiable = true;
            int count = BuildPairs(observations, observationCount, bleSamples, bleCount,
                settings, bestTau, false, x, y, rates, obsIndices, null);
            bestFit = FitAffine(x, y, count, scratch);
        }

        result.Profile.latency_offset_sec = bestTau;
        result.Profile.theil_sen_gain = bestFit.TheilGain;
        result.Profile.theil_sen_bias = bestFit.TheilBias;
        result.Profile.huber_gain = bestFit.HuberGain;
        result.Profile.huber_bias = bestFit.HuberBias;
        result.Profile.gain = bestFit.Gain;
        result.Profile.bias = bestFit.Bias;

        int finalCount = BuildPairs(observations, observationCount, bleSamples, bleCount,
            settings, bestTau, true, x, y, rates, obsIndices, result.PairedSamples);
        result.PairedSampleCount = finalCount;
        int fitCount = 0, holdoutCount = 0;
        for (int i = 0; i < finalCount; i++)
        {
            if (result.PairedSamples[i].Holdout) holdoutCount++;
            else fitCount++;
        }
        result.Profile.fit_sample_count = fitCount;
        result.Profile.holdout_sample_count = holdoutCount;
        result.Profile.observed_ble_rate_hz = ObservedRateBle(bleSamples, bleCount);
        result.Profile.observed_detection_rate_hz = observationCount > 1
            ? (observationCount - 1) / Mathf.Max(Epsilon,
                observations[observationCount - 1].CaptureTimestamp - observations[0].CaptureTimestamp)
            : 0f;

        SegmentMetrics fitMetrics = EvaluateSegment(observations, result.PairedSamples,
            finalCount, false, bestFit.Gain, bestFit.Bias, settings);
        SegmentMetrics holdoutMetrics = EvaluateSegment(observations, result.PairedSamples,
            finalCount, true, bestFit.Gain, bestFit.Bias, settings);
        CopyMetrics(result.Profile, fitMetrics, false);
        CopyMetrics(result.Profile, holdoutMetrics, true);

        VisionCalibrationRejectReason adequacy = CheckAdequacy(
            fitMetrics, holdoutMetrics, settings);
        if (adequacy != VisionCalibrationRejectReason.None)
            return Reject(result, adequacy, MessageFor(adequacy));

        if (bestFit.Gain <= 0f)
            return Reject(result, VisionCalibrationRejectReason.NegativeGain,
                "Negative gain: press Flip Direction, then re-run.");
        if (Mathf.Abs(bestFit.Gain - 1f) > 0.25f)
            return Reject(result, VisionCalibrationRejectReason.ImplausibleGain,
                "Gain is implausible; check Flip Direction and repeat the full sweep.");
        if (Mathf.Abs(bestFit.Bias) > 20f)
            return Reject(result, VisionCalibrationRejectReason.ImplausibleBias,
                "Bias exceeds 20°; redo BLE alignment and repeat.");
        if (Mathf.Abs(bestTau) > 0.3001f)
            return Reject(result, VisionCalibrationRejectReason.ImplausibleLatency,
                "Timing offset exceeded the supported ±300 ms range.");
        if (Mathf.Abs(bestFit.TheilGain - bestFit.HuberGain) > 0.05f
            || Mathf.Abs(bestFit.TheilBias - bestFit.HuberBias) > 3f)
            return Reject(result, VisionCalibrationRejectReason.EstimatorDisagreement,
                "Robust estimators disagreed; repeat with smooth bidirectional motion.");

        ComputeResidualNoise(result.Profile, observations, result.PairedSamples,
            finalCount, bestFit.Gain, bestFit.Bias, settings, scratch);
        if (result.Profile.inlier_count < settings.minimumInliers)
            return Reject(result, VisionCalibrationRejectReason.ResidualTooHigh,
                "Too few robust inliers remained after fitting.");
        if (result.Profile.noise_std_deg > 45f)
            return Reject(result, VisionCalibrationRejectReason.ResidualTooHigh,
                "Residual noise was outside the usable 1.5°–45° range.");

        result.Profile.blocked_cv_gain_spread = BlockedCvSpread(observations,
            result.PairedSamples, finalCount, scratch);
        VisionCalibrationRejectReason holdoutFailure = CheckHoldout(holdoutMetrics);
        if (holdoutFailure != VisionCalibrationRejectReason.None)
        {
            SegmentMetrics tauOnly = EvaluateSegment(observations, result.PairedSamples,
                finalCount, true, 1f, 0f, settings);
            if (!Mathf.Approximately(bestTau, 0f)
                && CheckHoldout(tauOnly) == VisionCalibrationRejectReason.None)
            {
                result.Profile.tau_only = true;
                result.Profile.gain = 1f;
                result.Profile.bias = 0f;
                result.Profile.verdict = "accepted_tau_only";
                result.Profile.accepted = true;
                result.Profile.rejection_reason = "Affine package rejected; timing-only correction passed holdout.";
                return result;
            }
            return Reject(result, holdoutFailure, MessageFor(holdoutFailure));
        }

        result.Profile.accepted = true;
        result.Profile.verdict = "accepted";
        result.Profile.rejection_reason = "";
        result.Profile.created_at_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
        result.RejectReason = VisionCalibrationRejectReason.None;
        return result;
    }

    public static bool ValidateProfile(VisionCalibrationProfile profile, out string reason)
    {
        reason = "";
        if (profile == null) { reason = "profile is empty"; return false; }
        if (profile.schema_version != 3) { reason = "wrong schema_version"; return false; }
        if (!profile.accepted) { reason = "profile was not accepted"; return false; }
        if (!IsFinite(profile.gain) || profile.gain <= 0f || Mathf.Abs(profile.gain - 1f) > 0.25f)
        { reason = "gain is invalid"; return false; }
        if (!IsFinite(profile.bias) || Mathf.Abs(profile.bias) > 20f)
        { reason = "bias is invalid"; return false; }
        if (!IsFinite(profile.latency_offset_sec) || Mathf.Abs(profile.latency_offset_sec) > 0.30f)
        { reason = "latency is invalid"; return false; }
        if (!IsFinite(profile.noise_std_deg) || profile.noise_std_deg < 1.5f || profile.noise_std_deg > 45f)
        { reason = "noise is invalid"; return false; }
        if (!profile.tau_only && profile.holdout_improvement_fraction < 0.20f)
        { reason = "stored holdout improvement is insufficient"; return false; }
        if (!profile.tau_only && profile.holdout_p95_abs_fitted > profile.holdout_p95_abs_identity * 1.05f)
        { reason = "stored holdout tail degraded"; return false; }
        if (!profile.tau_only && profile.holdout_fitted_yield < profile.holdout_identity_yield - 0.10f)
        { reason = "stored accepted yield dropped"; return false; }
        if (!profile.tau_only && (profile.holdout_fitted_max_gap_sec > 2f
            || profile.holdout_fitted_max_gap_sec > profile.holdout_identity_max_gap_sec * 1.5f + 0.001f))
        { reason = "stored no-update gap is too long"; return false; }
        if (!profile.tau_only
            && Mathf.Abs(profile.holdout_signed_bias_fitted) >= Mathf.Abs(profile.holdout_signed_bias_identity))
        { reason = "stored signed bias did not improve"; return false; }
        return true;
    }

    private static VisionCalibrationProfile NewIdentityProfile()
    {
        return new VisionCalibrationProfile
        {
            created_at_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
        };
    }

    private static VisionCalibrationSolveResult Reject(VisionCalibrationSolveResult result,
        VisionCalibrationRejectReason reason, string message)
    {
        result.RejectReason = reason;
        result.Profile.accepted = false;
        result.Profile.verdict = "rejected";
        result.Profile.rejection_reason = message;
        return result;
    }

    private static string MessageFor(VisionCalibrationRejectReason reason)
    {
        switch (reason)
        {
            case VisionCalibrationRejectReason.TooFewSamples: return "Too few paired samples; keep vision and BLE running for the full procedure.";
            case VisionCalibrationRejectReason.InsufficientSpan: return "Arm span was too small; reach both ends throughout fit and holdout.";
            case VisionCalibrationRejectReason.ArmTooStill: return "Arm moved too slowly; use a vigorous back-and-forth sweep.";
            case VisionCalibrationRejectReason.SingleDirectionSweep: return "One-directional sweep; swing back and forth through both segments.";
            case VisionCalibrationRejectReason.HoldoutInadequate: return "Holdout had inadequate motion; keep swinging until the procedure ends.";
            case VisionCalibrationRejectReason.HoldoutDidNotImprove: return "Holdout did not improve by at least 20%.";
            case VisionCalibrationRejectReason.HoldoutTailDegraded: return "Holdout P95 error degraded by more than 5%.";
            case VisionCalibrationRejectReason.AcceptedYieldDropped: return "Accepted-measurement yield dropped by more than 10%.";
            case VisionCalibrationRejectReason.UpdateGapTooLong: return "No-update gaps became too long.";
            case VisionCalibrationRejectReason.SignedBiasDidNotImprove: return "Signed bias did not improve on holdout.";
            default: return reason.ToString();
        }
    }

    private static VisionCalibrationRejectReason CheckAdequacy(SegmentMetrics fit,
        SegmentMetrics holdout, VisionCalibrationSettings settings)
    {
        if (fit.Count < settings.minimumFitSamples)
            return VisionCalibrationRejectReason.TooFewSamples;
        if (holdout.Count < settings.minimumHoldoutSamples)
            return VisionCalibrationRejectReason.HoldoutInadequate;
        if (fit.BleSpan < settings.minimumBleSpanDeg || holdout.BleSpan < settings.minimumBleSpanDeg
            || fit.VisionSpan < settings.minimumVisionSpanDeg || holdout.VisionSpan < settings.minimumVisionSpanDeg)
            return VisionCalibrationRejectReason.InsufficientSpan;
        if (fit.FastCount < settings.minimumFastSamples || holdout.FastCount < settings.minimumFastSamples
            || fit.RateP90 < settings.minimumRateP90DegPerSec
            || holdout.RateP90 < settings.minimumRateP90DegPerSec)
            return VisionCalibrationRejectReason.ArmTooStill;
        if (fit.PositiveCount < settings.minimumDirectionSamples || fit.NegativeCount < settings.minimumDirectionSamples
            || holdout.PositiveCount < settings.minimumDirectionSamples || holdout.NegativeCount < settings.minimumDirectionSamples)
            return VisionCalibrationRejectReason.SingleDirectionSweep;
        return VisionCalibrationRejectReason.None;
    }

    private static VisionCalibrationRejectReason CheckHoldout(SegmentMetrics m)
    {
        if (m.MedianIdentity <= Epsilon
            || (m.MedianIdentity - m.MedianFitted) / m.MedianIdentity < 0.20f)
            return VisionCalibrationRejectReason.HoldoutDidNotImprove;
        if (m.P95Fitted > m.P95Identity * 1.05f)
            return VisionCalibrationRejectReason.HoldoutTailDegraded;
        if (m.FittedYield < m.IdentityYield - 0.10f)
            return VisionCalibrationRejectReason.AcceptedYieldDropped;
        if (m.FittedMaxGap > 2f || m.FittedMaxGap > m.IdentityMaxGap * 1.5f + 0.001f)
            return VisionCalibrationRejectReason.UpdateGapTooLong;
        if (Mathf.Abs(m.BiasFitted) >= Mathf.Abs(m.BiasIdentity))
            return VisionCalibrationRejectReason.SignedBiasDidNotImprove;
        return VisionCalibrationRejectReason.None;
    }

    private static int BuildPairs(VisionCalibrationObservation[] observations, int observationCount,
        VisionBleSample[] ble, int bleCount, VisionCalibrationSettings settings, float tau,
        bool includeHoldout, float[] x, float[] y, float[] rates, int[] obsIndices,
        VisionCalibrationPairedSample[] paired)
    {
        float split = observations[0].CaptureTimestamp + settings.fitDurationSec;
        float end = split + settings.holdoutDurationSec;
        int count = 0;
        for (int i = 0; i < observationCount; i++)
        {
            VisionCalibrationObservation observation = observations[i];
            bool holdout = observation.CaptureTimestamp >= split;
            if ((!includeHoldout && holdout) || observation.CaptureTimestamp > end) continue;
            if (observation.Source != HingeObservationSource.DirectModel
                || !IsFinite(observation.RawAngleDeg) || observation.WasClamped) continue;
            if (observation.RawAngleDeg < settings.physicalMinDeg - settings.physicalRangePaddingDeg
                || observation.RawAngleDeg > settings.physicalMaxDeg + settings.physicalRangePaddingDeg) continue;
            float targetTime = observation.CaptureTimestamp + tau;
            if (!TryInterpolate(ble, bleCount, targetTime, settings.interpolationGapSec,
                out float raw, out float unclamped, out float clamped, out bool bleClamped,
                out float gapBefore, out float gapAfter)) continue;
            if (bleClamped) continue;
            float rateWindow = Mathf.Max(0.040f, 3f / Mathf.Max(1f, ObservedRateBle(ble, bleCount)));
            float rate = EstimateRate(ble, bleCount, targetTime, rateWindow);
            x[count] = observation.RawAngleDeg;
            y[count] = unclamped;
            rates[count] = rate;
            obsIndices[count] = i;
            if (paired != null)
            {
                float identityBle = unclamped;
                if (Mathf.Abs(tau) > 1e-6f)
                    TryInterpolate(ble, bleCount, observation.CaptureTimestamp,
                        settings.interpolationGapSec, out _, out identityBle, out _, out _, out _, out _);
                paired[count] = new VisionCalibrationPairedSample
                {
                    ObservationIndex = i,
                    Holdout = holdout,
                    BleTimestampUsed = targetTime,
                    GapBeforeSec = gapBefore,
                    GapAfterSec = gapAfter,
                    BleRawDeg = raw,
                    BleModelUnclampedDeg = unclamped,
                    BleModelClampedDeg = clamped,
                    IdentityBleModelUnclampedDeg = identityBle,
                    BleWasClamped = bleClamped,
                    BleRateDegPerSec = rate,
                    IdentityResidualDeg = identityBle - observation.RawAngleDeg,
                    FittedResidualDeg = unclamped,
                    UsedInFit = !holdout,
                };
            }
            count++;
        }
        return count;
    }

    private static bool TryInterpolate(VisionBleSample[] ble, int count, float timestamp,
        float maxGap, out float raw, out float unclamped, out float clamped,
        out bool wasClamped, out float gapBefore, out float gapAfter)
    {
        raw = unclamped = clamped = gapBefore = gapAfter = 0f;
        wasClamped = false;
        int lo = 0, hi = count - 1;
        if (timestamp < ble[0].Timestamp || timestamp > ble[hi].Timestamp) return false;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) >> 1;
            if (ble[mid].Timestamp <= timestamp) lo = mid; else hi = mid;
        }
        float dt = ble[hi].Timestamp - ble[lo].Timestamp;
        gapBefore = timestamp - ble[lo].Timestamp;
        gapAfter = ble[hi].Timestamp - timestamp;
        if (dt <= 0f || dt > maxGap) return false;
        float u = gapBefore / dt;
        raw = Mathf.LerpUnclamped(ble[lo].RawDeg, ble[hi].RawDeg, u);
        unclamped = Mathf.LerpUnclamped(ble[lo].ModelUnclampedDeg, ble[hi].ModelUnclampedDeg, u);
        clamped = Mathf.LerpUnclamped(ble[lo].ModelClampedDeg, ble[hi].ModelClampedDeg, u);
        wasClamped = ble[lo].WasClamped || ble[hi].WasClamped;
        return true;
    }

    private static float EstimateRate(VisionBleSample[] ble, int count, float t, float halfWindow)
    {
        if (!TryInterpolate(ble, count, t - halfWindow, 0.10f,
            out _, out float before, out _, out _, out _, out _)) return 0f;
        if (!TryInterpolate(ble, count, t + halfWindow, 0.10f,
            out _, out float after, out _, out _, out _, out _)) return 0f;
        return (after - before) / Mathf.Max(Epsilon, 2f * halfWindow);
    }

    private static AffineFit FitAffine(float[] x, float[] y, int count, float[] scratch)
    {
        int slopeCount = 0;
        for (int i = 0; i < count; i++)
            for (int j = i + 1; j < count; j++)
            {
                float dx = x[j] - x[i];
                if (Mathf.Abs(dx) < 15f) continue;
                scratch[slopeCount++] = (y[j] - y[i]) / dx;
            }
        float theilGain = slopeCount > 0 ? MedianInPlace(scratch, slopeCount) : 1f;
        for (int i = 0; i < count; i++) scratch[i] = y[i] - theilGain * x[i];
        float theilBias = MedianInPlace(scratch, count);
        float gain = theilGain, bias = theilBias, scale = 1f;
        for (int iteration = 0; iteration < 10; iteration++)
        {
            for (int i = 0; i < count; i++) scratch[i] = y[i] - (gain * x[i] + bias);
            scale = Mathf.Max(0.25f, 1.4826f * MadInPlace(scratch, count));
            double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
            float cutoff = HuberFitDelta * scale;
            for (int i = 0; i < count; i++)
            {
                float residual = y[i] - (gain * x[i] + bias);
                float weight = Mathf.Abs(residual) <= cutoff ? 1f : cutoff / Mathf.Abs(residual);
                sw += weight; sx += weight * x[i]; sy += weight * y[i];
                sxx += weight * x[i] * x[i]; sxy += weight * x[i] * y[i];
            }
            double denominator = sw * sxx - sx * sx;
            if (Math.Abs(denominator) < 1e-9) break;
            float nextGain = (float)((sw * sxy - sx * sy) / denominator);
            float nextBias = (float)((sy - nextGain * sx) / sw);
            if (Mathf.Abs(nextGain - gain) < 1e-5f && Mathf.Abs(nextBias - bias) < 1e-4f)
            { gain = nextGain; bias = nextBias; break; }
            gain = nextGain; bias = nextBias;
        }
        bool agree = Mathf.Abs(theilGain - gain) <= 0.05f && Mathf.Abs(theilBias - bias) <= 3f;
        return new AffineFit
        {
            Gain = agree ? gain : theilGain,
            Bias = agree ? bias : theilBias,
            Scale = scale,
            TheilGain = theilGain,
            TheilBias = theilBias,
            HuberGain = gain,
            HuberBias = bias,
            Count = count,
        };
    }

    private static float RobustScaleIdentity(float[] x, float[] y, int count, float[] scratch)
    {
        for (int i = 0; i < count; i++) scratch[i] = y[i] - x[i];
        return Mathf.Max(0.25f, 1.4826f * MadInPlace(scratch, count));
    }

    private static float Objective(float[] x, float[] y, int count,
        float gain, float bias, float fixedScale)
    {
        double sum = 0;
        for (int i = 0; i < count; i++)
        {
            float u = (y[i] - (gain * x[i] + bias)) / fixedScale;
            float abs = Mathf.Abs(u);
            sum += abs <= HuberObjectiveDelta
                ? 0.5f * u * u
                : HuberObjectiveDelta * (abs - 0.5f * HuberObjectiveDelta);
        }
        return (float)(sum / Mathf.Max(1, count));
    }

    private static SegmentMetrics EvaluateSegment(VisionCalibrationObservation[] observations,
        VisionCalibrationPairedSample[] paired, int count, bool holdout,
        float gain, float bias, VisionCalibrationSettings settings)
    {
        int n = 0;
        for (int i = 0; i < count; i++) if (paired[i].Holdout == holdout) n++;
        if (n == 0) return default;
        float[] identityAbs = new float[n], fittedAbs = new float[n], residuals = new float[n];
        float[] rateAbs = new float[n], bleAngles = new float[n], visionAngles = new float[n];
        float[] angleBinSum = new float[10]; int[] angleBinCount = new int[10];
        double identitySq = 0, fittedSq = 0, identityBias = 0, fittedBias = 0;
        double flex = 0, extend = 0, slow = 0, fast = 0; int flexN = 0, extendN = 0, slowN = 0, fastN = 0;
        int identityAccepted = 0, fittedAccepted = 0, positive = 0, negative = 0, fastCount = 0;
        float lastIdentity = float.NaN, lastFitted = float.NaN, maxIdentityGap = 0f, maxFittedGap = 0f;
        int write = 0;
        for (int i = 0; i < count; i++)
        {
            if (paired[i].Holdout != holdout) continue;
            VisionCalibrationPairedSample p = paired[i];
            VisionCalibrationObservation o = observations[p.ObservationIndex];
            float identityResidual = p.IdentityBleModelUnclampedDeg - o.RawAngleDeg;
            float fittedResidual = p.BleModelUnclampedDeg - (gain * o.RawAngleDeg + bias);
            paired[i].IdentityResidualDeg = identityResidual;
            paired[i].FittedResidualDeg = fittedResidual;
            identityAbs[write] = Mathf.Abs(identityResidual);
            fittedAbs[write] = Mathf.Abs(fittedResidual);
            residuals[write] = fittedResidual;
            rateAbs[write] = Mathf.Abs(p.BleRateDegPerSec);
            bleAngles[write] = p.BleModelUnclampedDeg;
            visionAngles[write] = o.RawAngleDeg;
            identitySq += identityResidual * identityResidual;
            fittedSq += fittedResidual * fittedResidual;
            identityBias += identityResidual;
            fittedBias += fittedResidual;
            if (p.BleRateDegPerSec > 30f) { positive++; flex += Mathf.Abs(fittedResidual); flexN++; }
            if (p.BleRateDegPerSec < -30f) { negative++; extend += Mathf.Abs(fittedResidual); extendN++; }
            if (Mathf.Abs(p.BleRateDegPerSec) > 30f) { fastCount++; fast += Mathf.Abs(fittedResidual); fastN++; }
            else { slow += Mathf.Abs(fittedResidual); slowN++; }
            bool baseGate = o.ScaledConfidence > 0f
                && o.RejectReason != HingeAngleEstimator.RejectReason.AngleKeypointMismatch
                && o.RejectReason != HingeAngleEstimator.RejectReason.CropOutOfDistribution
                && o.RejectReason != HingeAngleEstimator.RejectReason.BasePoseUntrusted;
            bool identityOk = baseGate && o.RawAngleDeg >= settings.physicalMinDeg
                && o.RawAngleDeg <= settings.physicalMaxDeg;
            float corrected = gain * o.RawAngleDeg + bias;
            bool fittedOk = baseGate && corrected >= settings.physicalMinDeg
                && corrected <= settings.physicalMaxDeg;
            if (identityOk)
            {
                identityAccepted++;
                if (!float.IsNaN(lastIdentity)) maxIdentityGap = Mathf.Max(maxIdentityGap, o.CaptureTimestamp - lastIdentity);
                lastIdentity = o.CaptureTimestamp;
            }
            if (fittedOk)
            {
                fittedAccepted++;
                if (!float.IsNaN(lastFitted)) maxFittedGap = Mathf.Max(maxFittedGap, o.CaptureTimestamp - lastFitted);
                lastFitted = o.CaptureTimestamp;
            }
            float range = Mathf.Max(Epsilon, settings.physicalMaxDeg - settings.physicalMinDeg);
            int bin = Mathf.Clamp(Mathf.FloorToInt((p.BleModelUnclampedDeg - settings.physicalMinDeg) / range * 10f), 0, 9);
            angleBinSum[bin] += Mathf.Abs(fittedResidual); angleBinCount[bin]++;
            write++;
        }
        Array.Sort(identityAbs); Array.Sort(fittedAbs); Array.Sort(rateAbs);
        Array.Sort(bleAngles); Array.Sort(visionAngles);
        var bins = new StringBuilder();
        for (int i = 0; i < 10; i++)
        {
            if (i > 0) bins.Append(',');
            bins.Append(angleBinCount[i] > 0
                ? (angleBinSum[i] / angleBinCount[i]).ToString("F3", CultureInfo.InvariantCulture)
                : "nan");
        }
        return new SegmentMetrics
        {
            Count = n,
            FastCount = fastCount,
            PositiveCount = positive,
            NegativeCount = negative,
            BleSpan = bleAngles[n - 1] - bleAngles[0],
            VisionSpan = visionAngles[n - 1] - visionAngles[0],
            RateP90 = QuantileSorted(rateAbs, n, 0.90f),
            BiasIdentity = (float)(identityBias / n), BiasFitted = (float)(fittedBias / n),
            MedianIdentity = QuantileSorted(identityAbs, n, 0.50f),
            MedianFitted = QuantileSorted(fittedAbs, n, 0.50f),
            RmseIdentity = Mathf.Sqrt((float)(identitySq / n)), RmseFitted = Mathf.Sqrt((float)(fittedSq / n)),
            P95Identity = QuantileSorted(identityAbs, n, 0.95f), P95Fitted = QuantileSorted(fittedAbs, n, 0.95f),
            FlexMae = flexN > 0 ? (float)(flex / flexN) : 0f,
            ExtendMae = extendN > 0 ? (float)(extend / extendN) : 0f,
            SlowMae = slowN > 0 ? (float)(slow / slowN) : 0f,
            FastMae = fastN > 0 ? (float)(fast / fastN) : 0f,
            IdentityYield = (float)identityAccepted / n, FittedYield = (float)fittedAccepted / n,
            IdentityMaxGap = maxIdentityGap, FittedMaxGap = maxFittedGap,
            AngleBins = bins.ToString(),
        };
    }

    private static void CopyMetrics(VisionCalibrationProfile p, SegmentMetrics m, bool holdout)
    {
        if (!holdout)
        {
            p.fit_ble_span_deg = m.BleSpan; p.fit_vision_span_deg = m.VisionSpan;
            p.fit_rate_p90_deg_s = m.RateP90; p.fit_rate_over_30_count = m.FastCount;
            p.fit_positive_direction_count = m.PositiveCount; p.fit_negative_direction_count = m.NegativeCount;
            p.fit_signed_bias_identity = m.BiasIdentity; p.fit_signed_bias_fitted = m.BiasFitted;
            p.fit_median_abs_identity = m.MedianIdentity; p.fit_median_abs_fitted = m.MedianFitted;
            p.fit_rmse_identity = m.RmseIdentity; p.fit_rmse_fitted = m.RmseFitted;
            p.fit_p95_abs_identity = m.P95Identity; p.fit_p95_abs_fitted = m.P95Fitted;
            p.fit_flex_mae = m.FlexMae; p.fit_extend_mae = m.ExtendMae;
            p.fit_slow_mae = m.SlowMae; p.fit_fast_mae = m.FastMae;
            p.fit_identity_yield = m.IdentityYield; p.fit_fitted_yield = m.FittedYield;
            p.fit_identity_max_gap_sec = m.IdentityMaxGap; p.fit_fitted_max_gap_sec = m.FittedMaxGap;
            p.fit_angle_bin_mae_csv = m.AngleBins;
        }
        else
        {
            p.holdout_ble_span_deg = m.BleSpan; p.holdout_vision_span_deg = m.VisionSpan;
            p.holdout_rate_p90_deg_s = m.RateP90; p.holdout_rate_over_30_count = m.FastCount;
            p.holdout_positive_direction_count = m.PositiveCount; p.holdout_negative_direction_count = m.NegativeCount;
            p.holdout_signed_bias_identity = m.BiasIdentity; p.holdout_signed_bias_fitted = m.BiasFitted;
            p.holdout_median_abs_identity = m.MedianIdentity; p.holdout_median_abs_fitted = m.MedianFitted;
            p.holdout_rmse_identity = m.RmseIdentity; p.holdout_rmse_fitted = m.RmseFitted;
            p.holdout_p95_abs_identity = m.P95Identity; p.holdout_p95_abs_fitted = m.P95Fitted;
            p.holdout_flex_mae = m.FlexMae; p.holdout_extend_mae = m.ExtendMae;
            p.holdout_slow_mae = m.SlowMae; p.holdout_fast_mae = m.FastMae;
            p.holdout_identity_yield = m.IdentityYield; p.holdout_fitted_yield = m.FittedYield;
            p.holdout_identity_max_gap_sec = m.IdentityMaxGap; p.holdout_fitted_max_gap_sec = m.FittedMaxGap;
            p.holdout_angle_bin_mae_csv = m.AngleBins;
            p.holdout_improvement_fraction = m.MedianIdentity > Epsilon
                ? (m.MedianIdentity - m.MedianFitted) / m.MedianIdentity : 0f;
        }
    }

    private static void ComputeResidualNoise(VisionCalibrationProfile profile,
        VisionCalibrationObservation[] observations, VisionCalibrationPairedSample[] paired,
        int count, float gain, float bias, VisionCalibrationSettings settings, float[] scratch)
    {
        double squared = 0; int n = 0, blowups = 0, visionClamped = 0, bleClamped = 0;
        float[] confidence = new float[count], absResidual = new float[count];
        for (int i = 0; i < count; i++)
        {
            VisionCalibrationPairedSample pair = paired[i];
            VisionCalibrationObservation observation = observations[pair.ObservationIndex];
            if (pair.Holdout || !observation.PassedEstimatorGates) continue;
            float residual = pair.BleModelUnclampedDeg - (gain * observation.RawAngleDeg + bias);
            scratch[n] = residual; confidence[n] = observation.RawConfidence; absResidual[n] = Mathf.Abs(residual);
            squared += residual * residual;
            if (Mathf.Abs(residual) > 45f) blowups++;
            if (observation.WasClamped) visionClamped++;
            if (pair.BleWasClamped) bleClamped++;
            n++;
        }
        if (n == 0) { profile.noise_std_deg = 45f; return; }
        float rms = Mathf.Sqrt((float)(squared / n));
        float madSigma = 1.4826f * MadInPlace(scratch, n);
        profile.residual_rms_deg = rms;
        profile.residual_mad_sigma_deg = madSigma;
        profile.noise_std_deg = Mathf.Max(1.5f, Mathf.Sqrt(Mathf.Max(Epsilon,
            rms * rms - settings.bleNoiseStdDeg * settings.bleNoiseStdDeg)));
        profile.blowup_count = blowups; profile.blowup_rate = (float)blowups / n;
        profile.vision_clamp_rate = (float)visionClamped / n; profile.ble_clamp_rate = (float)bleClamped / n;
        profile.inlier_count = 0;
        float threshold = 2.5f * Mathf.Max(1f, madSigma);
        for (int i = 0; i < n; i++) if (Mathf.Abs(scratch[i]) <= threshold) profile.inlier_count++;
        profile.confidence_bin_sigma_csv = ConfidenceBins(confidence, absResidual, n);
    }

    private static string ConfidenceBins(float[] confidence, float[] residualAbs, int n)
    {
        int[] order = new int[n]; for (int i = 0; i < n; i++) order[i] = i;
        Array.Sort(order, (a, b) => confidence[a].CompareTo(confidence[b]));
        var sb = new StringBuilder();
        for (int bin = 0; bin < 5; bin++)
        {
            int lo = bin * n / 5, hi = (bin + 1) * n / 5;
            double sq = 0; for (int i = lo; i < hi; i++) sq += residualAbs[order[i]] * residualAbs[order[i]];
            if (bin > 0) sb.Append(',');
            sb.Append(hi - lo >= 20 ? Mathf.Sqrt((float)(sq / (hi - lo))).ToString("F3", CultureInfo.InvariantCulture) : "nan");
        }
        return sb.ToString();
    }

    private static float BlockedCvSpread(VisionCalibrationObservation[] observations,
        VisionCalibrationPairedSample[] paired, int count, float[] scratch)
    {
        float[] gains = new float[5]; int valid = 0;
        int fitCount = 0; for (int i = 0; i < count; i++) if (!paired[i].Holdout) fitCount++;
        for (int fold = 0; fold < 5; fold++)
        {
            int start = fold * fitCount / 5, end = (fold + 1) * fitCount / 5, logical = 0, n = 0;
            float[] x = new float[Mathf.Max(1, end - start)], y = new float[Mathf.Max(1, end - start)];
            for (int i = 0; i < count; i++)
            {
                if (paired[i].Holdout) continue;
                if (logical >= start && logical < end)
                { x[n] = observations[paired[i].ObservationIndex].RawAngleDeg; y[n] = paired[i].BleModelUnclampedDeg; n++; }
                logical++;
            }
            if (n >= 2) gains[valid++] = FitAffine(x, y, n, scratch).Gain;
        }
        if (valid < 2) return 0f;
        float min = gains[0], max = gains[0];
        for (int i = 1; i < valid; i++) { min = Mathf.Min(min, gains[i]); max = Mathf.Max(max, gains[i]); }
        return 0.5f * (max - min);
    }

    private static float ObservedRateBle(VisionBleSample[] samples, int count)
    {
        if (count < 2) return 0f;
        return (count - 1) / Mathf.Max(Epsilon, samples[count - 1].Timestamp - samples[0].Timestamp);
    }

    private static float MadInPlace(float[] values, int count)
    {
        float median = MedianInPlace(values, count);
        for (int i = 0; i < count; i++) values[i] = Mathf.Abs(values[i] - median);
        return MedianInPlace(values, count);
    }

    private static float MedianInPlace(float[] values, int count)
    {
        if (count <= 0) return 0f;
        Array.Sort(values, 0, count);
        int middle = count >> 1;
        return (count & 1) != 0 ? values[middle] : 0.5f * (values[middle - 1] + values[middle]);
    }

    private static float QuantileSorted(float[] sorted, int count, float q)
    {
        if (count <= 0) return 0f;
        float position = Mathf.Clamp01(q) * (count - 1);
        int lo = Mathf.FloorToInt(position), hi = Mathf.CeilToInt(position);
        return Mathf.Lerp(sorted[lo], sorted[hi], position - lo);
    }

    private static bool IsFinite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
}
