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
    public string ble_mapping_source = "";      // "vision_sweep" or "range_sweep" (which BLE mapping this fit was judged against)
    public string ble_sweep_saved_utc = "";     // savedUtc of the vision sweep calibration when ble_mapping_source is vision_sweep
    public float model_min_limit;
    public float model_max_limit;
    public string crop_policy_version = "";
    public string source = "DirectModel";

    public bool stage2_complete;
    public float stage2_median_abs_deg;
    public float stage2_p95_abs_deg;
    public float stage2_max_gap_sec;
    public float stage2_ratio;
    /// <summary>Delay (s) at which the vision-only fused angle best matches BLE; the solo
    /// residuals above are scored at this delay.</summary>
    public float stage2_lag_sec;
    /// <summary>Solo median residual scored at zero delay (what the old check reported).</summary>
    public float stage2_median_abs_unaligned_deg;
    public float stage2_final_hinge_covariance;
    public float stage2_final_kalman_gain;
    public string stage2_verdict = "";

    // ── Angle-dependent correction (piecewise-linear curve) ──
    // When curve_applied, the corrected angle is raw + interp(curve_correction_deg at
    // curve_knots_raw_deg) and gain/bias are stored as 1/0 for display only. Knots are on
    // the RAW vision angle (the only thing known at runtime), every curve_knot_spacing_deg.
    public bool curve_applied;
    public float curve_knot_spacing_deg;
    public float[] curve_knots_raw_deg = new float[0];
    public float[] curve_correction_deg = new float[0];
    public int[] curve_knot_support = new int[0];
    public float curve_raw_min_deg;
    public float curve_raw_max_deg;
    public float curve_min_local_gain;
    public float curve_max_local_gain;
    public float curve_global_gain;
    /// <summary>Holdout median |error| of each candidate, so the choice can be audited.</summary>
    public float affine_holdout_median_abs = float.NaN;
    public float curve_holdout_median_abs = float.NaN;
    public string curve_rejection_reason = "";

    /// <summary>The correction this profile applies to a raw direct-model angle.</summary>
    public float Correct(float rawDeg) => VisionAngleCorrection.Apply(
        rawDeg, gain, bias, curve_applied ? curve_knots_raw_deg : null, curve_correction_deg);
}

/// <summary>
/// Shared by the solver (scoring) and HingeAngleEstimator (runtime) so both apply exactly the
/// same correction. With a curve: raw + piecewise-linear correction, held constant beyond the
/// end knots. Without: the affine raw * gain + bias.
/// </summary>
public static class VisionAngleCorrection
{
    public static bool HasCurve(float[] knots, float[] corrections) =>
        knots != null && corrections != null && knots.Length >= 2 && knots.Length == corrections.Length;

    public static float Apply(float raw, float gain, float bias, float[] knots, float[] corrections)
    {
        if (!HasCurve(knots, corrections)) return raw * gain + bias;
        return raw + Interpolate(knots, corrections, raw);
    }

    public static float Interpolate(float[] knots, float[] values, float x)
    {
        int last = knots.Length - 1;
        if (x <= knots[0]) return values[0];
        if (x >= knots[last]) return values[last];
        int lo = 0, hi = last;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) >> 1;
            if (knots[mid] <= x) lo = mid; else hi = mid;
        }
        float t = (x - knots[lo]) / Mathf.Max(1e-6f, knots[hi] - knots[lo]);
        return Mathf.Lerp(values[lo], values[hi], t);
    }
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
    /// <summary>Estimator output; NaN for legacy recordings without actual output.</summary>
    public float EmittedAngleDeg;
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
    /// <summary>Recorded for offline scoring of the sigma gate; not used by the solver.</summary>
    public float ModelAngleSigmaDeg;
    /// <summary>Recorded for offline scoring of a presence gate; not used by the solver.</summary>
    public Vector3 KeypointPresence;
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
    // Max spacing of the two BLE samples bracketing a vision frame. TTJOINT arrives at ~18 Hz
    // (p50 55 ms, p95 ~105 ms): at 0.05 only 22% of frames paired and every run failed TooFewSamples.
    public float interpolationGapSec = 0.15f;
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

    // Angle-dependent curve. A single gain/bias cannot follow an error that changes sign
    // across the range (synth_014: ~12 deg over-flexed near extension, ~19 deg under-flexed
    // at -90, ~0 at -50); a correction per 10 deg of raw angle can.
    public bool curveEnabled = true;
    public float curveKnotSpacingDeg = 10f;
    /// <summary>Second-difference smoothing, relative to the data per knot. Higher = stiffer.</summary>
    public float curveSmoothness = 0.02f;
    public float curveMaxCorrectionDeg = 35f;
    /// <summary>Local d(corrected)/d(raw) limits: the corrected angle must keep rising with raw.</summary>
    public float curveMinLocalGain = 0.4f;
    public float curveMaxLocalGain = 2.5f;
    /// <summary>Overall slope across the swept range. Keeps the curve from "fixing" a uniform
    /// scale error, which is what a wrong BLE range calibration looks like.</summary>
    public float curveMinGlobalGain = 0.75f;
    public float curveMaxGlobalGain = 1.33f;
    /// <summary>When the linear fit is acceptable, the curve must beat its holdout median by
    /// this fraction to be preferred (keeps the simpler model when they tie).</summary>
    public float curvePreferenceMargin = 0.15f;
    /// <summary>Knots with fewer fit samples than this are not trusted: beyond the outermost
    /// supported knot the correction is held constant instead of extrapolated by smoothing.</summary>
    public int curveMinKnotSupport = 10;
    /// <summary>Keep BLE samples flagged clamped when their unclamped value is still within
    /// physicalRangePaddingDeg of the limit. At a hard stop sensor noise pushes about half the
    /// readings past the limit; dropping them all starved exactly the end of the range where
    /// synth_014's error is largest (extension). Beyond the padding is genuine saturation.</summary>
    public bool includeSoftClampedBle = true;
    /// <summary>
    /// Fit and score only observations the runtime would show: drop the ones the estimator
    /// rejected for a model-quality reason (kp/peak mismatch, out-of-distribution crop, sigma,
    /// low confidence, untrusted base). The correction is only ever applied to frames that pass
    /// those gates. On the 10/24 device runs about a quarter of observations were such
    /// rejects, mostly 30–60° flips near full extension, and fitting them bent the curve
    /// non-monotonic and diluted the holdout improvement below 20%. Range rejections are
    /// kept, because the range test runs on the corrected angle.
    /// </summary>
    public bool fitGatePassingOnly = true;
    /// <summary>
    /// Reject a sweep whose motion is too slow to identify latency (the old ArmTooStill
    /// rule). Off: a slow sweep is fitted at tau = 0 instead, exactly as when the latency
    /// search finds no clear minimum, and the holdout tests still decide acceptance. The
    /// 10/24 slow run (median 25°/s) was rejected by this rule although its gate-passing
    /// affine fit improved holdout error by 39%.
    /// </summary>
    public bool rejectSlowSweeps = false;
    /// <summary>For a slow sweep, a sample counts toward the both-directions rule when BLE
    /// moves faster than this (the fast path keeps 30°/s).</summary>
    public float slowSweepDirectionRateDegPerSec = 10f;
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

    /// <summary>
    /// True when the estimator rejected the observation because the network's output itself is
    /// untrustworthy, independent of any calibration. Range rejections are not included: the
    /// range test runs on the corrected angle, so a new correction can change it.
    /// </summary>
    public static bool IsModelQualityRejection(HingeAngleEstimator.RejectReason reason)
    {
        switch (reason)
        {
            case HingeAngleEstimator.RejectReason.AngleKeypointMismatch:
            case HingeAngleEstimator.RejectReason.CropOutOfDistribution:
            case HingeAngleEstimator.RejectReason.HighModelAngleSigma:
            case HingeAngleEstimator.RejectReason.NonArcCrop:
            case HingeAngleEstimator.RejectReason.DirectModelLowConfidence:
            case HingeAngleEstimator.RejectReason.DirectModelUnavailable:
            case HingeAngleEstimator.RejectReason.BasePoseUntrusted:
                return true;
            default:
                return false;
        }
    }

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
        /// <summary>Direction counts at the slow-sweep threshold (|rate| above slowSweepDirectionRateDegPerSec).</summary>
        public int SlowPositiveCount, SlowNegativeCount;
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
            if (observations[i].Source.CarriesNetworkAngle()) direct++;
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
        // A slow sweep cannot identify latency, but it still measures the angle error, and
        // with less motion blur and lag. Unless slow sweeps are rejected outright, skip the
        // latency search and fit at tau = 0, the same outcome as an unidentifiable search.
        bool slowSweep = IsSlowSweep(rates, zeroCount, settings);
        bool skipTauSearch = slowSweep && !settings.rejectSlowSweeps;

        float bestObjective = float.PositiveInfinity;
        float objectiveAtZero = float.PositiveInfinity;
        float bestTau = 0f;
        AffineFit bestFit = default;
        for (int node = 0; node < tauNodes && !skipTauSearch; node++)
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
        if (skipTauSearch || depth < settings.tauMinObjectiveDepth)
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
            fitMetrics, holdoutMetrics, settings, skipTauSearch);
        if (adequacy != VisionCalibrationRejectReason.None)
            return Reject(result, adequacy, MessageFor(adequacy));
        if (Mathf.Abs(bestTau) > 0.3001f)
            return Reject(result, VisionCalibrationRejectReason.ImplausibleLatency,
                "Timing offset exceeded the supported ±300 ms range.");

        // ── Candidate 1: linear (gain/bias), exactly the original acceptance rules ──
        VisionCalibrationRejectReason affineReason = VisionCalibrationRejectReason.None;
        string affineMessage = "";
        bool affineTauOnly = false;
        float affineHoldoutMedian = holdoutMetrics.MedianFitted;
        if (bestFit.Gain <= 0f)
        {
            affineReason = VisionCalibrationRejectReason.NegativeGain;
            affineMessage = "Negative gain: press Flip Direction, then re-run.";
        }
        else if (Mathf.Abs(bestFit.Gain - 1f) > 0.25f)
        {
            affineReason = VisionCalibrationRejectReason.ImplausibleGain;
            affineMessage = $"Gain {bestFit.Gain:F2} is outside 1±0.25.";
        }
        else if (Mathf.Abs(bestFit.Bias) > 20f)
        {
            affineReason = VisionCalibrationRejectReason.ImplausibleBias;
            affineMessage = "Bias exceeds 20°; redo BLE alignment and repeat.";
        }
        else if (Mathf.Abs(bestFit.TheilGain - bestFit.HuberGain) > 0.05f
            || Mathf.Abs(bestFit.TheilBias - bestFit.HuberBias) > 3f)
        {
            affineReason = VisionCalibrationRejectReason.EstimatorDisagreement;
            affineMessage = "Robust estimators disagreed; repeat with smooth bidirectional motion.";
        }
        else
        {
            ComputeResidualNoise(result.Profile, observations, result.PairedSamples,
                finalCount, r => bestFit.Gain * r + bestFit.Bias, settings, scratch);
            if (result.Profile.inlier_count < settings.minimumInliers)
            {
                affineReason = VisionCalibrationRejectReason.ResidualTooHigh;
                affineMessage = "Too few robust inliers remained after fitting.";
            }
            else if (result.Profile.noise_std_deg > 45f)
            {
                affineReason = VisionCalibrationRejectReason.ResidualTooHigh;
                affineMessage = "Residual noise was outside the usable 1.5°–45° range.";
            }
            else
            {
                VisionCalibrationRejectReason holdoutFailure = CheckHoldout(holdoutMetrics);
                if (holdoutFailure != VisionCalibrationRejectReason.None)
                {
                    SegmentMetrics tauOnly = EvaluateSegment(observations, result.PairedSamples,
                        finalCount, true, r => r, settings);
                    if (!Mathf.Approximately(bestTau, 0f)
                        && CheckHoldout(tauOnly) == VisionCalibrationRejectReason.None)
                    {
                        affineTauOnly = true;
                        affineHoldoutMedian = tauOnly.MedianFitted;
                    }
                    else
                    {
                        affineReason = holdoutFailure;
                        affineMessage = MessageFor(holdoutFailure);
                    }
                }
            }
        }
        bool affineOk = affineReason == VisionCalibrationRejectReason.None;
        result.Profile.affine_holdout_median_abs = affineHoldoutMedian;

        // ── Candidate 2: angle-dependent curve (knot every curveKnotSpacingDeg) ──
        bool curveOk = false;
        CurveFit curve = default;
        SegmentMetrics curveFitMetrics = default, curveHoldoutMetrics = default;
        string curveMessage = "";
        VisionCalibrationPairedSample[] curvePaired = result.PairedSamples;
        int curveCount = finalCount;
        float curveTau = bestTau, curveDepth = result.Profile.tau_objective_depth;
        bool curveTauUnidentifiable = result.Profile.tau_unidentifiable;
        if (settings.curveEnabled && bestFit.Gain > 0f)
        {
            // The linear tau search scores delays with a straight line; under a curved error
            // its residual is dominated by the curvature and the delay looks unidentifiable
            // (it fell back to 0 with a true 45 ms). Search the delay with the curve itself.
            if (skipTauSearch)
            {
                curveTau = 0f; curveDepth = 0f; curveTauUnidentifiable = true;
            }
            else
            {
                curveTau = SearchCurveTau(observations, observationCount, bleSamples, bleCount,
                    settings, fixedScale, x, y, rates, obsIndices, out curveDepth, out curveTauUnidentifiable);
            }
            if (!Mathf.Approximately(curveTau, bestTau))
            {
                curvePaired = new VisionCalibrationPairedSample[observationCount];
                curveCount = BuildPairs(observations, observationCount, bleSamples, bleCount,
                    settings, curveTau, true, x, y, rates, obsIndices, curvePaired);
            }
            curve = FitCurve(observations, curvePaired, curveCount, settings);
            curveMessage = ValidateCurve(curve, settings);
            if (curve.Valid)
            {
                // Kept for auditing even when the curve is rejected; nothing applies a curve
                // unless curve_applied is set below.
                result.Profile.curve_knot_spacing_deg = settings.curveKnotSpacingDeg;
                result.Profile.curve_knots_raw_deg = curve.Knots;
                result.Profile.curve_correction_deg = curve.Corrections;
                result.Profile.curve_knot_support = curve.Support;
                result.Profile.curve_raw_min_deg = curve.RawMin;
                result.Profile.curve_raw_max_deg = curve.RawMax;
                result.Profile.curve_min_local_gain = curve.MinLocalGain;
                result.Profile.curve_max_local_gain = curve.MaxLocalGain;
                result.Profile.curve_global_gain = curve.GlobalGain;
            }
            if (string.IsNullOrEmpty(curveMessage))
            {
                Func<float, float> curveMap = r => VisionAngleCorrection.Apply(r, 1f, 0f,
                    curve.Knots, curve.Corrections);
                curveFitMetrics = EvaluateSegment(observations, curvePaired,
                    curveCount, false, curveMap, settings);
                curveHoldoutMetrics = EvaluateSegment(observations, curvePaired,
                    curveCount, true, curveMap, settings);
                VisionCalibrationRejectReason curveHoldout = CheckHoldout(curveHoldoutMetrics);
                if (curveHoldout == VisionCalibrationRejectReason.None) curveOk = true;
                else curveMessage = MessageFor(curveHoldout);
            }
            result.Profile.curve_holdout_median_abs = curveHoldoutMetrics.Count > 0
                ? curveHoldoutMetrics.MedianFitted : float.NaN;
            result.Profile.curve_rejection_reason = curveMessage;
        }

        bool preferCurve = curveOk && (!affineOk
            || curveHoldoutMetrics.MedianFitted
                < affineHoldoutMedian * (1f - settings.curvePreferenceMargin));
        if (preferCurve)
        {
            // Re-score the profile with the curve so every stored metric describes what is applied.
            var noiseProbe = new VisionCalibrationProfile();
            ComputeResidualNoise(noiseProbe, observations, curvePaired, curveCount,
                r => VisionAngleCorrection.Apply(r, 1f, 0f, curve.Knots, curve.Corrections),
                settings, scratch);
            if (noiseProbe.inlier_count >= settings.minimumInliers && noiseProbe.noise_std_deg <= 45f)
            {
                CopyMetrics(result.Profile, curveFitMetrics, false);
                CopyMetrics(result.Profile, curveHoldoutMetrics, true);
                CopyNoise(result.Profile, noiseProbe);
                result.Profile.gain = 1f;
                result.Profile.bias = 0f;
                result.PairedSamples = curvePaired;
                result.PairedSampleCount = curveCount;
                result.Profile.latency_offset_sec = curveTau;
                result.Profile.tau_objective_depth = curveDepth;
                result.Profile.tau_unidentifiable = curveTauUnidentifiable;
                int curveFitN = 0, curveHoldN = 0;
                for (int i = 0; i < curveCount; i++) { if (curvePaired[i].Holdout) curveHoldN++; else curveFitN++; }
                result.Profile.fit_sample_count = curveFitN;
                result.Profile.holdout_sample_count = curveHoldN;
                result.Profile.curve_applied = true;
                result.Profile.curve_knot_spacing_deg = settings.curveKnotSpacingDeg;
                result.Profile.curve_knots_raw_deg = curve.Knots;
                result.Profile.curve_correction_deg = curve.Corrections;
                result.Profile.curve_knot_support = curve.Support;
                result.Profile.curve_raw_min_deg = curve.RawMin;
                result.Profile.curve_raw_max_deg = curve.RawMax;
                result.Profile.curve_min_local_gain = curve.MinLocalGain;
                result.Profile.curve_max_local_gain = curve.MaxLocalGain;
                result.Profile.curve_global_gain = curve.GlobalGain;
                result.Profile.accepted = true;
                result.Profile.verdict = "accepted_curve";
                result.Profile.rejection_reason = affineOk ? "" : "Linear fit rejected: " + affineMessage;
                result.Profile.created_at_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
                result.RejectReason = VisionCalibrationRejectReason.None;
                return result;
            }
            curveOk = false;
            curveMessage = "Curve residuals too noisy.";
            result.Profile.curve_rejection_reason = curveMessage;
        }

        if (affineOk)
        {
            result.Profile.blocked_cv_gain_spread = BlockedCvSpread(observations,
                result.PairedSamples, finalCount, scratch);
            if (affineTauOnly)
            {
                result.Profile.tau_only = true;
                result.Profile.gain = 1f;
                result.Profile.bias = 0f;
                result.Profile.verdict = "accepted_tau_only";
                result.Profile.accepted = true;
                result.Profile.rejection_reason = "Affine package rejected; timing-only correction passed holdout.";
                return result;
            }
            result.Profile.accepted = true;
            result.Profile.verdict = "accepted";
            result.Profile.rejection_reason = "";
            result.Profile.created_at_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
            result.RejectReason = VisionCalibrationRejectReason.None;
            return result;
        }

        string message = affineMessage;
        if (settings.curveEnabled && bestFit.Gain > 0f && !string.IsNullOrEmpty(curveMessage))
            message += $" Angle curve: {curveMessage}";
        return Reject(result, affineReason, message);
    }

    // ── Angle-dependent curve ─────────────────────────────────────────────────

    private struct CurveFit
    {
        public float[] Knots, Corrections;
        public int[] Support;
        public float RawMin, RawMax, MinLocalGain, MaxLocalGain, GlobalGain, MaxAbsCorrection;
        public bool Valid;
    }

    /// <summary>
    /// Robust (Huber IRLS) least squares for a piecewise-linear correction d(raw) = BLE - raw
    /// with hat basis functions on knots every curveKnotSpacingDeg, plus a second-difference
    /// smoothness penalty. Fit samples only; the holdout stays untouched for the accept test.
    /// Knots outside the swept raw range hold the edge value (constant extrapolation).
    /// </summary>
    private static CurveFit FitCurve(VisionCalibrationObservation[] observations,
        VisionCalibrationPairedSample[] paired, int count, VisionCalibrationSettings settings)
    {
        int n = 0;
        for (int i = 0; i < count; i++) if (!paired[i].Holdout) n++;
        var x = new float[n]; var d = new float[n];
        int w = 0;
        for (int i = 0; i < count; i++)
        {
            if (paired[i].Holdout) continue;
            float raw = observations[paired[i].ObservationIndex].RawAngleDeg;
            x[w] = raw;
            d[w] = paired[i].BleModelUnclampedDeg - raw;
            w++;
        }
        return FitCurveArrays(x, d, n, settings);
    }

    /// <summary>Core curve fit on raw angles x and corrections d = BLE - raw.</summary>
    private static CurveFit FitCurveArrays(float[] x, float[] d, int n, VisionCalibrationSettings settings)
    {
        float spacing = Mathf.Max(2f, settings.curveKnotSpacingDeg);
        float lo = Mathf.Floor((settings.physicalMinDeg - settings.physicalRangePaddingDeg - spacing) / spacing) * spacing;
        float hi = Mathf.Ceil((settings.physicalMaxDeg + settings.physicalRangePaddingDeg + spacing) / spacing) * spacing;
        int k = Mathf.RoundToInt((hi - lo) / spacing) + 1;
        var knots = new float[k];
        for (int j = 0; j < k; j++) knots[j] = lo + j * spacing;
        var fit = new CurveFit { Knots = knots, Corrections = new float[k], Support = new int[k] };
        if (n < k) return fit;

        var sorted = (float[])x.Clone();
        Array.Sort(sorted);
        fit.RawMin = QuantileSorted(sorted, n, 0.01f);
        fit.RawMax = QuantileSorted(sorted, n, 0.99f);

        var seg = new int[n]; var u = new float[n];
        for (int i = 0; i < n; i++)
        {
            float t = (Mathf.Clamp(x[i], knots[0], knots[k - 1]) - lo) / spacing;
            int s0 = Mathf.Clamp(Mathf.FloorToInt(t), 0, k - 2);
            seg[i] = s0;
            u[i] = Mathf.Clamp01(t - s0);
            if (u[i] < 0.75f) fit.Support[s0]++;
            if (u[i] > 0.25f) fit.Support[s0 + 1]++;
        }

        double lambda = Mathf.Max(0f, settings.curveSmoothness) * n / k;
        var weights = new float[n];
        for (int i = 0; i < n; i++) weights[i] = 1f;
        var c = new double[k];
        var residual = new float[n];
        for (int iteration = 0; iteration < 8; iteration++)
        {
            var a = new double[k, k];
            var b = new double[k];
            for (int i = 0; i < n; i++)
            {
                int j = seg[i];
                double w0 = 1.0 - u[i], w1 = u[i], h = weights[i];
                a[j, j] += h * w0 * w0; a[j, j + 1] += h * w0 * w1;
                a[j + 1, j] += h * w0 * w1; a[j + 1, j + 1] += h * w1 * w1;
                b[j] += h * w0 * d[i]; b[j + 1] += h * w1 * d[i];
            }
            for (int j = 1; j < k - 1; j++)
            {
                // lambda * (c[j-1] - 2c[j] + c[j+1])^2
                int[] idx = { j - 1, j, j + 1 };
                double[] coef = { 1.0, -2.0, 1.0 };
                for (int r = 0; r < 3; r++)
                    for (int q = 0; q < 3; q++)
                        a[idx[r], idx[q]] += lambda * coef[r] * coef[q];
            }
            for (int j = 0; j < k; j++) a[j, j] += 1e-4;   // keeps unsupported knots solvable
            if (!SolveLinear(a, b, k, c)) return fit;

            for (int i = 0; i < n; i++)
                residual[i] = d[i] - (float)((1.0 - u[i]) * c[seg[i]] + u[i] * c[seg[i] + 1]);
            var tmp = (float[])residual.Clone();
            float scale = Mathf.Max(0.5f, 1.4826f * MadInPlace(tmp, n));
            float cutoff = HuberFitDelta * scale;
            for (int i = 0; i < n; i++)
                weights[i] = Mathf.Abs(residual[i]) <= cutoff ? 1f : cutoff / Mathf.Abs(residual[i]);
        }

        for (int j = 0; j < k; j++) fit.Corrections[j] = (float)c[j];
        // Trust only the supported part of the sweep (thin tails are mostly smoothing).
        int firstSupported = -1, lastSupported = -1;
        for (int j = 0; j < k; j++)
        {
            if (fit.Support[j] < settings.curveMinKnotSupport) continue;
            if (firstSupported < 0) firstSupported = j;
            lastSupported = j;
        }
        if (firstSupported >= 0)
        {
            fit.RawMin = Mathf.Max(fit.RawMin, knots[firstSupported]);
            fit.RawMax = Mathf.Min(fit.RawMax, knots[lastSupported]);
        }
        // Hold the edge value outside what was actually swept.
        float cMin = VisionAngleCorrection.Interpolate(knots, fit.Corrections, fit.RawMin);
        float cMax = VisionAngleCorrection.Interpolate(knots, fit.Corrections, fit.RawMax);
        for (int j = 0; j < k; j++)
        {
            if (knots[j] < fit.RawMin) fit.Corrections[j] = cMin;
            else if (knots[j] > fit.RawMax) fit.Corrections[j] = cMax;
        }

        fit.MinLocalGain = float.PositiveInfinity;
        fit.MaxLocalGain = float.NegativeInfinity;
        for (int j = 0; j < k - 1; j++)
        {
            if (knots[j + 1] < fit.RawMin || knots[j] > fit.RawMax) continue;
            float g = 1f + (fit.Corrections[j + 1] - fit.Corrections[j]) / spacing;
            fit.MinLocalGain = Mathf.Min(fit.MinLocalGain, g);
            fit.MaxLocalGain = Mathf.Max(fit.MaxLocalGain, g);
        }
        for (int j = 0; j < k; j++)
            fit.MaxAbsCorrection = Mathf.Max(fit.MaxAbsCorrection, Mathf.Abs(fit.Corrections[j]));
        float span = Mathf.Max(1e-3f, fit.RawMax - fit.RawMin);
        fit.GlobalGain = ((fit.RawMax + cMax) - (fit.RawMin + cMin)) / span;
        fit.Valid = true;
        return fit;
    }

    /// <summary>Latency search scored with the curve model: coarse 10 ms grid over the
    /// allowed range, refined at tauStepSec around the best node. Same identifiability rule
    /// as the linear search (objective must improve by tauMinObjectiveDepth over tau = 0).</summary>
    private static float SearchCurveTau(VisionCalibrationObservation[] observations, int observationCount,
        VisionBleSample[] ble, int bleCount, VisionCalibrationSettings settings, float fixedScale,
        float[] x, float[] y, float[] rates, int[] obsIndices, out float depth, out bool unidentifiable)
    {
        var d = new float[observationCount];
        float Score(float tau)
        {
            int count = BuildPairs(observations, observationCount, ble, bleCount,
                settings, tau, false, x, y, rates, obsIndices, null);
            if (count < 30) return float.PositiveInfinity;
            for (int i = 0; i < count; i++) d[i] = y[i] - x[i];
            CurveFit fit = FitCurveArrays(x, d, count, settings);
            if (!fit.Valid) return float.PositiveInfinity;
            double sum = 0;
            for (int i = 0; i < count; i++)
            {
                float u = (d[i] - VisionAngleCorrection.Interpolate(fit.Knots, fit.Corrections, x[i])) / fixedScale;
                float abs = Mathf.Abs(u);
                sum += abs <= HuberObjectiveDelta ? 0.5f * u * u
                    : HuberObjectiveDelta * (abs - 0.5f * HuberObjectiveDelta);
            }
            return (float)(sum / count);
        }

        float coarse = Mathf.Max(settings.tauStepSec, 0.01f);
        float best = float.PositiveInfinity, bestTau = 0f;
        for (float tau = settings.tauMinSec; tau <= settings.tauMaxSec + 1e-4f; tau += coarse)
        {
            float score = Score(tau);
            if (score < best) { best = score; bestTau = tau; }
        }
        float lo = Mathf.Max(settings.tauMinSec, bestTau - coarse);
        float hi = Mathf.Min(settings.tauMaxSec, bestTau + coarse);
        for (float tau = lo; tau <= hi + 1e-5f; tau += settings.tauStepSec)
        {
            float score = Score(tau);
            if (score < best) { best = score; bestTau = tau; }
        }
        float atZero = Score(0f);
        depth = atZero > Epsilon && IsFinite(atZero) ? (atZero - best) / atZero : 0f;
        unidentifiable = depth < settings.tauMinObjectiveDepth;
        return unidentifiable ? 0f : bestTau;
    }

    private static string ValidateCurve(CurveFit curve, VisionCalibrationSettings settings)
    {
        if (!curve.Valid) return "Not enough data to fit an angle curve.";
        foreach (float v in curve.Corrections)
            if (!IsFinite(v)) return "Angle curve is not finite.";
        if (curve.MaxAbsCorrection > settings.curveMaxCorrectionDeg)
            return $"Correction {curve.MaxAbsCorrection:F0}° exceeds ±{settings.curveMaxCorrectionDeg:F0}°; redo BLE alignment.";
        if (curve.MinLocalGain < settings.curveMinLocalGain || curve.MaxLocalGain > settings.curveMaxLocalGain)
            return $"Local gain {curve.MinLocalGain:F2}–{curve.MaxLocalGain:F2} outside " +
                $"{settings.curveMinLocalGain:F1}–{settings.curveMaxLocalGain:F1} (vision angle is not monotonic there).";
        if (curve.GlobalGain < settings.curveMinGlobalGain || curve.GlobalGain > settings.curveMaxGlobalGain)
            return $"Overall gain {curve.GlobalGain:F2} outside {settings.curveMinGlobalGain:F2}–" +
                $"{settings.curveMaxGlobalGain:F2}: looks like a BLE range/direction problem, not a model error; recalibrate BLE.";
        return "";
    }

    /// <summary>Gaussian elimination with partial pivoting; a is overwritten.</summary>
    private static bool SolveLinear(double[,] a, double[] b, int n, double[] x)
    {
        var m = (double[,])a.Clone();
        var v = (double[])b.Clone();
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < n; r++)
                if (Math.Abs(m[r, col]) > Math.Abs(m[pivot, col])) pivot = r;
            if (Math.Abs(m[pivot, col]) < 1e-12) return false;
            if (pivot != col)
            {
                for (int q = 0; q < n; q++) { double t = m[col, q]; m[col, q] = m[pivot, q]; m[pivot, q] = t; }
                double tv = v[col]; v[col] = v[pivot]; v[pivot] = tv;
            }
            for (int r = col + 1; r < n; r++)
            {
                double f = m[r, col] / m[col, col];
                if (f == 0) continue;
                for (int q = col; q < n; q++) m[r, q] -= f * m[col, q];
                v[r] -= f * v[col];
            }
        }
        for (int r = n - 1; r >= 0; r--)
        {
            double sum = v[r];
            for (int q = r + 1; q < n; q++) sum -= m[r, q] * x[q];
            x[r] = sum / m[r, r];
        }
        return true;
    }

    private static void CopyNoise(VisionCalibrationProfile target, VisionCalibrationProfile source)
    {
        target.residual_rms_deg = source.residual_rms_deg;
        target.residual_mad_sigma_deg = source.residual_mad_sigma_deg;
        target.noise_std_deg = source.noise_std_deg;
        target.blowup_count = source.blowup_count;
        target.blowup_rate = source.blowup_rate;
        target.vision_clamp_rate = source.vision_clamp_rate;
        target.ble_clamp_rate = source.ble_clamp_rate;
        target.inlier_count = source.inlier_count;
        target.confidence_bin_sigma_csv = source.confidence_bin_sigma_csv;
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
        if (!profile.tau_only && GapWorsened(profile.holdout_fitted_max_gap_sec, profile.holdout_identity_max_gap_sec))
        { reason = "stored no-update gap is too long"; return false; }
        if (!profile.tau_only
            && Mathf.Abs(profile.holdout_signed_bias_fitted) >= Mathf.Abs(profile.holdout_signed_bias_identity))
        { reason = "stored signed bias did not improve"; return false; }
        if (profile.curve_applied)
        {
            float[] knots = profile.curve_knots_raw_deg, corr = profile.curve_correction_deg;
            if (!VisionAngleCorrection.HasCurve(knots, corr)) { reason = "curve is malformed"; return false; }
            for (int i = 0; i < knots.Length; i++)
            {
                if (!IsFinite(knots[i]) || !IsFinite(corr[i]) || Mathf.Abs(corr[i]) > 45f)
                { reason = "curve value is invalid"; return false; }
                if (i > 0)
                {
                    float dk = knots[i] - knots[i - 1];
                    if (dk <= 0f) { reason = "curve knots are not increasing"; return false; }
                    float g = 1f + (corr[i] - corr[i - 1]) / dk;
                    if (g < 0.3f || g > 3f) { reason = "curve is not monotonic"; return false; }
                }
            }
        }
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

    /// <summary>Same motion test as the ArmTooStill rule, on the fit pairs' BLE rates.</summary>
    private static bool IsSlowSweep(float[] rates, int count, VisionCalibrationSettings settings)
    {
        if (count == 0) return true;
        var abs = new float[count];
        int fast = 0;
        for (int i = 0; i < count; i++)
        {
            abs[i] = Mathf.Abs(rates[i]);
            if (abs[i] > 30f) fast++;
        }
        Array.Sort(abs);
        return fast < settings.minimumFastSamples
            || QuantileSorted(abs, count, 0.90f) < settings.minimumRateP90DegPerSec;
    }

    private static VisionCalibrationRejectReason CheckAdequacy(SegmentMetrics fit,
        SegmentMetrics holdout, VisionCalibrationSettings settings, bool slowSweep)
    {
        if (fit.Count < settings.minimumFitSamples)
            return VisionCalibrationRejectReason.TooFewSamples;
        if (holdout.Count < settings.minimumHoldoutSamples)
            return VisionCalibrationRejectReason.HoldoutInadequate;
        if (fit.BleSpan < settings.minimumBleSpanDeg || holdout.BleSpan < settings.minimumBleSpanDeg
            || fit.VisionSpan < settings.minimumVisionSpanDeg || holdout.VisionSpan < settings.minimumVisionSpanDeg)
            return VisionCalibrationRejectReason.InsufficientSpan;
        if (settings.rejectSlowSweeps
            && (fit.FastCount < settings.minimumFastSamples || holdout.FastCount < settings.minimumFastSamples
                || fit.RateP90 < settings.minimumRateP90DegPerSec
                || holdout.RateP90 < settings.minimumRateP90DegPerSec))
            return VisionCalibrationRejectReason.ArmTooStill;
        // A slow sweep (fitted at tau = 0) still has to go both ways, but "moving" is judged at
        // the slow threshold: the 10/24 slow run's holdout had 91/77 samples each way above
        // 10°/s and only 16/24 above 30°/s.
        int fitPos = slowSweep ? fit.SlowPositiveCount : fit.PositiveCount;
        int fitNeg = slowSweep ? fit.SlowNegativeCount : fit.NegativeCount;
        int holdPos = slowSweep ? holdout.SlowPositiveCount : holdout.PositiveCount;
        int holdNeg = slowSweep ? holdout.SlowNegativeCount : holdout.NegativeCount;
        if (fitPos < settings.minimumDirectionSamples || fitNeg < settings.minimumDirectionSamples
            || holdPos < settings.minimumDirectionSamples || holdNeg < settings.minimumDirectionSamples)
            return VisionCalibrationRejectReason.SingleDirectionSweep;
        return VisionCalibrationRejectReason.None;
    }

    /// <summary>
    /// The correction must not create no-update gaps: fail when the corrected stream's longest
    /// gap is over 2 s or 1.5× the uncorrected one, but only if the correction made it longer.
    /// A gap already in the uncorrected stream (the arm out of view, a run of gate rejects) is
    /// a property of the recording, not of the correction; the 10/24 fast run was rejected
    /// for a 2.03 s gap present before any correction.
    /// </summary>
    private static bool GapWorsened(float fittedMaxGap, float identityMaxGap)
        => fittedMaxGap > identityMaxGap + 0.001f
           && (fittedMaxGap > 2f || fittedMaxGap > identityMaxGap * 1.5f + 0.001f);

    private static VisionCalibrationRejectReason CheckHoldout(SegmentMetrics m)
    {
        if (m.MedianIdentity <= Epsilon
            || (m.MedianIdentity - m.MedianFitted) / m.MedianIdentity < 0.20f)
            return VisionCalibrationRejectReason.HoldoutDidNotImprove;
        if (m.P95Fitted > m.P95Identity * 1.05f)
            return VisionCalibrationRejectReason.HoldoutTailDegraded;
        if (m.FittedYield < m.IdentityYield - 0.10f)
            return VisionCalibrationRejectReason.AcceptedYieldDropped;
        if (GapWorsened(m.FittedMaxGap, m.IdentityMaxGap))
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
            if (!observation.Source.CarriesNetworkAngle()
                || !IsFinite(observation.RawAngleDeg) || observation.WasClamped) continue;
            if (settings.fitGatePassingOnly && IsModelQualityRejection(observation.RejectReason)) continue;
            if (observation.RawAngleDeg < settings.physicalMinDeg - settings.physicalRangePaddingDeg
                || observation.RawAngleDeg > settings.physicalMaxDeg + settings.physicalRangePaddingDeg) continue;
            float targetTime = observation.CaptureTimestamp + tau;
            if (!TryInterpolate(ble, bleCount, targetTime, settings.interpolationGapSec,
                out float raw, out float unclamped, out float clamped, out bool bleClamped,
                out float gapBefore, out float gapAfter)) continue;
            if (bleClamped && !(settings.includeSoftClampedBle
                && unclamped >= settings.physicalMinDeg - settings.physicalRangePaddingDeg
                && unclamped <= settings.physicalMaxDeg + settings.physicalRangePaddingDeg)) continue;
            float rateWindow = Mathf.Max(0.040f, 3f / Mathf.Max(1f, ObservedRateBle(ble, bleCount)));
            float rate = EstimateRate(ble, bleCount, targetTime, rateWindow, settings.interpolationGapSec);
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

    /// <summary>
    /// BLE at a timestamp, interpolated exactly as the solver pairs observations, plus the
    /// BLE rate. For the sweep file's rows that the fit skipped (gate rejects).
    /// </summary>
    public static bool TryBleAt(VisionBleSample[] ble, int count, float timestamp,
        VisionCalibrationSettings settings, out VisionCalibrationPairedSample pair)
    {
        pair = default;
        if (ble == null || count < 2) return false;
        if (!TryInterpolate(ble, count, timestamp, settings.interpolationGapSec,
            out float raw, out float unclamped, out float clamped, out bool wasClamped,
            out float gapBefore, out float gapAfter)) return false;
        float rateWindow = Mathf.Max(0.040f, 3f / Mathf.Max(1f, ObservedRateBle(ble, count)));
        pair = new VisionCalibrationPairedSample
        {
            BleTimestampUsed = timestamp,
            GapBeforeSec = gapBefore,
            GapAfterSec = gapAfter,
            BleRawDeg = raw,
            BleModelUnclampedDeg = unclamped,
            BleModelClampedDeg = clamped,
            IdentityBleModelUnclampedDeg = unclamped,
            BleWasClamped = wasClamped,
            BleRateDegPerSec = EstimateRate(ble, count, timestamp, rateWindow, settings.interpolationGapSec),
        };
        return true;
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

    private static float EstimateRate(VisionBleSample[] ble, int count, float t, float halfWindow,
        float maxGap)
    {
        if (!TryInterpolate(ble, count, t - halfWindow, maxGap,
            out _, out float before, out _, out _, out _, out _)) return 0f;
        if (!TryInterpolate(ble, count, t + halfWindow, maxGap,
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
        => EvaluateSegment(observations, paired, count, holdout, r => gain * r + bias, settings);

    private static SegmentMetrics EvaluateSegment(VisionCalibrationObservation[] observations,
        VisionCalibrationPairedSample[] paired, int count, bool holdout,
        Func<float, float> map, VisionCalibrationSettings settings)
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
        int slowPositive = 0, slowNegative = 0;
        float lastIdentity = float.NaN, lastFitted = float.NaN, maxIdentityGap = 0f, maxFittedGap = 0f;
        int write = 0;
        for (int i = 0; i < count; i++)
        {
            if (paired[i].Holdout != holdout) continue;
            VisionCalibrationPairedSample p = paired[i];
            VisionCalibrationObservation o = observations[p.ObservationIndex];
            float identityResidual = p.IdentityBleModelUnclampedDeg - o.RawAngleDeg;
            float fittedResidual = p.BleModelUnclampedDeg - map(o.RawAngleDeg);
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
            if (p.BleRateDegPerSec > settings.slowSweepDirectionRateDegPerSec) slowPositive++;
            if (p.BleRateDegPerSec < -settings.slowSweepDirectionRateDegPerSec) slowNegative++;
            if (p.BleRateDegPerSec > 30f) { positive++; flex += Mathf.Abs(fittedResidual); flexN++; }
            if (p.BleRateDegPerSec < -30f) { negative++; extend += Mathf.Abs(fittedResidual); extendN++; }
            if (Mathf.Abs(p.BleRateDegPerSec) > 30f) { fastCount++; fast += Mathf.Abs(fittedResidual); fastN++; }
            else { slow += Mathf.Abs(fittedResidual); slowN++; }
            bool baseGate = o.ScaledConfidence > 0f && !IsModelQualityRejection(o.RejectReason);
            // Same gate as HingeAngleEstimator: up to physicalRangePaddingDeg past a limit is
            // clamped and kept, further is rejected. Without the padding a correction that
            // (rightly) puts full extension at 0 deg counted half the stop readings as
            // rejected and failed the update-gap check.
            float lowGate = settings.physicalMinDeg - settings.physicalRangePaddingDeg;
            float highGate = settings.physicalMaxDeg + settings.physicalRangePaddingDeg;
            bool identityOk = baseGate && o.RawAngleDeg >= lowGate && o.RawAngleDeg <= highGate;
            float corrected = map(o.RawAngleDeg);
            bool fittedOk = baseGate && corrected >= lowGate && corrected <= highGate;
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
            SlowPositiveCount = slowPositive,
            SlowNegativeCount = slowNegative,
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
        int count, Func<float, float> map, VisionCalibrationSettings settings, float[] scratch)
    {
        double squared = 0; int n = 0, blowups = 0, visionClamped = 0, bleClamped = 0;
        float[] confidence = new float[count], absResidual = new float[count];
        for (int i = 0; i < count; i++)
        {
            VisionCalibrationPairedSample pair = paired[i];
            VisionCalibrationObservation observation = observations[pair.ObservationIndex];
            if (pair.Holdout || !observation.PassedEstimatorGates) continue;
            float residual = pair.BleModelUnclampedDeg - map(observation.RawAngleDeg);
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
