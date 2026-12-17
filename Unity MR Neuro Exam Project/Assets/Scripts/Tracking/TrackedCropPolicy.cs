using UnityEngine;

/// <summary>
/// BlazePose-style tracked crop, as pure math (BlazePose report Rec. 2).
///
/// The arc crop frames the forearm's whole physical sweep, so the arm fills only part of
/// the network input and, on the headset, the crop saturates at the full 960 px. While
/// tracking is locked the crop only has to cover where the forearm can be by the time the
/// next frame is seen: the predicted hinge angle plus a margin that grows with the hinge
/// rate. <see cref="ArcCropSolver"/> already takes the hinge range as an input, so the
/// tracked crop is that solver run over a narrow window with a tighter padding.
///
/// The model must have been trained on crops of this size (RobotKeypointTraining
/// augment.p_recrop). ft_014 was not: it reads crop scale as an angle cue and fails on
/// tight crops, so the detector keeps this off by default.
/// </summary>
public static class TrackedCropPolicy
{
    /// <summary>
    /// Hinge window (min, max) in model-convention degrees for the next crop.
    /// </summary>
    /// <param name="predictedDeg">Best current hinge estimate.</param>
    /// <param name="rateDegPerSec">Signed hinge rate; only its magnitude widens the window,
    /// on both sides, because the rate estimate lags direction changes.</param>
    /// <param name="minHalfWindowDeg">Half-width when the arm is still.</param>
    /// <param name="horizonSec">How far ahead the crop must hold: capture-to-result latency
    /// plus one detection period.</param>
    /// <param name="rateGain">Safety factor on rate × horizon.</param>
    /// <param name="physicalRangeDeg">(min, max) the hinge can reach; the window is clipped
    /// to it but never made narrower than minHalfWindowDeg on the inside.</param>
    public static Vector2 HingeWindow(float predictedDeg, float rateDegPerSec,
        float minHalfWindowDeg, float horizonSec, float rateGain, Vector2 physicalRangeDeg)
    {
        float lo = Mathf.Min(physicalRangeDeg.x, physicalRangeDeg.y);
        float hi = Mathf.Max(physicalRangeDeg.x, physicalRangeDeg.y);
        float half = Mathf.Max(Mathf.Max(0f, minHalfWindowDeg),
            Mathf.Abs(rateDegPerSec) * Mathf.Max(0f, horizonSec) * Mathf.Max(0f, rateGain));
        float centre = Mathf.Clamp(predictedDeg, lo, hi);
        float min = Mathf.Max(lo, centre - half);
        float max = Mathf.Min(hi, centre + half);
        // At a stop the window is one-sided; keep its full width by extending inward.
        float want = Mathf.Min(2f * half, hi - lo);
        if (max - min < want)
        {
            if (min <= lo) max = Mathf.Min(hi, min + want);
            else min = Mathf.Max(lo, max - want);
        }
        return new Vector2(min, max);
    }

    /// <summary>
    /// Hinge window from a BLE Kalman prediction at the frame's capture time (BleHingePredictor).
    /// The centre is the predicted angle; the half-width is the larger of the still-arm minimum
    /// and sigmaK x the filter's angle sigma plus |rate| x residualSec (slack for capture-time
    /// uncertainty). Same clipping/one-sided-extension rules as <see cref="HingeWindow"/>.
    /// </summary>
    public static Vector2 HingeWindowFromPrediction(float predictedDeg, float sigmaDeg, float rateDegPerSec,
        float minHalfWindowDeg, float sigmaK, float residualSec, Vector2 physicalRangeDeg)
    {
        float lo = Mathf.Min(physicalRangeDeg.x, physicalRangeDeg.y);
        float hi = Mathf.Max(physicalRangeDeg.x, physicalRangeDeg.y);
        float half = Mathf.Max(Mathf.Max(0f, minHalfWindowDeg),
            Mathf.Max(0f, sigmaK) * Mathf.Max(0f, sigmaDeg)
            + Mathf.Abs(rateDegPerSec) * Mathf.Max(0f, residualSec));
        float centre = Mathf.Clamp(predictedDeg, lo, hi);
        float min = Mathf.Max(lo, centre - half);
        float max = Mathf.Min(hi, centre + half);
        float want = Mathf.Min(2f * half, hi - lo);
        if (max - min < want)
        {
            if (min <= lo) max = Mathf.Min(hi, min + want);
            else min = Mathf.Max(lo, max - want);
        }
        return new Vector2(min, max);
    }

    /// <summary>
    /// Whether the next crop may be tracked. Requires a run of strong detections on the
    /// current lock, and forces a full-sweep crop every <paramref name="refreshSec"/> so a
    /// wrong lock cannot persist (BlazePose relies on its presence score for this; the
    /// anchored arc crop is a stronger check and costs one frame).
    /// </summary>
    public static bool IsLocked(bool enabled, bool priorsValid, int consecutiveStrong,
        int lockDetections, float secondsSinceFullSweep, float refreshSec)
    {
        return enabled && priorsValid
            && consecutiveStrong >= Mathf.Max(1, lockDetections)
            && (refreshSec <= 0f || secondsSinceFullSweep < refreshSec);
    }

    /// <summary>
    /// Solves the next crop. While locked, the narrow window is tried first; if it fails
    /// (projection behind the camera or bbox off-screen) the full sweep is re-solved in the
    /// same frame. The narrow window fails long before the full sweep does, because its
    /// tighter padding and smaller hinge range leave less of the arm on screen near the frame
    /// edge. Before this fallback the detector reused the last crop rect instead, which the
    /// estimator rejects as CropOutOfDistribution even when the detection is strong — and a
    /// strong detection kept the lock, so the loop lasted until the full-sweep refresh
    /// (condition replay 2026-11-29: 55 of 1000 v004 frames, runs up to 1.4 s).
    /// </summary>
    /// <param name="fullSweep">The arc-crop input for the full hinge range and normal padding.</param>
    /// <param name="locked">Result of <see cref="IsLocked"/>.</param>
    /// <param name="window">Narrow hinge window (<see cref="HingeWindow"/>); ignored when not locked.</param>
    /// <param name="trackedPadding">Crop padding for the narrow window.</param>
    /// <param name="usedTracked">True when the returned crop is the narrow one.</param>
    /// <param name="trackedFailed">True when the narrow window was tried and failed.</param>
    public static ArcCropSolver.Result Solve(in ArcCropSolver.Input fullSweep, bool locked,
        Vector2 window, float trackedPadding, out bool usedTracked, out bool trackedFailed)
    {
        trackedFailed = false;
        if (locked)
        {
            ArcCropSolver.Input narrow = fullSweep;
            narrow.HingeRangeDeg = window;
            narrow.CropPadding = trackedPadding;
            ArcCropSolver.Result tracked = ArcCropSolver.Solve(narrow);
            if (tracked.Ok)
            {
                usedTracked = true;
                return tracked;
            }
            trackedFailed = true;
        }
        usedTracked = false;
        return ArcCropSolver.Solve(fullSweep);
    }

    /// <summary>Exponentially smoothed hinge rate from successive prior angles.</summary>
    public static float UpdateRate(float previousRate, float previousAngleDeg, float angleDeg,
        float dtSec, float smoothingTimeSec)
    {
        if (dtSec <= 1e-4f) return previousRate;
        float instant = (angleDeg - previousAngleDeg) / dtSec;
        float alpha = smoothingTimeSec > 0f ? 1f - Mathf.Exp(-dtSec / smoothingTimeSec) : 1f;
        return Mathf.Lerp(previousRate, instant, alpha);
    }
}
