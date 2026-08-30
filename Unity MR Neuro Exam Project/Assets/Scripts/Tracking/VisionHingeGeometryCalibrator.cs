using UnityEngine;

/// <summary>
/// Learns a hinge-angle coordinate frame directly from detected hinge/mid/tip rays.
/// It deliberately has no Transform, anchor, splat, or rendered-arm dependency.
///
/// Calibration contract:
///   1. Hold the physical forearm at the configured neutral angle while the neutral
///      samples are collected.
///   2. Bend the arm far enough to expose the hinge plane. The first clear bend fixes
///      the sign so flexion is negative, matching the current robot convention.
///
/// The midpoint ray supplies the projective constraint that recovers the 3-D segment
/// direction from one monocular frame. A configured metric length then fixes only the
/// display/reprojection depth; it does not affect the recovered angle.
/// </summary>
public sealed class VisionHingeGeometryCalibrator
{
    public enum CalibrationState
    {
        CollectingNeutral,
        AwaitingMotion,
        Ready,
    }

    public struct Observation
    {
        public Vector3 HingeWorld;
        public Vector3 TipWorld;
        public Vector3 DirectionWorld;
        public float HingeDepthM;
        public float MidpointConsistencyPx;
    }

    public struct Estimate
    {
        public float AngleDeg;
        public float SignedDeltaDeg;
        public float RmsPx;
        public float TipErrorPx;
        public float MidErrorPx;
        public float PlaneErrorDeg;
        public float MidpointConsistencyPx;
        public float CalibrationQuality;
        public float HingeDepthM;
        public Vector2 PredictedHingePixel;
        public Vector2 PredictedMidPixel;
        public Vector2 PredictedTipPixel;
    }

    private readonly float _forearmLengthM;
    private readonly float _midFraction;
    private readonly float _minConfidence;
    private readonly int _neutralSampleTarget;
    private readonly float _neutralStabilityDeg;
    private readonly float _minAxisMotionDeg;
    private readonly int _axisSampleTarget;
    private readonly float _neutralAngleDeg;
    private readonly float _minDepthM;
    private readonly float _maxDepthM;
    private readonly float _maxCalibrationMidpointErrorPx;

    private Vector3 _neutralSum;
    private Vector3 _zeroDirectionWorld;
    private Vector3 _axisWorld;
    private int _neutralSamples;
    private int _axisSamples;

    public CalibrationState State { get; private set; }
    public int NeutralSamples => _neutralSamples;
    public int NeutralSampleTarget => _neutralSampleTarget;
    public int AxisSamples => _axisSamples;
    public int AxisSampleTarget => _axisSampleTarget;
    public Vector3 ZeroDirectionWorld => _zeroDirectionWorld;
    public Vector3 AxisWorld => _axisWorld;

    public VisionHingeGeometryCalibrator(
        float forearmLengthM,
        float midFraction,
        float minConfidence,
        int neutralSampleTarget,
        float neutralStabilityDeg,
        float minAxisMotionDeg,
        int axisSampleTarget,
        float neutralAngleDeg,
        float minDepthM,
        float maxDepthM,
        float maxCalibrationMidpointErrorPx)
    {
        _forearmLengthM = Mathf.Max(forearmLengthM, 0.01f);
        _midFraction = Mathf.Clamp(midFraction, 0.05f, 0.95f);
        _minConfidence = Mathf.Clamp01(minConfidence);
        _neutralSampleTarget = Mathf.Max(neutralSampleTarget, 2);
        _neutralStabilityDeg = Mathf.Max(neutralStabilityDeg, 0.1f);
        _minAxisMotionDeg = Mathf.Max(minAxisMotionDeg, 1f);
        _axisSampleTarget = Mathf.Max(axisSampleTarget, 1);
        _neutralAngleDeg = neutralAngleDeg;
        _minDepthM = Mathf.Max(minDepthM, 0.01f);
        _maxDepthM = Mathf.Max(maxDepthM, _minDepthM + 0.01f);
        _maxCalibrationMidpointErrorPx = Mathf.Max(maxCalibrationMidpointErrorPx, 1f);
        Reset();
    }

    public void Reset()
    {
        State = CalibrationState.CollectingNeutral;
        _neutralSum = Vector3.zero;
        _zeroDirectionWorld = Vector3.zero;
        _axisWorld = Vector3.zero;
        _neutralSamples = 0;
        _axisSamples = 0;
    }

    /// <summary>
    /// Advances calibration and, once ready, returns a vision-only hinge estimate.
    /// False means either the current observation is unusable or calibration still
    /// needs neutral/motion samples; callers can inspect <see cref="State"/>.
    /// </summary>
    public bool TryProcess(in ForearmDetection det, out Estimate estimate)
    {
        estimate = default;

        if (det.HingeConfidence < _minConfidence
            || det.MidConfidence < _minConfidence
            || det.TipConfidence < _minConfidence
            || !TryReconstructObservation(det.HingePixel, det.MidPixel, det.TipPixel,
                det.Intrinsics, det.CameraToWorld, _forearmLengthM, _midFraction,
                _minDepthM, _maxDepthM, out Observation observation))
        {
            return false;
        }

        // Neutral and axis calibration use only frames whose three rays agree with
        // the authored midpoint definition. Bad labels must not become calibration.
        bool calibrationGrade = observation.MidpointConsistencyPx
            <= _maxCalibrationMidpointErrorPx;

        if (State == CalibrationState.CollectingNeutral)
        {
            if (!calibrationGrade) return false;
            AccumulateNeutral(observation.DirectionWorld);
            return false;
        }

        if (State == CalibrationState.AwaitingMotion)
        {
            if (!calibrationGrade) return false;
            AccumulateAxis(observation.DirectionWorld);
            if (State != CalibrationState.Ready) return false;
        }
        else
        {
            UpdateAxis(observation.DirectionWorld);
        }

        return TryBuildEstimate(det, observation, out estimate);
    }

    private void AccumulateNeutral(Vector3 directionWorld)
    {
        directionWorld.Normalize();
        if (_neutralSamples > 0)
        {
            Vector3 mean = _neutralSum.normalized;
            if (Vector3.Angle(mean, directionWorld) > _neutralStabilityDeg)
            {
                // The arm moved during the hold. Restart from the newest direction
                // instead of averaging two different physical angles into zero.
                _neutralSum = directionWorld;
                _neutralSamples = 1;
                return;
            }
        }

        _neutralSum += directionWorld;
        _neutralSamples++;
        if (_neutralSamples < _neutralSampleTarget) return;

        _zeroDirectionWorld = _neutralSum.normalized;
        State = CalibrationState.AwaitingMotion;
    }

    private void AccumulateAxis(Vector3 directionWorld)
    {
        float motionDeg = Vector3.Angle(_zeroDirectionWorld, directionWorld);
        if (motionDeg < _minAxisMotionDeg) return;

        Vector3 candidate = Vector3.Cross(_zeroDirectionWorld, directionWorld);
        if (candidate.sqrMagnitude < 1e-8f) return;
        candidate.Normalize();

        if (_axisSamples == 0)
        {
            // Make the first observed bend negative, matching the active robot's
            // [-145, +5] model convention.
            _axisWorld = -candidate;
        }
        else
        {
            if (Vector3.Dot(candidate, _axisWorld) < 0f) candidate = -candidate;
            _axisWorld = (_axisWorld * _axisSamples + candidate).normalized;
        }

        _axisSamples++;
        if (_axisSamples >= _axisSampleTarget)
            State = CalibrationState.Ready;
    }

    private void UpdateAxis(Vector3 directionWorld)
    {
        float motionDeg = Vector3.Angle(_zeroDirectionWorld, directionWorld);
        if (motionDeg < _minAxisMotionDeg) return;

        Vector3 candidate = Vector3.Cross(_zeroDirectionWorld, directionWorld);
        if (candidate.sqrMagnitude < 1e-8f) return;
        candidate.Normalize();
        if (Vector3.Dot(candidate, _axisWorld) < 0f) candidate = -candidate;

        // Slow online refinement absorbs detector noise while preserving the
        // calibration sign and avoiding an ever-growing sample accumulator.
        _axisWorld = Vector3.Slerp(_axisWorld, candidate, 0.02f).normalized;
        _axisSamples++;
    }

    private bool TryBuildEstimate(in ForearmDetection det, in Observation observation,
        out Estimate estimate)
    {
        estimate = default;
        if (_axisWorld.sqrMagnitude < 0.99f || _zeroDirectionWorld.sqrMagnitude < 0.99f)
            return false;

        Vector3 zeroInPlane = Vector3.ProjectOnPlane(_zeroDirectionWorld, _axisWorld);
        Vector3 observedInPlane = Vector3.ProjectOnPlane(observation.DirectionWorld, _axisWorld);
        if (zeroInPlane.sqrMagnitude < 1e-8f || observedInPlane.sqrMagnitude < 1e-8f)
            return false;
        zeroInPlane.Normalize();
        observedInPlane.Normalize();

        float signedDelta = Vector3.SignedAngle(zeroInPlane, observedInPlane, _axisWorld);
        float angleDeg = _neutralAngleDeg + signedDelta;
        Vector3 predictedDirection = Quaternion.AngleAxis(signedDelta, _axisWorld) * zeroInPlane;
        predictedDirection.Normalize();

        Vector3 predictedTipWorld = observation.HingeWorld
            + predictedDirection * _forearmLengthM;
        Vector3 predictedMidWorld = observation.HingeWorld
            + predictedDirection * (_forearmLengthM * _midFraction);
        Matrix4x4 worldToCamera = det.CameraToWorld.inverse;
        if (!HingeAngleEstimator.ProjectToPixel(predictedTipWorld, worldToCamera,
                det.Intrinsics, out Vector2 predictedTip)
            || !HingeAngleEstimator.ProjectToPixel(predictedMidWorld, worldToCamera,
                det.Intrinsics, out Vector2 predictedMid))
        {
            return false;
        }

        float tipError = Vector2.Distance(predictedTip, det.TipPixel);
        float midError = Vector2.Distance(predictedMid, det.MidPixel);
        float weightSum = det.TipConfidence + det.MidConfidence;
        float rms = weightSum > 1e-6f
            ? Mathf.Sqrt((det.TipConfidence * tipError * tipError
                        + det.MidConfidence * midError * midError) / weightSum)
            : float.PositiveInfinity;

        float axisDot = Mathf.Clamp(Mathf.Abs(
            Vector3.Dot(observation.DirectionWorld, _axisWorld)), 0f, 1f);
        float planeErrorDeg = Mathf.Asin(axisDot) * Mathf.Rad2Deg;
        float planeQuality = 1f / (1f + Mathf.Pow(planeErrorDeg / 6f, 2f));
        float midpointQuality = 1f / (1f + Mathf.Pow(
            observation.MidpointConsistencyPx / 24f, 2f));
        float sampleQuality = Mathf.Clamp01((float)_axisSamples
            / Mathf.Max(_axisSampleTarget * 2f, 1f));

        estimate = new Estimate
        {
            AngleDeg = angleDeg,
            SignedDeltaDeg = signedDelta,
            RmsPx = rms,
            TipErrorPx = tipError,
            MidErrorPx = midError,
            PlaneErrorDeg = planeErrorDeg,
            MidpointConsistencyPx = observation.MidpointConsistencyPx,
            CalibrationQuality = planeQuality * midpointQuality
                * Mathf.Lerp(0.75f, 1f, sampleQuality),
            HingeDepthM = observation.HingeDepthM,
            PredictedHingePixel = det.HingePixel,
            PredictedMidPixel = predictedMid,
            PredictedTipPixel = predictedTip,
        };
        return true;
    }

    /// <summary>
    /// Reconstructs the world-space hinge-to-tip direction from three camera rays.
    /// The equation (1-f)H + fT = M is homogeneous in depth; its null-space gives
    /// the tip/hinge depth ratio, and the known physical length fixes metric scale.
    /// </summary>
    public static bool TryReconstructObservation(
        Vector2 hingePixel,
        Vector2 midPixel,
        Vector2 tipPixel,
        in CameraIntrinsics intr,
        in Matrix4x4 cameraToWorld,
        float forearmLengthM,
        float midFraction,
        float minDepthM,
        float maxDepthM,
        out Observation observation)
    {
        observation = default;
        if (intr.fx <= 1e-4f || intr.fy <= 1e-4f
            || intr.width <= 0 || intr.height <= 0
            || forearmLengthM <= 1e-4f
            || midFraction <= 0f || midFraction >= 1f)
        {
            return false;
        }

        Vector3 h = PixelToCameraHomogeneous(hingePixel, intr);
        Vector3 m = PixelToCameraHomogeneous(midPixel, intr);
        Vector3 t = PixelToCameraHomogeneous(tipPixel, intr);

        // Extremely short image baselines make depth ratio noise explode.
        if (Vector2.Distance(hingePixel, tipPixel) < 20f
            || Vector2.Distance(hingePixel, midPixel) < 8f)
        {
            return false;
        }

        Vector3 a = (1f - midFraction) * Vector3.Cross(h, m);
        Vector3 b = midFraction * Vector3.Cross(t, m);
        float bSq = b.sqrMagnitude;
        if (bSq < 1e-10f) return false;

        float tipToHingeDepthRatio = -Vector3.Dot(a, b) / bSq;
        if (!IsFinite(tipToHingeDepthRatio) || tipToHingeDepthRatio <= 0.02f)
            return false;

        Vector3 rawSegment = tipToHingeDepthRatio * t - h;
        float rawLength = rawSegment.magnitude;
        if (!IsFinite(rawLength) || rawLength < 1e-6f) return false;

        float metricScale = forearmLengthM / rawLength;
        Vector3 hingeCamera = metricScale * h;
        Vector3 tipCamera = metricScale * tipToHingeDepthRatio * t;
        float hingeDepthM = hingeCamera.z;
        float tipDepthM = tipCamera.z;
        if (!IsFinite(hingeDepthM) || !IsFinite(tipDepthM)
            || hingeDepthM < minDepthM || hingeDepthM > maxDepthM
            || tipDepthM <= 0.02f)
        {
            return false;
        }

        Vector3 midpointCamera = Vector3.Lerp(hingeCamera, tipCamera, midFraction);
        Vector3 hingeWorld = cameraToWorld.MultiplyPoint3x4(hingeCamera);
        Vector3 tipWorld = cameraToWorld.MultiplyPoint3x4(tipCamera);
        Vector3 midpointWorld = cameraToWorld.MultiplyPoint3x4(midpointCamera);
        Vector3 directionWorld = (tipWorld - hingeWorld).normalized;
        if (directionWorld.sqrMagnitude < 0.99f
            || !HingeAngleEstimator.ProjectToPixel(midpointWorld, cameraToWorld.inverse,
                intr, out Vector2 reconstructedMid))
        {
            return false;
        }

        observation = new Observation
        {
            HingeWorld = hingeWorld,
            TipWorld = tipWorld,
            DirectionWorld = directionWorld,
            HingeDepthM = hingeDepthM,
            MidpointConsistencyPx = Vector2.Distance(reconstructedMid, midPixel),
        };
        return true;
    }

    private static Vector3 PixelToCameraHomogeneous(Vector2 pixel, in CameraIntrinsics intr)
    {
        return new Vector3(
            (pixel.x - intr.cx) / intr.fx,
            (intr.height - pixel.y - intr.cy) / intr.fy,
            1f);
    }

    private static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }
}
