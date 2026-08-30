using UnityEngine;

/// <summary>
/// Turns raw network output into a <see cref="ForearmDetection"/>: heatmap peaks,
/// crop→full-frame mapping, the confidence floor, the collinearity gate, the
/// angle/keypoint consistency measurement, and the detector-stage trust bits.
///
/// Split out of <see cref="ForearmKeypointDetector"/> for the same reason as
/// <see cref="ArcCropSolver"/>: the offline replay harness has to produce the
/// detections the device would produce, and the only way to guarantee that is for
/// both to run this code. The detector keeps the parts that are genuinely its own —
/// heatmap visualisation, per-frame logging, diagnostic counters.
/// </summary>
public static class DetectionBuilder
{
    /// <summary>Detector settings the mapping depends on. All serialized on
    /// ForearmKeypointDetector; passed explicitly so nothing here reads scene state.</summary>
    public struct Settings
    {
        public int HeatmapSize;
        public int ModelInputSize;
        public float MinPeakConfidence;
        /// <summary>How far off the tip↔hinge line the mid keypoint may sit, as a
        /// fraction of the projected arm length, before mid is treated as a
        /// mis-detection. Scales with apparent arm size because heatmap quantisation
        /// alone is ~crop/48 px.</summary>
        public float MidOffLineFrac;

        public static Settings Default => new Settings
        {
            HeatmapSize = 48,
            ModelInputSize = 192,
            MinPeakConfidence = 0.15f,
            MidOffLineFrac = 0.12f,
        };
    }

    /// <summary>Pre-threshold peak values, which the thresholded confidences in the
    /// detection destroy. Diagnostics only: a flat channel (~0.0) and one sitting just
    /// under the floor (~0.14) are different failures and must stay distinguishable.</summary>
    public struct Peaks
    {
        public float TipX, TipY, RawTipConf;
        public float MidX, MidY, RawMidConf;
        public float HingeX, HingeY, RawHingeConf;
        /// <summary>True when the collinearity gate is what zeroed mid, rather than the
        /// confidence floor.</summary>
        public bool MidSuppressedByCollinearity;
    }

    /// <summary>
    /// Mean distance, in MODEL-INPUT pixels, between the coordinate head's
    /// keypoints_norm and the heatmap peaks, over the keypoints the heatmap actually
    /// found. angle_degrees is derived from keypoints_norm, so this is an internal
    /// consistency check on the angle that needs no geometry, base pose or anchor.
    ///
    /// The head's output range is not recorded anywhere in the graph, so both
    /// conventions are scored and the better one is taken: [0,1] normalised, or
    /// symmetric [-1,1]. Taking the min is safe because a head in the OTHER convention
    /// is off by half the input size and cannot win by accident.
    /// </summary>
    public static float AngleKeypointDisagreementPx(float[] kpNorm, in Settings s,
        float tipX, float tipY, float midX, float midY, float hingeX, float hingeY,
        float tipConf, float midConf, float hingeConf)
    {
        if (kpNorm == null || kpNorm.Length < 6) return float.NaN;

        float sum01 = 0f, sumSym = 0f;
        int n = 0;
        float hmToInput = (float)s.ModelInputSize / s.HeatmapSize;
        for (int k = 0; k < 3; k++)
        {
            float conf = k == 0 ? tipConf : k == 1 ? midConf : hingeConf;
            if (conf <= 0f) continue;   // same validity rule as FrameTrust.PeakTip/Mid/Hinge

            float hx = (k == 0 ? tipX : k == 1 ? midX : hingeX) * hmToInput;
            float hy = (k == 0 ? tipY : k == 1 ? midY : hingeY) * hmToInput;

            float nx = kpNorm[k * 2];
            float ny = kpNorm[k * 2 + 1];

            float ax = nx * s.ModelInputSize;
            float ay = ny * s.ModelInputSize;
            sum01 += Mathf.Sqrt((ax - hx) * (ax - hx) + (ay - hy) * (ay - hy));

            float bx = (nx * 0.5f + 0.5f) * s.ModelInputSize;
            float by = (ny * 0.5f + 0.5f) * s.ModelInputSize;
            sumSym += Mathf.Sqrt((bx - hx) * (bx - hx) + (by - hy) * (by - hy));
            n++;
        }
        if (n == 0) return float.NaN;
        return Mathf.Min(sum01, sumSym) / n;
    }

    /// <summary>
    /// Build a detection from one inference result.
    /// </summary>
    /// <param name="hmData">Flat (1,3,H,W) heatmap output.</param>
    /// <param name="modelAngleDeg">angle_degrees output, or NaN.</param>
    /// <param name="modelHasAngleOutput">Whether the loaded graph exports an angle head
    /// at all — distinct from this frame's value being non-finite.</param>
    /// <param name="kpNorm">keypoints_norm output (6 floats), or null.</param>
    /// <param name="usedFlip">Whether the preprocess applied a vertical flip, in which
    /// case heatmap row 0 is the crop BOTTOM.</param>
    public static ForearmDetection Build(
        float[] hmData, float modelAngleDeg, bool modelHasAngleOutput, float[] kpNorm,
        in CameraFrameData frame, RectInt cropRegion, FrameTrust trust, bool usedFlip,
        in Settings s, float detectionTimeMs, out Peaks peaks)
    {
        int hmLen = s.HeatmapSize * s.HeatmapSize;

        ForearmKeypointDetector.ExtractPeakStatic(hmData, 0 * hmLen, hmLen, s.HeatmapSize,
            out float tipX, out float tipY, out float tipConf);
        ForearmKeypointDetector.ExtractPeakStatic(hmData, 1 * hmLen, hmLen, s.HeatmapSize,
            out float midX, out float midY, out float midConf);
        ForearmKeypointDetector.ExtractPeakStatic(hmData, 2 * hmLen, hmLen, s.HeatmapSize,
            out float hingeX, out float hingeY, out float hingeConf);

        peaks = new Peaks
        {
            TipX = tipX, TipY = tipY, RawTipConf = tipConf,
            MidX = midX, MidY = midY, RawMidConf = midConf,
            HingeX = hingeX, HingeY = hingeY, RawHingeConf = hingeConf,
        };

        float kpNormDisagreePx = AngleKeypointDisagreementPx(kpNorm, s,
            tipX, tipY, midX, midY, hingeX, hingeY, tipConf, midConf, hingeConf);

        // Map heatmap coords → crop coords → full-frame coords. Under a vertical flip
        // heatmap Y=0 is the crop BOTTOM, so the V mapping must compensate to produce
        // top-down full-frame coordinates.
        float tipU = tipX / s.HeatmapSize * cropRegion.width + cropRegion.x;
        float midU = midX / s.HeatmapSize * cropRegion.width + cropRegion.x;
        float hingeU = hingeX / s.HeatmapSize * cropRegion.width + cropRegion.x;
        float tipV, midV, hingeV;
        if (usedFlip)
        {
            tipV   = cropRegion.y + cropRegion.height - (tipY   / s.HeatmapSize * cropRegion.height);
            midV   = cropRegion.y + cropRegion.height - (midY   / s.HeatmapSize * cropRegion.height);
            hingeV = cropRegion.y + cropRegion.height - (hingeY / s.HeatmapSize * cropRegion.height);
        }
        else
        {
            tipV   = tipY   / s.HeatmapSize * cropRegion.height + cropRegion.y;
            midV   = midY   / s.HeatmapSize * cropRegion.height + cropRegion.y;
            hingeV = hingeY / s.HeatmapSize * cropRegion.height + cropRegion.y;
        }

        bool modelAngleValid = modelHasAngleOutput
            && !float.IsNaN(modelAngleDeg) && !float.IsInfinity(modelAngleDeg);
        // The angle head exports no uncertainty. Use the mean peak response of its three
        // jointly-trained heatmap heads as a soft image-quality score. Model-only
        // evidence: no anchor, virtual-arm pose or geometry.
        float modelAngleConfidence = modelAngleValid
            ? Mathf.Clamp01((peaks.RawTipConf + peaks.RawMidConf + peaks.RawHingeConf) / 3f)
            : 0f;

        if (tipConf   < s.MinPeakConfidence) tipConf   = 0f;
        if (midConf   < s.MinPeakConfidence) midConf   = 0f;
        if (hingeConf < s.MinPeakConfidence) hingeConf = 0f;

        // ── Collinearity gate ────────────────────────────────────
        // In any 2D projection of 3 collinear 3D points, mid must lie near the
        // tip↔hinge line.
        if (hingeConf > 0f && tipConf > 0f && midConf > 0f)
        {
            float tipHingeDist = Mathf.Sqrt(
                (tipU - hingeU) * (tipU - hingeU) + (tipV - hingeV) * (tipV - hingeV));
            if (tipHingeDist > 1f)
            {
                float triangleArea = 0.5f * Mathf.Abs(
                    (midU - tipU) * (hingeV - tipV) - (hingeU - tipU) * (midV - tipV));
                float midOffLinePx = 2f * triangleArea / tipHingeDist;
                if (midOffLinePx > tipHingeDist * s.MidOffLineFrac)
                {
                    midConf = 0f;
                    peaks.MidSuppressedByCollinearity = true;
                }
                else
                {
                    trust |= FrameTrust.Collinear;
                }
            }
        }

        if (tipConf   > 0f) trust |= FrameTrust.PeakTip;
        if (midConf   > 0f) trust |= FrameTrust.PeakMid;
        if (hingeConf > 0f) trust |= FrameTrust.PeakHinge;

        return new ForearmDetection
        {
            TipPixel = new Vector2(tipU, tipV),
            TipConfidence = tipConf,
            MidPixel = new Vector2(midU, midV),
            MidConfidence = midConf,
            HingePixel = new Vector2(hingeU, hingeV),
            HingeConfidence = hingeConf,
            ModelAngleAvailable = modelAngleValid,
            ModelAngleDeg = modelAngleDeg,
            ModelAngleConfidence = modelAngleConfidence,
            AngleKeypointDisagreementPx = kpNormDisagreePx,
            Intrinsics = frame.Intrinsics,
            CameraToWorld = frame.CameraToWorld,
            CaptureTimestamp = frame.Timestamp,
            DetectionTimeMs = detectionTimeMs,
            CropRect = cropRegion,
            Trust = trust,
        };
    }
}
