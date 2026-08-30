using UnityEngine;

/// <summary>
/// The arc-crop policy, as pure math.
///
/// This is the rectangle the model actually sees: the projected sweep of the forearm
/// over the whole physical hinge range, padded and squared off. It decides what is
/// in-distribution for the network, and it is the one part of the geometry path that
/// runs BEFORE any measurement exists — so when it is wrong, everything downstream is
/// starved rather than merely noisy.
///
/// It lives here, apart from <see cref="ForearmKeypointDetector"/>, so the offline
/// replay harness can exercise the SHIPPED policy rather than a second copy of it.
/// This project has been burned twice by test harnesses that scored something other
/// than what ships (a stale dataset; a model the scene had not referenced since
/// August), and a re-implemented crop would have been the third. The detector keeps
/// ownership of the fallback chain, the diagnostic counters and the logging; only the
/// projection and rectangle math is here.
/// </summary>
public static class ArcCropSolver
{
    /// <summary>Whether <see cref="Solve"/> produced an arc crop, and if not, why not.</summary>
    public enum Status
    {
        /// <summary>A real arc crop. The rect is usable.</summary>
        Arc,
        /// <summary>Fewer than two arc samples were in front of the camera.</summary>
        BehindCamera,
        /// <summary>The projected arm bbox barely intersects the frame.</summary>
        BboxOffscreen,
    }

    /// <summary>
    /// Everything the crop depends on, passed explicitly. The device reads these off
    /// component state; the replay reads them off a capture label. Same math either way.
    /// </summary>
    public struct Input
    {
        public Matrix4x4 CameraToWorld;
        public CameraIntrinsics Intrinsics;
        public int FrameWidth;
        public int FrameHeight;

        /// <summary>Pose prior for the physical geometry base — not the anchor pose as
        /// such, but whatever the detector currently believes (on device this is the
        /// fused/kinematic prior, which is exactly why a bad prior can starve the model).</summary>
        public Vector3 PriorWorldPos;
        public Quaternion PriorWorldRot;

        public Vector3 TipLocal;
        /// <summary>The elbow KEYPOINT in base-local space (heatmap channel 2), which is
        /// not necessarily the mechanical hinge pivot below.</summary>
        public Vector3 ElbowKeypointLocal;
        public Vector3 HingePivotLocal;
        public Vector3 HingeAxisLocal;
        public Vector3 BaseScale;
        public Quaternion ForearmRotationOffsetDelta;

        /// <summary>(min, max) of the physical hinge sweep, in model-convention degrees.</summary>
        public Vector2 HingeRangeDeg;
        public int ArcSamples;
        public float CropPadding;
        public int ModelInputSize;
        /// <summary>Floor on the crop half-side as a fraction of the model input, so a
        /// distant arm is not cropped tighter than the network's own resolution.</summary>
        public float HalfSideFloorFrac;
    }

    public struct Result
    {
        public RectInt Rect;
        public Status Status;
        /// <summary>Projected arm bounding box in full-frame pixels, unclamped — it may
        /// lie partly or wholly outside the image.</summary>
        public Vector2 BboxMin;
        public Vector2 BboxMax;
        /// <summary>Width/height of the part of that bbox actually inside the frame.</summary>
        public Vector2 Visible;
        /// <summary>Arc samples that projected in front of the camera.</summary>
        public int ValidSamples;

        public bool Ok => Status == Status.Arc;
    }

    /// <summary>Below this many visible pixels on either axis the arm is treated as out
    /// of view, rather than cropping a sliver off the frame border.</summary>
    public const float MinVisibleExtentPx = 48f;

    /// <summary>
    /// Project a world point to full-frame pixels (top-down v, matching the label and
    /// capture convention). Returns false when the point is at or behind the camera.
    /// </summary>
    public static bool TryProject(Vector3 world, in Matrix4x4 worldToCam,
        in CameraIntrinsics intr, out Vector2 pixel)
    {
        Vector3 pCam = worldToCam.MultiplyPoint3x4(world);
        if (pCam.z <= 0.001f) { pixel = default; return false; }

        pixel = new Vector2(
            (pCam.x / pCam.z) * intr.fx + intr.cx,
            intr.height - ((pCam.y / pCam.z) * intr.fy + intr.cy));
        return true;
    }

    /// <summary>
    /// World position of the forearm tip at a given hinge angle, under the calibrated
    /// forearm rotation offset. Shares <see cref="KeypointGeometry.ToWorld"/> with the
    /// rest of the pipeline so the crop and the labels cannot drift apart.
    /// </summary>
    public static Vector3 TipWorldAt(in Input i, float hingeAngleDeg)
    {
        return KeypointGeometry.ToWorld(
            new DetectorKeypoint3D { localPosition = i.TipLocal, group = KeypointGroup.Forearm },
            i.PriorWorldPos, i.PriorWorldRot, hingeAngleDeg,
            i.HingePivotLocal, i.HingeAxisLocal, i.BaseScale,
            i.ForearmRotationOffsetDelta);
    }

    /// <summary>World position of the static elbow keypoint (base group — no hinge rotation).</summary>
    public static Vector3 ElbowWorld(in Input i)
    {
        return i.PriorWorldPos + i.PriorWorldRot * Vector3.Scale(i.ElbowKeypointLocal, i.BaseScale);
    }

    /// <summary>
    /// The arc crop for one frame. The caller owns what to do when
    /// <see cref="Result.Ok"/> is false — on device that is the fallback chain in
    /// <c>ForearmKeypointDetector.GetFallbackCrop</c>.
    /// </summary>
    public static Result Solve(in Input i)
    {
        var r = new Result();
        Vector2 minUV = Vector2.one * float.MaxValue;
        Vector2 maxUV = Vector2.one * float.MinValue;
        int valid = 0;
        Matrix4x4 worldToCam = i.CameraToWorld.inverse;
        CameraIntrinsics intr = i.Intrinsics;

        Vector3 hingeWorld = ElbowWorld(i);
        int samples = Mathf.Max(1, i.ArcSamples);
        for (int s = 0; s <= samples; s++)
        {
            float t = (float)s / samples;
            float angle = Mathf.Lerp(i.HingeRangeDeg.x, i.HingeRangeDeg.y, t);
            Vector3 tipWorld = TipWorldAt(i, angle);

            if (TryProject(tipWorld, worldToCam, intr, out Vector2 pxTip))
            {
                minUV = Vector2.Min(minUV, pxTip);
                maxUV = Vector2.Max(maxUV, pxTip);
                valid++;
            }
            if (TryProject((hingeWorld + tipWorld) * 0.5f, worldToCam, intr, out Vector2 pxMid))
            {
                minUV = Vector2.Min(minUV, pxMid);
                maxUV = Vector2.Max(maxUV, pxMid);
                valid++;
            }
        }
        if (TryProject(hingeWorld, worldToCam, intr, out Vector2 pxHinge))
        {
            minUV = Vector2.Min(minUV, pxHinge);
            maxUV = Vector2.Max(maxUV, pxHinge);
            valid++;
        }

        r.BboxMin = minUV;
        r.BboxMax = maxUV;
        r.ValidSamples = valid;

        if (valid < 2)
        {
            r.Visible = Vector2.zero;
            r.Status = Status.BehindCamera;
            return r;
        }

        float visX0 = Mathf.Max(minUV.x, 0f);
        float visX1 = Mathf.Min(maxUV.x, i.FrameWidth);
        float visY0 = Mathf.Max(minUV.y, 0f);
        float visY1 = Mathf.Min(maxUV.y, i.FrameHeight);
        r.Visible = new Vector2(visX1 - visX0, visY1 - visY0);

        if (r.Visible.x < MinVisibleExtentPx || r.Visible.y < MinVisibleExtentPx)
        {
            r.Status = Status.BboxOffscreen;
            return r;
        }

        var center = new Vector2((visX0 + visX1) * 0.5f, (visY0 + visY1) * 0.5f);
        Vector2 half = new Vector2(visX1 - visX0, visY1 - visY0) * 0.5f * i.CropPadding;
        float floor = i.ModelInputSize * i.HalfSideFloorFrac;
        half.x = Mathf.Max(half.x, floor);
        half.y = Mathf.Max(half.y, floor);

        // Square crop, shifted (not shrunk) to stay inside the frame.
        int side = Mathf.Min(Mathf.RoundToInt(Mathf.Max(half.x, half.y) * 2f),
            Mathf.Min(i.FrameWidth, i.FrameHeight));
        int x = Mathf.Clamp(Mathf.RoundToInt(center.x) - side / 2, 0, i.FrameWidth - side);
        int y = Mathf.Clamp(Mathf.RoundToInt(center.y) - side / 2, 0, i.FrameHeight - side);

        r.Rect = new RectInt(x, y, side, side);
        r.Status = Status.Arc;
        return r;
    }
}
