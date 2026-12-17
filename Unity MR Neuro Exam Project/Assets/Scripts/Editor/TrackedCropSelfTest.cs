using System;
using UnityEditor;
using UnityEngine;

/// <summary>Scene-free checks for the BlazePose-style tracked crop (TrackedCropPolicy +
/// ArcCropSolver over a narrowed hinge window).</summary>
public static class TrackedCropSelfTest
{
    [MenuItem("MR Trainer/Run Tracked Crop Self-Test")]
    public static void Run()
    {
        Debug.Log("[TrackedCropSelfTest] PASS: " + Execute());
    }

    // Command-line/headless entry point: -executeMethod TrackedCropSelfTest.RunHeadless
    public static void RunHeadless() => Execute();

    public static string Execute()
    {
        var range = new Vector2(-140f, 0f);

        // ── Hinge window ──
        Vector2 still = TrackedCropPolicy.HingeWindow(-60f, 0f, 15f, 0.25f, 1.5f, range);
        Require(Approx(still.x, -75f) && Approx(still.y, -45f), $"still window {still}");
        Vector2 fast = TrackedCropPolicy.HingeWindow(-60f, -120f, 15f, 0.25f, 1.5f, range);
        Require(Approx(fast.x, -105f) && Approx(fast.y, -15f), $"120 deg/s window {fast} (expected ±45)");
        Vector2 atStop = TrackedCropPolicy.HingeWindow(-2f, 0f, 15f, 0.25f, 1.5f, range);
        Require(Approx(atStop.y, 0f) && Approx(atStop.x, -30f),
            $"window at the extension stop {atStop} (expected -30..0: clipped, full width kept)");
        Vector2 beyond = TrackedCropPolicy.HingeWindow(-170f, 0f, 15f, 0.25f, 1.5f, range);
        Require(Approx(beyond.x, -140f) && Approx(beyond.y, -110f), $"prediction past the flexion stop {beyond}");
        Vector2 huge = TrackedCropPolicy.HingeWindow(-60f, 2000f, 15f, 0.25f, 1.5f, range);
        Require(Approx(huge.x, -140f) && Approx(huge.y, 0f), $"very fast motion must give the full sweep, got {huge}");

        // ── Lock ──
        Require(!TrackedCropPolicy.IsLocked(false, true, 10, 3, 0.1f, 2f), "locked while disabled");
        Require(!TrackedCropPolicy.IsLocked(true, false, 10, 3, 0.1f, 2f), "locked without a pose prior");
        Require(!TrackedCropPolicy.IsLocked(true, true, 2, 3, 0.1f, 2f), "locked before enough strong detections");
        Require(TrackedCropPolicy.IsLocked(true, true, 3, 3, 0.1f, 2f), "not locked after enough strong detections");
        Require(!TrackedCropPolicy.IsLocked(true, true, 30, 3, 2.1f, 2f), "no full-sweep refresh after the refresh period");
        Require(!TrackedCropPolicy.IsLocked(true, true, 30, 3, float.PositiveInfinity, 2f),
            "locked before any full-sweep crop was ever taken");
        Require(TrackedCropPolicy.IsLocked(true, true, 30, 3, 100f, 0f), "refresh 0 must mean never refresh");

        // ── Rate ──
        float rate = 0f;
        for (int i = 1; i <= 60; i++)
            rate = TrackedCropPolicy.UpdateRate(rate, -60f + (i - 1) * 1f, -60f + i * 1f, 1f / 72f, 0.1f);
        Require(Mathf.Abs(rate - 72f) < 1f, $"rate of a 72 deg/s ramp read as {rate:F1}");
        Require(TrackedCropPolicy.UpdateRate(5f, 0f, 10f, 0f, 0.1f) == 5f, "zero dt changed the rate");

        // ── Crop geometry: final_robot arm seen from the front at 0.45 m and 0.6 m ──
        var report = new System.Text.StringBuilder();
        foreach (float distance in new[] { 0.45f, 0.60f })
        {
            ArcCropSolver.Input full = FrontView(distance);
            ArcCropSolver.Result fullCrop = ArcCropSolver.Solve(full);
            Require(fullCrop.Ok, $"full arc crop failed at {distance} m: {fullCrop.Status}");
            Matrix4x4 w2c = full.CameraToWorld.inverse;

            foreach (float angle in new[] { -5f, -45f, -90f, -125f })
            {
                ArcCropSolver.Input tracked = full;
                tracked.HingeRangeDeg = TrackedCropPolicy.HingeWindow(angle, 0f, 15f, 0.25f, 1.5f, range);
                tracked.CropPadding = 1.5f;
                ArcCropSolver.Result crop = ArcCropSolver.Solve(tracked);
                Require(crop.Ok, $"tracked crop failed at {distance} m, {angle} deg: {crop.Status}");
                Require(crop.Rect.width == crop.Rect.height, "tracked crop is not square");
                Require(crop.Rect.width <= fullCrop.Rect.width,
                    $"tracked crop {crop.Rect.width} px is larger than the arc crop {fullCrop.Rect.width} px");
                Require(crop.Rect.xMin >= 0 && crop.Rect.yMin >= 0
                    && crop.Rect.xMax <= full.FrameWidth && crop.Rect.yMax <= full.FrameHeight,
                    $"tracked crop {crop.Rect} leaves the frame");

                // Everywhere in the window the three keypoints must be inside the crop
                // (when they are inside the frame at all).
                for (float a = tracked.HingeRangeDeg.x; a <= tracked.HingeRangeDeg.y + 0.01f; a += 5f)
                {
                    Vector3 tip = ArcCropSolver.TipWorldAt(tracked, a);
                    Vector3 hinge = ArcCropSolver.ElbowWorld(tracked);
                    foreach (Vector3 p in new[] { tip, (tip + hinge) * 0.5f, hinge })
                    {
                        if (!ArcCropSolver.TryProject(p, w2c, tracked.Intrinsics, out Vector2 px)) continue;
                        if (px.x < 0 || px.y < 0 || px.x >= full.FrameWidth || px.y >= full.FrameHeight) continue;
                        Require(px.x >= crop.Rect.xMin && px.x < crop.Rect.xMax
                            && px.y >= crop.Rect.yMin && px.y < crop.Rect.yMax,
                            $"keypoint at {a:F0} deg ({px.x:F0},{px.y:F0}) outside tracked crop {crop.Rect} " +
                            $"({distance} m, window around {angle} deg)");
                    }
                }
                report.Append($" {distance:F2}m/{angle:F0}°:{crop.Rect.width}px");
            }
            report.Append($" (arc {fullCrop.Rect.width}px);");
        }
        report.Append(FullSweepFallbackCheck(range));
        return "window, lock, rate and crop geometry. Tracked crop sides:" + report;
    }

    /// <summary>
    /// TrackedCropPolicy.Solve: a locked narrow window that fails must give the full-sweep
    /// crop in the same frame (not a failure the caller turns into a stale last-crop reuse),
    /// and a narrow window that succeeds must be returned unchanged.
    /// </summary>
    private static string FullSweepFallbackCheck(Vector2 range)
    {
        // Slide the arm toward the frame edge until the narrow window near extension goes
        // off-screen while the full sweep (more padding, flexed poses further in) still solves.
        ArcCropSolver.Input edge = default;
        Vector2 window = TrackedCropPolicy.HingeWindow(-5f, 0f, 15f, 0.25f, 1.5f, range);
        bool found = false;
        foreach (Vector3 dir in new[] { Vector3.down, Vector3.up, Vector3.left, Vector3.right })
        {
            for (float shift = 0f; shift <= 1.5f && !found; shift += 0.005f)
            {
                ArcCropSolver.Input full = FrontView(0.45f);
                full.PriorWorldPos += dir * shift;
                ArcCropSolver.Input narrow = full;
                narrow.HingeRangeDeg = window;
                narrow.CropPadding = 1.5f;
                if (ArcCropSolver.Solve(full).Ok && !ArcCropSolver.Solve(narrow).Ok)
                {
                    edge = full;
                    found = true;
                }
            }
            if (found) break;
        }
        Require(found, "no arm placement where the narrow window fails and the full sweep solves; " +
            "the fallback case cannot be exercised");

        ArcCropSolver.Result fallback = TrackedCropPolicy.Solve(edge, true, window, 1.5f,
            out bool usedTracked, out bool trackedFailed);
        ArcCropSolver.Result fullOnly = ArcCropSolver.Solve(edge);
        Require(fallback.Ok && !usedTracked && trackedFailed && fallback.Rect.Equals(fullOnly.Rect),
            $"failed narrow window must fall back to the full sweep {fullOnly.Rect}, got " +
            $"{fallback.Status} {fallback.Rect} tracked={usedTracked} failed={trackedFailed}");

        ArcCropSolver.Input centred = FrontView(0.45f);
        ArcCropSolver.Input narrowCentred = centred;
        narrowCentred.HingeRangeDeg = window;
        narrowCentred.CropPadding = 1.5f;
        ArcCropSolver.Result direct = ArcCropSolver.Solve(narrowCentred);
        ArcCropSolver.Result viaPolicy = TrackedCropPolicy.Solve(centred, true, window, 1.5f,
            out usedTracked, out trackedFailed);
        Require(direct.Ok && viaPolicy.Ok && usedTracked && !trackedFailed && viaPolicy.Rect.Equals(direct.Rect),
            $"successful narrow window changed by the policy: {viaPolicy.Rect} vs {direct.Rect}");

        ArcCropSolver.Result unlocked = TrackedCropPolicy.Solve(centred, false, window, 1.5f,
            out usedTracked, out trackedFailed);
        Require(!usedTracked && !trackedFailed && unlocked.Rect.Equals(ArcCropSolver.Solve(centred).Rect),
            "unlocked policy solve must equal the plain full-sweep solve");
        return $" fallback: narrow off-screen at {edge.PriorWorldPos - FrontView(0.45f).PriorWorldPos} m → full {fullOnly.Rect.width}px;";
    }

    /// <summary>Camera at the origin looking down +Z at the final_robot arm, base upright.</summary>
    private static ArcCropSolver.Input FrontView(float distance)
    {
        return new ArcCropSolver.Input
        {
            CameraToWorld = Matrix4x4.identity,
            Intrinsics = new CameraIntrinsics { fx = 865.7f, fy = 865.7f, cx = 634.2f, cy = 478.4f, width = 1280, height = 960 },
            FrameWidth = 1280,
            FrameHeight = 960,
            PriorWorldPos = new Vector3(0f, 0.08f, distance),
            // Hinge axis (base +X) left-right in the image, so the forearm sweeps in the image plane.
            PriorWorldRot = Quaternion.Euler(0f, 90f, 0f),
            TipLocal = new Vector3(0.06f, -1.66f, 0.45f),
            ElbowKeypointLocal = Vector3.zero,
            HingePivotLocal = Vector3.zero,
            HingeAxisLocal = Vector3.right,
            BaseScale = Vector3.one * 0.1391f,
            ForearmRotationOffsetDelta = Quaternion.identity,
            HingeRangeDeg = new Vector2(-140f, 0f),
            ArcSamples = 10,
            CropPadding = 2.0f,
            ModelInputSize = 192,
            HalfSideFloorFrac = ForearmKeypointDetector.ArcCropHalfSideFloorFrac,
        };
    }

    private static bool Approx(float a, float b) => Mathf.Abs(a - b) < 1e-3f;

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException($"[TrackedCropSelfTest] FAIL: {message}");
    }
}
