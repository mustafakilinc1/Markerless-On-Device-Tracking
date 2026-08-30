using System;
using System.Reflection;
using Tracking;
using UnityEditor;
using UnityEngine;

/// <summary>Focused regression checks for full-frame real labels and QA rendering.</summary>
public static class RealCaptureLabelQaSelfTest
{
    [MenuItem("MR Trainer/Run Real Capture Label-QA Self-Test")]
    public static void Run()
    {
        GameObject go = new GameObject("RealCaptureLabelQaSelfTest");
        try
        {
            var detector = go.AddComponent<ForearmKeypointDetector>();
            TestTopDownProjection(detector);
            TestQaMarkerSemantics();
            Debug.Log("[RealCaptureLabelQaSelfTest] PASS — top-down/peripheral projection, " +
                      "orange-green-cyan markers, and hollow invisibility are correct.");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[RealCaptureLabelQaSelfTest] FAILED: {ex}");
            throw;
        }
        finally
        {
            UnityEngine.Object.DestroyImmediate(go);
        }
    }

    private static void TestTopDownProjection(ForearmKeypointDetector detector)
    {
        MethodInfo project = typeof(ForearmKeypointDetector).GetMethod(
            "ProjectToFrame", BindingFlags.Instance | BindingFlags.NonPublic);
        Require(project != null, "ProjectToFrame method not found.");

        var frame = new CameraFrameData
        {
            CameraToWorld = Matrix4x4.identity,
            Intrinsics = new CameraIntrinsics
            {
                fx = 100f, fy = 100f, cx = 50f, cy = 40f, width = 100, height = 80,
            },
            Width = 100,
            Height = 80,
        };

        Project(project, detector, Vector3.forward, frame, out Vector2 center, out bool centerIn);
        Require(centerIn && Near(center, new Vector2(50f, 40f)), "Optical centre projection is wrong.");

        Project(project, detector, new Vector3(0f, 0.1f, 1f), frame,
            out Vector2 upper, out bool upperIn);
        Require(upperIn && Near(upper, new Vector2(50f, 30f)),
            "Top-down Y convention is wrong (positive camera Y must move upward in the image).");

        bool peripheralProjected = Project(project, detector, new Vector3(0.6f, 0f, 1f), frame,
            out Vector2 peripheral, out bool peripheralIn);
        Require(peripheralProjected && !peripheralIn && Near(peripheral, new Vector2(110f, 40f)),
            "Peripheral point must retain its unclamped coordinate and be marked invisible.");

        bool behindProjected = Project(project, detector, new Vector3(0f, 0f, -1f), frame,
            out _, out _);
        Require(!behindProjected, "Behind-camera point must not project.");
    }

    private static bool Project(MethodInfo method, ForearmKeypointDetector detector,
        Vector3 world, CameraFrameData frame, out Vector2 pixel, out bool inFrame)
    {
        object[] args = { world, frame, default(Vector2), false };
        bool projected = (bool)method.Invoke(detector, args);
        pixel = (Vector2)args[2];
        inFrame = (bool)args[3];
        return projected;
    }

    private static void TestQaMarkerSemantics()
    {
        MethodInfo draw = typeof(FullFrameCaptureWriter).GetMethod(
            "DrawQaOverlay", BindingFlags.Static | BindingFlags.NonPublic);
        Require(draw != null, "DrawQaOverlay method not found.");

        const int width = 240, height = 180;
        byte[] rgba = new byte[width * height * 4];
        var qa = new FullFrameCaptureWriter.QaOverlayInfo
        {
            TipX = 80, TipY = 70, TipProjected = true, TipVisible = true,
            MidX = 120, MidY = 90, MidProjected = true, MidVisible = true,
            HingeX = 170, HingeY = 70, HingeProjected = true, HingeVisible = true,
            Labeled = true,
            AlignmentConfirmed = true,
            HingeFresh = true,
            PriorsValid = true,
            HingeAngleDeg = -70f,
            HingeRangeMin = -140f,
            HingeRangeMax = 0f,
        };
        draw.Invoke(null, new object[] { rgba, width, height, qa });

        Require(PixelIs(rgba, width, qa.TipX, qa.TipY, 255, 140, 26),
            $"Tip is not orange; got {PixelText(rgba, width, qa.TipX, qa.TipY)}.");
        Require(PixelIs(rgba, width, qa.MidX, qa.MidY, 51, 255, 64),
            $"Midpoint is not green; got {PixelText(rgba, width, qa.MidX, qa.MidY)}.");
        Require(PixelIs(rgba, width, qa.HingeX, qa.HingeY, 26, 217, 255),
            $"Hinge is not cyan; got {PixelText(rgba, width, qa.HingeX, qa.HingeY)}.");

        byte[] hollow = new byte[width * height * 4];
        qa.HingeVisible = false;
        draw.Invoke(null, new object[] { hollow, width, height, qa });
        Require(!PixelIs(hollow, width, qa.HingeX, qa.HingeY, 26, 217, 255),
            "Invisible marker centre must remain hollow.");
        Require(PixelIs(hollow, width, qa.HingeX + 6, qa.HingeY, 26, 217, 255),
            "Invisible in-frame marker must have a cyan hollow outline.");

        byte[] absent = new byte[width * height * 4];
        qa.HingeProjected = false;
        draw.Invoke(null, new object[] { absent, width, height, qa });
        Require(!PixelIs(absent, width, qa.HingeX + 6, qa.HingeY, 26, 217, 255),
            "Unprojectable marker must not create a false in-image QA mark.");
    }

    private static bool PixelIs(byte[] rgba, int width, int x, int y, byte r, byte g, byte b)
    {
        int i = (y * width + x) * 4;
        return rgba[i] == r && rgba[i + 1] == g && rgba[i + 2] == b;
    }

    private static string PixelText(byte[] rgba, int width, int x, int y)
    {
        int i = (y * width + x) * 4;
        return $"({rgba[i]},{rgba[i + 1]},{rgba[i + 2]},{rgba[i + 3]})";
    }

    private static bool Near(Vector2 actual, Vector2 expected) =>
        Vector2.SqrMagnitude(actual - expected) < 1e-6f;

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
