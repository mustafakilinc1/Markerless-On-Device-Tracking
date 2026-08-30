// ──────────────────────────────────────────────────────────────
// HingeGeometrySelfTest.cs
// Edit-mode round-trip validation of the hinge angle math:
//
//   ground-truth angle → tip+mid world positions (KeypointGeometry.ToWorld)
//     → projected pixels (same projection as the device path) + pixel noise
//     → HingeAngleEstimator.SolveByReprojection → reconstructed angle
//
// A separate vision-owned-pivot regression deliberately displaces the rendered
// arm centre by almost a metre and verifies that SolveByHingeRayReprojection
// still reconstructs both the physical pivot and angle from image evidence.
//
// The camera-view matrix deliberately includes perp±85 — looking at the arm
// nearly perpendicular to the hinge axis. That is the natural pose for a user
// watching their own forearm, and it is where the pre-2026-08-19 ray↔plane
// depth recovery went degenerate. Keep those views: they are the regression
// guard, and the old solver could not pass them.
//
// Runs with the RUNTIME-TRUTH base scale: the scene's arm transform is scaled
// (0.1, 0.1, -0.1) — negative z is a mirror. In edit mode the solver's
// auto-detected scale has not initialized (it detects in Awake), so this tool
// replicates the detection (SplatPoseOptimizer.baseTransform.lossyScale).
// Testing with scale=one silently hides the mirror bug that produced the
// ≈-160° MirrorDiag readings on device.
//
// Pivot modes mirror the runtime resolution order in HingeAngleEstimator:
//   tri      — triangulated pivot = the elbow_pivot KEYPOINT world position
//              (that is what the CNN hinge channel detects and what the rays
//              triangulate to). Exact to the pixel noise: ±3°
//   hingeRay — closest point on the detected-hinge ray to a deliberately
//              mis-placed anchor center (~2 cm error), same tolerance
//   anchor   — the mis-placed anchor center used directly (cold start).
//              Passes at ±15°, OR at any error if the solve's own residual
//              exceeds ConfZeroPx, because the runtime prices such a frame at
//              zero confidence. A displaced pivot can admit a wrong angle that
//              still reprojects well, so the residual is not a complete guard —
//              that is why HingeAngleEstimator additionally scales confidence by
//              fallbackPivotConfScale until triangulation converges.
//
// Menu: MR Trainer > Run Hinge Geometry Self-Test
// ──────────────────────────────────────────────────────────────

#if UNITY_EDITOR

using System.Text;
using UnityEditor;
using UnityEngine;

public static class HingeGeometrySelfTest
{
    private const float PassTightDeg = 3.0f;   // tri / hingeRay, with pixel noise injected
    private const float PassAnchorDeg = 15.0f; // plain anchor cold-start
    // Mirrors HingeAngleEstimator.reprojConfZeroPx. An anchor-pivot case that misses
    // by more than PassAnchorDeg still PASSES if its residual is above this, because
    // the runtime would have priced it at zero confidence — the property under test is
    // "never confidently wrong", not "always right from a 2 cm-wrong pivot".
    private const float ConfZeroPx = 24f;

    // Matches HingeAngleEstimator.midFraction / SparsePoseSolver's forearm_mid.
    private const float MidFraction = 0.5f;
    // Sweep range in the GEOMETRY convention (the runtime derives this from the
    // telemetry controller's limits; here it just has to bracket gtAngles).
    private const float SearchLoDeg = -150f;
    private const float SearchHiDeg = 150f;
    // Deterministic detector-scale pixel noise added to both keypoints.
    private const float pixelNoisePx = 2.0f;

    /// <summary>Projects a world point and reports whether it lands inside the frame.</summary>
    private static bool ProjectInFrame(Vector3 world, Matrix4x4 camToWorld,
        CameraIntrinsics intr, out Vector2 px)
    {
        px = default;
        if (!HingeAngleEstimator.ProjectToPixel(world, camToWorld.inverse, intr, out px))
            return false;
        return px.x >= 0f && px.x < intr.width && px.y >= 0f && px.y < intr.height;
    }

    /// <summary>Reproducible pseudo-random unit-ish offset, so reruns give the same report.</summary>
    private static Vector2 NoiseFor(int caseIndex, int keypointIndex)
    {
        float a = Mathf.Sin(caseIndex * 12.9898f + keypointIndex * 78.233f) * 43758.5453f;
        float b = Mathf.Sin(caseIndex * 39.3468f + keypointIndex * 11.135f) * 24634.6345f;
        return new Vector2(a - Mathf.Floor(a) - 0.5f, b - Mathf.Floor(b) - 0.5f) * 2f;
    }

    [MenuItem("MR Trainer/Run Hinge Geometry Self-Test")]
    public static void Run()
    {
        if (!ValidateForearmRotationOffset())
            return;
        if (!ValidateVisionOwnedPivot())
            return;

        // ── Geometry: from the scene's SparsePoseSolver, or log-derived fallback ──
        Vector3 hingePivotLocal, hingeAxisLocal, tipLocal, elbowKpLocal, baseScale;
        var solver = Object.FindFirstObjectByType<SparsePoseSolver>();
        if (solver != null && solver.GetKeypoints() != null && solver.GetKeypoints().Length > 0)
        {
            hingePivotLocal = solver.HingeLocalPivot;
            hingeAxisLocal = solver.HingeLocalAxis;
            baseScale = solver.PhysicalKeypointScale;   // physical, to match the runtime solver
            tipLocal = Vector3.zero;
            elbowKpLocal = Vector3.zero;
            bool haveTip = false;
            foreach (var kp in solver.GetKeypoints())
            {
                if (kp.name.Contains("forearm_tip") || kp.name.Contains("forearm_end"))
                {
                    tipLocal = kp.localPosition;
                    haveTip = true;
                }
                if (kp.name.Contains("elbow_pivot"))
                    elbowKpLocal = kp.localPosition;
            }
            if (!haveTip)
            {
                Debug.LogError("[HingeGeometrySelfTest] SparsePoseSolver has no forearm_tip keypoint.");
                return;
            }
        }
        else
        {
            // Values as logged on device 2026-07-07
            hingePivotLocal = new Vector3(-0.012f, 0.023f, 0f);
            hingeAxisLocal = new Vector3(1f, 0f, 0f);
            tipLocal = new Vector3(0.38f, 0.26f, -1.53f);
            elbowKpLocal = new Vector3(0.38f, 0f, 0f);
            baseScale = Vector3.one;
            Debug.LogWarning("[HingeGeometrySelfTest] No SparsePoseSolver in scene — using device-log fallback geometry.");
        }

        // In edit mode the solver's auto-scale never initialized (Awake hasn't
        // run) and reports one. Replicate the runtime auto-detection so the
        // test uses the scale the DEVICE will use — including the z-mirror.
        if (baseScale == Vector3.one)
        {
            var opt = Object.FindFirstObjectByType<SplatPoseOptimizer>();
            if (opt != null && opt.baseTransform != null)
            {
                baseScale = opt.baseTransform.lossyScale;
                Debug.Log($"[HingeGeometrySelfTest] Edit-mode scale auto-detect (runtime truth): {baseScale}");
            }
        }

        Debug.Log($"[HingeGeometrySelfTest] Geometry: hingePivot={hingePivotLocal} tip={tipLocal} " +
            $"elbowKp={elbowKpLocal} axis={hingeAxisLocal} scale={baseScale}");

        // ── Device intrinsics (from headset log) ─────────────────
        var intr = new CameraIntrinsics
        {
            fx = 866.2f, fy = 866.2f,
            cx = 634.3f, cy = 478.8f,
            width = 1280, height = 960
        };

        Vector3 axisHat = hingeAxisLocal.normalized;
        Vector3 centerLocal = hingePivotLocal + Vector3.Dot(tipLocal - hingePivotLocal, axisHat) * axisHat;
        // World-space arm radius sets the camera distance so the sweep stays in frame
        float armRadius = Vector3.Scale(tipLocal - centerLocal, baseScale).magnitude;
        float camDistance = Mathf.Max(2.2f * armRadius, 0.45f);

        var basePoses = new (string name, Vector3 pos, Quaternion rot)[]
        {
            ("identity",   Vector3.zero,                        Quaternion.identity),
            ("dev-178.9°", new Vector3(1.01f, 0.73f, -0.81f),   Quaternion.Euler(0f, 178.9f, 0f)),
            ("dev-21.4°",  new Vector3(-0.20f, 0.73f, 1.09f),   Quaternion.Euler(0f, 21.4f, 0f)),
        };
        // yaw is measured from the hinge AXIS: yaw 0 looks along the axis (the
        // easy case), yaw ±85 looks nearly perpendicular to it. The ±85 views are
        // the regression guard for the 2026-08-19 fix — that is the natural pose
        // for a user watching their own forearm, and it is where the old
        // ray↔plane depth recovery went degenerate (dot(rayDir, axis) ≈ 0.06 on
        // device) and manufactured 40-60° errors out of a 2 cm pivot offset.
        var camViews = new (string name, float yawDeg, float elevDeg)[]
        {
            ("axis-on",  0f,  0f),
            ("yaw+35",   35f, 0f),
            ("yaw-50",  -50f, 0f),
            ("elev+30",  0f,  30f),
            ("perp+85",  85f, 0f),
            ("perp-85", -85f, 0f),
            ("perp+85/elev+25", 85f, 25f),
        };
        float[] gtAngles = { -70f, -50f, -30f, -10f, 0f, 10f, 30f, 50f, 70f, 90f };
        Vector3 anchorError = new Vector3(0.012f, -0.008f, 0.015f); // ~2 cm anchor/3DGS placement error

        var pivotModes = new (string name, float passDeg)[]
        {
            ("tri",      PassTightDeg),
            ("hingeRay", PassTightDeg),
            ("anchor",   PassAnchorDeg),
        };

        var sb = new StringBuilder();
        sb.AppendLine("=== Hinge Geometry Self-Test ===");
        sb.AppendLine($"scale={baseScale}  armRadius={armRadius:F3} m  camDistance={camDistance:F2} m");

        int total = 0, passed = 0, behindCam = 0, offscreen = 0, ambiguous = 0, disownedAnchor = 0;
        float sumAbsErr = 0f, maxAbsErr = 0f, sumRms = 0f;
        float sumNominal = 0f, sumNegated = 0f, sumOffset180 = 0f, sumNeg180 = 0f;
        int hypCount = 0;

        foreach (var (poseName, basePos, baseRot) in basePoses)
        {
            // What the CNN hinge channel detects (and rays triangulate to):
            // the elbow_pivot KEYPOINT world position, a base-group point.
            Vector3 triPivot = basePos + baseRot * Vector3.Scale(elbowKpLocal, baseScale);
            Vector3 anchorCenter = basePos + baseRot * Vector3.Scale(centerLocal, baseScale) + anchorError;

            // Circle-plane normal in world (normals transform by inverse scale)
            Vector3 axisWorld = (baseRot * new Vector3(
                axisHat.x / baseScale.x, axisHat.y / baseScale.y, axisHat.z / baseScale.z)).normalized;
            Vector3 axisWorldFlat = axisWorld;
            axisWorldFlat.y = 0f;
            if (axisWorldFlat.sqrMagnitude < 1e-6f) axisWorldFlat = axisWorld;
            axisWorldFlat.Normalize();

            foreach (var (viewName, yawDeg, elevDeg) in camViews)
            {
                Quaternion offset = Quaternion.AngleAxis(elevDeg, Vector3.Cross(axisWorldFlat, Vector3.up).normalized)
                                  * Quaternion.AngleAxis(yawDeg, Vector3.up);
                Vector3 camPos = triPivot + offset * (axisWorldFlat * camDistance);
                Quaternion camRot = Quaternion.LookRotation(triPivot - camPos, Vector3.up);
                Matrix4x4 camToWorld = Matrix4x4.TRS(camPos, camRot, Vector3.one);

                // Simulated hinge detection: project the elbow kp, unproject to
                // a ray, take the closest point to the (mis-placed) anchor center
                Vector3 hingeCamP = camToWorld.inverse.MultiplyPoint3x4(triPivot);
                Vector3 hingeRayPivot = anchorCenter;
                if (hingeCamP.z > 0.001f)
                {
                    float hu = hingeCamP.x / hingeCamP.z * intr.fx + intr.cx;
                    float hv = intr.height - (hingeCamP.y / hingeCamP.z * intr.fy + intr.cy);
                    float hnx = (hu - intr.cx) / intr.fx;
                    float hny = (intr.height - hv - intr.cy) / intr.fy;
                    Vector3 hingeDir = camRot * new Vector3(hnx, hny, 1f).normalized;
                    float tRay = Vector3.Dot(anchorCenter - camPos, hingeDir);
                    hingeRayPivot = camPos + Mathf.Max(tRay, 0f) * hingeDir;
                }

                foreach (var (modeName, passDeg) in pivotModes)
                {
                    Vector3 modePivot = modeName switch
                    {
                        "tri" => triPivot,
                        "hingeRay" => hingeRayPivot,
                        _ => anchorCenter,
                    };

                    // The pivot the solver was handed is the tip's CIRCLE CENTRE;
                    // triPivot/anchorCenter are already built that way above, and
                    // for this rig the elbow keypoint coincides with it.
                    var rig = new HingeAngleEstimator.RigGeometry
                    {
                        CircleCenterWorld = modePivot,
                        BaseWorldRot = baseRot,
                        BaseScale = baseScale,
                        AxisHatLocal = axisHat,
                        RadialTipLocal = (tipLocal - hingePivotLocal)
                                       - Vector3.Dot(tipLocal - hingePivotLocal, axisHat) * axisHat,
                        AxialTip = Vector3.Dot(tipLocal - hingePivotLocal, axisHat),
                        MidFraction = MidFraction
                    };

                    foreach (float gt in gtAngles)
                    {
                        total++;

                        Vector3 tipWorld = KeypointGeometry.ToWorld(
                            new DetectorKeypoint3D { localPosition = tipLocal, group = KeypointGroup.Forearm },
                            basePos, baseRot, gt, hingePivotLocal, hingeAxisLocal, baseScale);
                        Vector3 midLocal = hingePivotLocal + MidFraction * (tipLocal - hingePivotLocal);
                        Vector3 midWorld = KeypointGeometry.ToWorld(
                            new DetectorKeypoint3D { localPosition = midLocal, group = KeypointGroup.Forearm },
                            basePos, baseRot, gt, hingePivotLocal, hingeAxisLocal, baseScale);

                        if (!ProjectInFrame(tipWorld, camToWorld, intr, out Vector2 tipPx) ||
                            !ProjectInFrame(midWorld, camToWorld, intr, out Vector2 midPx))
                        {
                            offscreen++;
                            continue;
                        }

                        // Detector-scale pixel noise, deterministic per case so the
                        // report is reproducible.
                        tipPx += NoiseFor(total, 0) * pixelNoisePx;
                        midPx += NoiseFor(total, 1) * pixelNoisePx;

                        var sol = HingeAngleEstimator.SolveByReprojection(
                            rig, intr, camToWorld,
                            tipPx, 0.8f, midPx, 0.8f,
                            SearchLoDeg, SearchHiDeg, 2f, 15f, 6f, float.NaN);

                        if (!sol.Solved)
                        {
                            sb.AppendLine($"  FAIL(no-solve) {poseName}/{viewName}/{modeName} gt={gt:F0}°");
                            continue;
                        }

                        float est = sol.AngleGeometryDeg;
                        float err = Mathf.Abs(Mathf.DeltaAngle(gt, est));
                        sumAbsErr += err;
                        maxAbsErr = Mathf.Max(maxAbsErr, err);
                        sumRms += sol.RmsPx;
                        if (sol.Ambiguous) ambiguous++;

                        sumNominal += err;
                        sumNegated += Mathf.Abs(Mathf.DeltaAngle(gt, -est));
                        sumOffset180 += Mathf.Abs(Mathf.DeltaAngle(gt, est + 180f));
                        sumNeg180 += Mathf.Abs(Mathf.DeltaAngle(gt, -(est + 180f)));
                        hypCount++;

                        // Accurate, or honestly disowned by its own residual.
                        bool disowned = modeName == "anchor" && sol.RmsPx > ConfZeroPx;
                        if (disowned) disownedAnchor++;
                        if (err <= passDeg || disowned) passed++;
                        else sb.AppendLine($"  FAIL {poseName}/{viewName}/{modeName} gt={gt:F0}° " +
                            $"est={est:F1}° err={err:F1}° rms={sol.RmsPx:F1}px ambiguous={sol.Ambiguous}");
                    }
                }
            }
        }

        int solved = hypCount;
        sb.AppendLine($"Cases: {total}  solved: {solved}  passed (±{PassTightDeg}° tri/hingeRay, ±{PassAnchorDeg}° anchor): {passed}  " +
            $"off-screen: {offscreen}  behind-camera: {behindCam}  ambiguous: {ambiguous}  "
            + $"anchor-cases disowned by residual (>{ConfZeroPx:F0} px): {disownedAnchor}");
        if (solved > 0)
        {
            sb.AppendLine($"Mean |err|: {sumAbsErr / solved:F2}°   Max |err|: {maxAbsErr:F2}°   " +
                $"Mean reproj RMS: {sumRms / solved:F2} px  (with {pixelNoisePx:F1} px injected keypoint noise)");
            sb.AppendLine("Failure-mode hypotheses (mean |err| if the estimate were transformed):");
            sb.AppendLine($"  nominal      : {sumNominal / solved:F2}°");
            sb.AppendLine($"  sign-flip    : {sumNegated / solved:F2}°   (angle → -angle)");
            sb.AppendLine($"  180° offset  : {sumOffset180 / solved:F2}°   (angle → angle+180)");
            sb.AppendLine($"  flip+180     : {sumNeg180 / solved:F2}°   (angle → -(angle+180))");
            sb.AppendLine("If a transformed hypothesis scores near 0° while nominal doesn't, the");
            sb.AppendLine("zero-reference/axis-sign convention in the forward model is wrong that way.");
        }

        bool allPass = solved == passed && solved > 0 && offscreen + behindCam < total / 2;
        sb.Insert(0, allPass
            ? "PASS — hinge angle math reconstructs ground truth from projected pixels.\n"
            : "FAIL — see details below.\n");

        if (allPass) Debug.Log($"[HingeGeometrySelfTest]\n{sb}");
        else Debug.LogError($"[HingeGeometrySelfTest]\n{sb}");
    }

    /// <summary>
    /// Regression for the real-capture/FK-preview rotation-offset path. The expected
    /// position uses the same calibrated-zero * jointRotation composition as the
    /// rendered forearm. This failed before the offset-aware ToWorld overload existed.
    /// </summary>
    private static bool ValidateForearmRotationOffset()
    {
        Vector3 pivot = new Vector3(0.13f, -0.07f, 0.22f);
        Vector3 assetRelativeTip = new Vector3(0.08f, 0.31f, -1.12f);
        Vector3 initialEuler = new Vector3(11f, -17f, 23f);
        Vector3 rotationOffset = new Vector3(-28f, 7f, 14f);
        float hingeAngle = -63f;

        Quaternion authoredZero = Quaternion.Euler(initialEuler);
        Quaternion calibratedZero = Quaternion.Euler(initialEuler + rotationOffset);
        Quaternion offsetDelta = calibratedZero * Quaternion.Inverse(authoredZero);

        Vector3 tipAtAuthoredZero = pivot + authoredZero * assetRelativeTip;
        Vector3 hingeAxisAtAuthoredZero = authoredZero * Vector3.right;
        var tip = new DetectorKeypoint3D
        {
            localPosition = tipAtAuthoredZero,
            group = KeypointGroup.Forearm,
        };

        Vector3 actualTip = KeypointGeometry.ToWorld(
            tip, Vector3.zero, Quaternion.identity, hingeAngle,
            pivot, hingeAxisAtAuthoredZero, Vector3.one, offsetDelta);
        Vector3 expectedTip = pivot
            + calibratedZero * Quaternion.Euler(hingeAngle, 0f, 0f) * assetRelativeTip;

        var basePoint = new DetectorKeypoint3D
        {
            localPosition = new Vector3(-0.2f, 0.4f, 0.1f),
            group = KeypointGroup.Base,
        };
        Vector3 actualBase = KeypointGeometry.ToWorld(
            basePoint, Vector3.zero, Quaternion.identity, hingeAngle,
            pivot, hingeAxisAtAuthoredZero, Vector3.one, offsetDelta);

        const float toleranceMeters = 1e-5f;
        float tipError = Vector3.Distance(actualTip, expectedTip);
        float baseError = Vector3.Distance(actualBase, basePoint.localPosition);
        bool passed = tipError <= toleranceMeters && baseError <= toleranceMeters;

        if (!passed)
        {
            Debug.LogError($"[HingeGeometrySelfTest] Forearm rotation-offset regression failed: " +
                $"tipError={tipError:E3}m baseError={baseError:E3}m");
            return false;
        }

        Debug.Log($"[HingeGeometrySelfTest] Forearm rotation-offset regression passed " +
            $"(tipError={tipError:E3}m, base remains fixed).");
        return true;
    }

    /// <summary>
    /// A wrong rendered-arm translation must not move or veto the visual hinge
    /// measurement. The hinge pixel owns the pivot ray and the solver recovers
    /// depth jointly with angle.
    /// </summary>
    private static bool ValidateVisionOwnedPivot()
    {
        var intr = new CameraIntrinsics
        {
            fx = 866.2f, fy = 866.2f,
            cx = 634.3f, cy = 478.8f,
            width = 1280, height = 960
        };
        Vector3 truePivot = new Vector3(0.06f, -0.04f, 1.20f);

        var trueRig = new HingeAngleEstimator.RigGeometry
        {
            CircleCenterWorld = truePivot,
            BaseWorldRot = Quaternion.Euler(0f, 22f, 0f),
            BaseScale = Vector3.one,
            AxisHatLocal = Vector3.right,
            RadialTipLocal = new Vector3(0f, 0.26f, 0f),
            AxialTip = 0f,
            MidFraction = MidFraction,
        };

        float[] angles = { -65f, -35f, -5f, 25f, 55f };
        Vector3[] cameraPositions =
        {
            truePivot + new Vector3(0f, 0f, -0.80f),
            truePivot + new Vector3(0.70f, 0.10f, -0.45f),
            truePivot + new Vector3(-0.65f, 0.18f, -0.40f),
            truePivot + new Vector3(0.18f, 0.55f, -0.60f),
        };

        int cases = 0;
        foreach (Vector3 cameraPosition in cameraPositions)
        {
            Quaternion cameraRotation = Quaternion.LookRotation(truePivot - cameraPosition, Vector3.up);
            Matrix4x4 camToWorld = Matrix4x4.TRS(cameraPosition, cameraRotation, Vector3.one);
            if (!HingeAngleEstimator.ProjectToPixel(truePivot, camToWorld.inverse, intr,
                out Vector2 hingePixel))
                return false;

            foreach (float expectedAngle in angles)
            {
                cases++;
                Vector3 tipWorld = HingeAngleEstimator.ForearmPointWorld(trueRig, expectedAngle, 1f);
                Vector3 midWorld = HingeAngleEstimator.ForearmPointWorld(trueRig, expectedAngle, MidFraction);
                if (!HingeAngleEstimator.ProjectToPixel(tipWorld, camToWorld.inverse, intr, out Vector2 tipPixel)
                    || !HingeAngleEstimator.ProjectToPixel(midWorld, camToWorld.inverse, intr, out Vector2 midPixel))
                    return false;

                // This centre represents a badly placed virtual arm. The joint solver
                // must ignore it and recover the physical centre on the hinge ray.
                var wrongRenderedRig = trueRig;
                wrongRenderedRig.CircleCenterWorld += new Vector3(0.75f, -0.35f, 0.40f);

                var solution = HingeAngleEstimator.SolveByHingeRayReprojection(
                    wrongRenderedRig, intr, camToWorld, hingePixel,
                    tipPixel, 0.8f, midPixel, 0.8f,
                    -80f, 80f, 2f,
                    0.2f, 2.5f, 0.1f,
                    15f, 6f, float.NaN);

                float angleError = solution.Solved
                    ? Mathf.Abs(Mathf.DeltaAngle(expectedAngle, solution.AngleGeometryDeg))
                    : float.PositiveInfinity;
                float pivotError = solution.Solved
                    ? Vector3.Distance(truePivot, solution.PivotWorld)
                    : float.PositiveInfinity;
                // Sub-degree-to-1° residual is the discretized solver floor in the
                // steep elevated view; device detections add several pixels more.
                if (!solution.Solved || angleError > 1.5f || pivotError > 0.0075f)
                {
                    Debug.LogError("[HingeGeometrySelfTest] Vision-owned pivot regression failed: " +
                        $"gt={expectedAngle:F1} cam={cameraPosition} solved={solution.Solved} " +
                        $"angleErr={angleError:F2}° pivotErr={pivotError:F4}m " +
                        $"rms={solution.RmsPx:F2}px");
                    return false;
                }
            }
        }

        Debug.Log("[HingeGeometrySelfTest] Vision-owned pivot regression passed: " +
            $"{cases} camera/angle cases are invariant to rendered-arm translation.");
        return true;
    }
}

#endif
