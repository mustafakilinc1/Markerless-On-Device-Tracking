using System;
using GaussianSplatting.Runtime;
using UnityEngine;

/// <summary>Which robot the tracking pipeline is working on. Only one is tracked at a time.</summary>
public enum Limb { Arm = 0, Leg = 1 }

/// <summary>
/// Describes one tracked robot (the arm: upper arm + forearm on an elbow hinge; the leg: shank +
/// foot on an ankle hinge) so the single tracking pipeline can be pointed at it at runtime.
///
/// Sits on the rig's base object (the arm's "GaussianSplatArm", the leg's "LegSplat"). The base's
/// localScale is the splat scale (metres per splat unit). The hinge child carries this rig's own
/// TelemetrySplatAvatarController, which drives the hinge and owns the rig's offsets/limits.
///
/// Naming contract kept from the arm so code and training stay compatible: keypoint "elbow_pivot"
/// is the hinge (elbow / ankle), "forearm_tip" (or "forearm_end") is the distal tip (wrist / toe).
/// Landmarks for the two-point controller alignment are in HINGE space (they rotate with the hinge):
/// arm = elbow point + wrist point, leg = back of the heel + tip of the toe.
///
/// With captureFromSceneOnAwake (the arm), the geometry fields are copied from whatever the scene's
/// SparsePoseSolver / ForearmKeypointDetector are serialized with before anything retargets them, so
/// the arm profile is always exactly the scene's authored arm.
/// </summary>
[DisallowMultipleComponent]
public class LimbRig : MonoBehaviour
{
    [Header("Identity")]
    public Limb limb = Limb.Arm;

    [Tooltip("Copy keypoints / hinge pivot+axis / limits / physical length / hinge range from the scene's " +
             "SparsePoseSolver and ForearmKeypointDetector at Awake (use on the rig the scene was authored for).")]
    public bool captureFromSceneOnAwake;

    [Header("Rig objects")]
    [Tooltip("Rig base (scale = metres per splat unit). Defaults to this transform.")]
    public Transform baseTransform;
    [Tooltip("Hinge transform (elbow / ankle). The distal splat is parented under it.")]
    public Transform hingeTransform;
    public GaussianSplatRenderer baseRenderer;
    public GaussianSplatRenderer distalRenderer;
    [Tooltip("This rig's hinge driver (on the hinge object).")]
    public TelemetrySplatAvatarController telemetry;

    [Header("Geometry (base-local unless noted)")]
    public DetectorKeypoint3D[] keypoints = Array.Empty<DetectorKeypoint3D>();
    public Vector3 hingeLocalPivot = Vector3.zero;
    public Vector3 hingeLocalAxis = Vector3.right;
    [Tooltip("Solver hinge limits, degrees (SparsePoseSolver.hingeMin/MaxAngle).")]
    public float hingeMinAngle = -39.3f;
    public float hingeMaxAngle = 21.7f;
    [Tooltip("Detector arc-crop hinge range, degrees (ForearmKeypointDetector.hingeRangeDeg).")]
    public Vector2 hingeRangeDeg = new Vector2(-39.3f, 21.7f);
    [Tooltip("Physical hinge→tip length in metres (SparsePoseSolver.physicalForearmLengthM).")]
    public float physicalDistalLengthM = 0.223f;

    [Header("Model")]
    [Tooltip("Resources/ExperimentModels/<name> used while this limb is tracked.")]
    public string modelName = "synth_019";

    [Header("Two-point alignment landmarks (hinge space, splat units)")]
    [Tooltip("Arm: elbow point. Leg: back of the heel.")]
    public Vector3 proximalLandmarkLocal;
    [Tooltip("Arm: wrist point. Leg: tip of the toe.")]
    public Vector3 distalLandmarkLocal;
    public string proximalLandmarkName = "heel";
    public string distalLandmarkName = "toe tip";

    [Header("Persistence")]
    [Tooltip("Namespace for this rig's PlayerPrefs and calibration file (arm keeps its historical value).")]
    public string calibrationProfile = "leg";

    public Transform Base => baseTransform != null ? baseTransform : transform;

    private bool _captured;

    private void Awake()
    {
        if (baseTransform == null) baseTransform = transform;
        if (telemetry == null) telemetry = GetComponentInChildren<TelemetrySplatAvatarController>(true);
        if (hingeTransform == null && telemetry != null)
            hingeTransform = telemetry.splatHingeTransform != null ? telemetry.splatHingeTransform : telemetry.transform;
        if (captureFromSceneOnAwake) CaptureFromScene();
    }

    /// <summary>Copies the pipeline's currently serialized geometry into this profile (once).</summary>
    public void CaptureFromScene()
    {
        if (_captured) return;
        var solver = FindFirstObjectByType<SparsePoseSolver>();
        if (solver != null) solver.CaptureRigGeometry(this);
        var detector = FindFirstObjectByType<ForearmKeypointDetector>();
        if (detector != null) detector.CaptureRigGeometry(this);
        _captured = true;
    }

    /// <summary>All splat renderers of this rig (for opacity / visibility).</summary>
    public GaussianSplatRenderer[] Renderers => Base.GetComponentsInChildren<GaussianSplatRenderer>(true);
}
