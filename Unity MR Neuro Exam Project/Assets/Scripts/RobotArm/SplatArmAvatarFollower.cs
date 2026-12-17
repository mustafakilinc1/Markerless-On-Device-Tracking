using UnityEngine;
using GaussianSplatting.Runtime;

/// <summary>
/// Binds a rigged human avatar (Character Creator / CC_Base bone naming) to the Gaussian
/// Splat arm so the avatar's arm follows the tracked arm.
///
/// <para>The splat arm's control point is the elbow hinge (<see cref="TelemetrySplatAvatarController.splatHingeTransform"/>),
/// so everything is anchored there:</para>
/// <list type="bullet">
///   <item>The avatar body is rigidly attached to the upper-arm splat frame (<see cref="splatArmBase"/>),
///         so it follows RobotBase anchor tracking and the arm's display offsets.</item>
///   <item>Segment directions come from the principal axes of the decoded splat positions; the
///         elbow bone sits on the forearm centreline and moves with the hinge frame.</item>
///   <item>The forearm bone is rigidly attached to the splat hinge's rotation, so it inherits the
///         hinge angle from whichever source drives it (vision EKF, BLE, editor simulation) and the
///         forearm calibration rotation offset — no separate angle/axis mapping to keep in sync.</item>
/// </list>
///
/// <para>Why not <see cref="TelemetrySplatAvatarController.avatarElbowTransform"/>: that path overwrites the
/// bone's localRotation with a bare axis rotation, which discards the rig's bind orientation.</para>
///
/// Use the "Fit To Splat Arm" context menu to preview the fit in the Editor. The fit is re-run in
/// Start so it always matches the live hinge pose and loaded calibration.
/// </summary>
[DefaultExecutionOrder(900)] // after KalmanPoseFusion / TelemetrySplatAvatarController / anchor tracking
public class SplatArmAvatarFollower : MonoBehaviour
{
    public enum ArmSide { Right, Left }

    [Header("Splat Arm")]
    [Tooltip("Controller that articulates the splat forearm. Its splatHingeTransform is the elbow control point.")]
    public TelemetrySplatAvatarController telemetryController;

    [Tooltip("Upper-arm splat frame (GaussianSplatArm). The avatar body is attached to this frame.")]
    public Transform splatArmBase;

    [Tooltip("Fallback elbow → shoulder direction in splatArmBase local space, used only when the upper-arm splat positions can't be read.")]
    public Vector3 upperArmDirectionInBase = new Vector3(0f, -1f, 0f);

    [Tooltip("Wrist endpoint of the scan in hinge-local coordinates. Leave at zero to fit the forearm axis without setting its length.")]
    [SerializeField] private Vector3 wristInHingeSpace;

    [Tooltip("Surface-centering adjustment for the avatar forearm, in splat hinge-local coordinates.")]
    [SerializeField] private Vector3 forearmCenterOffsetInHingeSpace;

    [Header("Scale")]
    [Tooltip("Scale the whole avatar uniformly with the splat arm, so the operator's arm Scale slider " +
             "(SplatArmOffsetController) sizes the patient together with the arm. Play mode only; the " +
             "avatar is refitted whenever the arm's scale changes.")]
    public bool scaleWithArm = true;

    [Tooltip("|splatArmBase.lossyScale| at which the avatar's authored size is correct. The avatar is " +
             "scaled by currentArmScale / this. 0.1607 = the arm scale the avatar was authored against " +
             "(GaussianSplatArm before the 2026-12-04 change to the measured 0.139).")]
    [SerializeField] private float referenceArmScale = 0.1607f;

    [Header("Avatar")]
    [Tooltip("Which avatar arm follows the splat arm.")]
    public ArmSide trackedArm = ArmSide.Right;

    [Tooltip("Rotate the avatar about world up so it faces the direction the forearm flexes toward.")]
    public bool faceFlexionDirection = true;

    [Tooltip("Let the untracked arm hang at the avatar's side instead of staying in the bind (A/T) pose.")]
    public bool relaxOtherArm = true;

    [Tooltip("Degrees the tracked upper arm swings out from the body. The elbow stays on the splat, so the body shifts instead.")]
    [Range(0f, 45f)]
    public float upperArmAbduction = 10f;

    [Tooltip("Degrees the untracked arm swings out from the body (only when Relax Other Arm is on).")]
    [Range(0f, 45f)]
    public float otherArmAbduction = 10f;

    [Tooltip("Metres added to the torso, spread over Waist/Spine01/Spine02. The shoulders stay on the splat, so the hips drop.")]
    [Range(0f, 0.2f)]
    public float torsoExtension = 0f;

    [Header("Sitting")]
    [Tooltip("Seat the avatar: thighs forward, shins down, feet flat. Height still follows the elbow on the splat. Turning it off does not stand the avatar back up; revert the leg bone overrides for that.")]
    public bool sitting = true;

    [Tooltip("Degrees each thigh turns outward from straight ahead.")]
    [Range(0f, 30f)]
    public float thighSplay = 8f;

    [Tooltip("Degrees the thighs tilt down from horizontal (positive = knees lower than hips).")]
    [Range(-20f, 30f)]
    public float thighPitch = 0f;

    [Tooltip("Degrees the pelvis rotates forward (positive = knees down). The thighs follow, which levels the seat.")]
    [Range(-20f, 20f)]
    public float hipPitch = 5f;

    [Tooltip("Resolved from CC_Base bone names when empty.")]
    public Transform upperArmBone;
    public Transform forearmBone;
    public Transform handBone;
    public Transform otherUpperArmBone;
    public Transform otherForearmBone;
    public Transform otherHandBone;

    private Transform _hinge;
    private bool _fitted;
    private Quaternion _rootRelBase;
    private Quaternion _forearmRelHinge;
    private Quaternion _upperArmLocal;
    private Quaternion _otherUpperArmLocal;
    private Quaternion _otherForearmLocal;
    // Legs, [0] = left, [1] = right.
    private readonly Transform[] _thighs = new Transform[2];
    private readonly Transform[] _calves = new Transform[2];
    private readonly Transform[] _feet = new Transform[2];
    private readonly Quaternion[] _thighLocal = new Quaternion[2];
    private readonly Quaternion[] _calfLocal = new Quaternion[2];
    private readonly Quaternion[] _footLocal = new Quaternion[2];
    private bool _legsPosed;
    private Transform _pelvis;
    private Quaternion _pelvisLocal;

    // Bind values of the bones the fit changes additively, captured once so re-fitting doesn't accumulate.
    [SerializeField, HideInInspector] private bool _bindCaptured;
    [SerializeField, HideInInspector] private Quaternion _pelvisBindLocal;
    [SerializeField, HideInInspector] private Vector3[] _spineBindLocalPos;
    private static readonly string[] SpineBones = { "CC_Base_Waist", "CC_Base_Spine01", "CC_Base_Spine02" };
    private Vector3 _elbowInHinge;
    private Vector3 _restElbowInBase;
    private Vector3 _upperArmAxisInBase;
    private Vector3 _upperArmLocalPos;
    private float _upperArmLength;

    public bool IsFitted => _fitted;

    // Hooks for pose layers on top of the fit (VirtualPatientBehaviour).
    /// <summary>Start of <see cref="Fit"/>: layers put their bones back first, or the fit bakes their offsets in.</summary>
    public event System.Action Refitting;
    /// <summary>End of a successful <see cref="Fit"/>: layers re-capture their base pose.</summary>
    public event System.Action Fitted;
    /// <summary>Each LateUpdate, after the rest pose is restored and before the elbow is placed on the
    /// hinge. Trunk changes made here move the body, not the tracked elbow.</summary>
    public event System.Action TrunkPosing;
    /// <summary>Each LateUpdate, after the tracked arm follows the hinge. For bones off the shoulder-elbow chain.</summary>
    public event System.Action ArmSolved;

    public Transform UpperArmBone => upperArmBone;

    private void Reset()
    {
        telemetryController = FindArmTelemetry();
        if (telemetryController != null && telemetryController.splatHingeTransform != null)
        {
            // The hinge's parent chain is GaussianSplatArm/Forearm/Forearm Visuals; the outermost
            // SplatArmOffsetController is GaussianSplatArm.
            var all = telemetryController.splatHingeTransform.GetComponentsInParent<SplatArmOffsetController>();
            if (all.Length > 0) splatArmBase = all[all.Length - 1].transform;
        }
    }

    private void Start()
    {
        // Scenes with a leg robot rig: the right leg follows it (LegAvatarFollower). Added before the first
        // Fit so it sees the Fitted event; scenes without a Leg LimbRig are untouched.
        if (Application.isPlaying && GetComponent<LegAvatarFollower>() == null)
        {
            var mgr = LimbRigManager.Instance;
            if (mgr != null && mgr.HasLeg) gameObject.AddComponent<LegAvatarFollower>();
        }
        Fit();
    }

    /// <summary>The ARM rig's hinge driver. TelemetrySplatAvatarController.Active becomes the leg's when the leg is tracked.</summary>
    private static TelemetrySplatAvatarController FindArmTelemetry()
    {
        var mgr = LimbRigManager.Instance;
        if (mgr != null && mgr.armRig != null && mgr.armRig.telemetry != null) return mgr.armRig.telemetry;
        return FindFirstObjectByType<TelemetrySplatAvatarController>();
    }

    [ContextMenu("Fit To Splat Arm")]
    public void Fit()
    {
        Refitting?.Invoke();
        _fitted = false;
        if (!ResolveReferences(out string error))
        {
            Debug.LogWarning($"[SplatArmAvatarFollower] Cannot fit: {error}");
            return;
        }

#if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            var toRecord = new Object[] { transform, upperArmBone, forearmBone, otherUpperArmBone, otherForearmBone };
            UnityEditor.Undo.RecordObjects(System.Array.FindAll(toRecord, o => o != null), "Fit Avatar To Splat Arm");
        }
#endif

        ApplyArmScale();

        // A refit mid-play must start from the un-slid shoulder, not the last frame's slide.
        if (_upperArmLength > 0f) upperArmBone.localPosition = _upperArmLocalPos;

        CaptureBindPose();
        ApplyTorsoExtension();

        Vector3 hingeAxisW = HingeAxisWorld();
        Vector3 upperDirW = UpperArmDirectionWorld();                                        // elbow → shoulder
        Vector3 forearmDirW = ForearmDirectionWorld(out Vector3 forearmPointW);                // elbow → tip

        // The hinge transform is the rotation pivot, but it sits ~2 cm off the splat centreline.
        // The avatar's elbow goes on the forearm centreline, at its closest approach to the hinge axis.
        Vector3 elbowW = ClosestPointOnLine(forearmPointW, forearmDirW, _hinge.position, hingeAxisW);

        Vector3 elbowToWrist = wristInHingeSpace == Vector3.zero
            ? Vector3.zero
            : _hinge.TransformPoint(wristInHingeSpace) - elbowW;
        bool fitWrist = elbowToWrist.sqrMagnitude > 1e-8f;
        elbowW += _hinge.TransformVector(forearmCenterOffsetInHingeSpace);

        // ── 1. Face the flexion direction ──────────────────────────
        if (faceFlexionDirection)
        {
            float flexLimit = Mathf.Abs(telemetryController.minAngleLimit) >= Mathf.Abs(telemetryController.maxAngleLimit)
                ? telemetryController.minAngleLimit
                : telemetryController.maxAngleLimit;
            Vector3 flexDirW = Quaternion.AngleAxis(Mathf.Sign(flexLimit) * 90f, hingeAxisW) * forearmDirW;
            Vector3 desiredFwd = Vector3.ProjectOnPlane(flexDirW, Vector3.up);
            Vector3 lateral = trackedArm == ArmSide.Right
                ? upperArmBone.position - otherUpperArmBone.position
                : otherUpperArmBone.position - upperArmBone.position;          // avatar's right
            Vector3 currentFwd = Vector3.ProjectOnPlane(Vector3.Cross(lateral, Vector3.up), Vector3.up);
            if (desiredFwd.sqrMagnitude > 1e-6f && currentFwd.sqrMagnitude > 1e-6f)
            {
                float yaw = Vector3.SignedAngle(currentFwd, desiredFwd, Vector3.up);
                transform.Rotate(Vector3.up, yaw, Space.World);
            }
        }

        // ── 1b. Sit ────────────────────────────────────────────────
        _legsPosed = false;
        if (sitting) PoseSeated();

        // ── 2. Pose the tracked arm along the splat segments ───────
        // Minimal (from-to) rotations keep the bind pose's twist, so the elbow crease
        // stays anterior and the rig bends in its anatomical plane.
        // Abduction tilts the upper arm away from the torso in the plane of the shoulders;
        // the forearm still follows the splat, so it clears the hips by the elbow's offset.
        Vector3 outward = Vector3.ProjectOnPlane(upperArmBone.position - otherUpperArmBone.position, upperDirW).normalized;
        AlignSegment(upperArmBone, forearmBone.position - upperArmBone.position,
            Abduct(-upperDirW, outward, upperArmAbduction));
        AlignSegment(forearmBone, handBone.position - forearmBone.position,
            fitWrist ? elbowToWrist : forearmDirW);

        if (relaxOtherArm)
        {
            // Mirror the tracked forearm's rest direction across the body's midline so both arms match.
            Vector3 mirroredForearm = forearmDirW - 2f * Vector3.Dot(forearmDirW, outward) * outward;
            AlignSegment(otherUpperArmBone, otherForearmBone.position - otherUpperArmBone.position,
                Abduct(-upperDirW, -outward, otherArmAbduction));
            AlignSegment(otherForearmBone, otherHandBone.position - otherForearmBone.position, mirroredForearm);
        }

        // ── 3. Put the elbow on the forearm centreline ─────────────
        transform.position += elbowW - forearmBone.position;
        if (fitWrist)
        {
            // The scan ends at the wrist joint. Move the hand as a unit so its
            // fingers and wrist articulation keep their original proportions.
            RecordUndo(handBone);
            handBone.position = elbowW + elbowToWrist;
        }

        // ── 4. Capture rigid attachments ───────────────────────────
        // The body is fixed at this rest height (seat/fingertip placement is tuned here).
        _upperArmLength = (forearmBone.position - upperArmBone.position).magnitude;
        _upperArmLocalPos = upperArmBone.localPosition;
        _elbowInHinge = _hinge.InverseTransformPoint(elbowW);
        _restElbowInBase = splatArmBase.InverseTransformPoint(elbowW);
        _upperArmAxisInBase = splatArmBase.InverseTransformDirection(upperDirW);
        _rootRelBase = Quaternion.Inverse(splatArmBase.rotation) * transform.rotation;
        _forearmRelHinge = Quaternion.Inverse(_hinge.rotation) * forearmBone.rotation;
        _upperArmLocal = upperArmBone.localRotation;
        _otherUpperArmLocal = otherUpperArmBone.localRotation;
        _otherForearmLocal = otherForearmBone.localRotation;
        _fitted = true;
        Fitted?.Invoke();

        Debug.Log($"[SplatArmAvatarFollower] Fitted {trackedArm} arm: elbow={elbowW:F3} hingeAxis={hingeAxisW:F2} " +
                  $"upperDir={upperDirW:F2} forearmDir={forearmDirW:F2} " +
                  $"avatarForearmLen={(handBone.position - forearmBone.position).magnitude:F3}m");
    }

    // ── Arm-linked scale ───────────────────────────────────────
    private Vector3 _authoredLocalScale;
    private bool _authoredScaleCaptured;
    private float _fitArmScale;

    private float CurrentArmScale => splatArmBase != null ? Mathf.Abs(splatArmBase.lossyScale.y) : 0f;

    /// <summary>
    /// Sizes the avatar root to the arm before a fit. Play mode only, so an edit-mode
    /// "Fit To Splat Arm" never bakes a runtime scale into the scene.
    /// </summary>
    private void ApplyArmScale()
    {
        _fitArmScale = CurrentArmScale;
        if (!Application.isPlaying || !scaleWithArm || referenceArmScale <= 1e-6f || _fitArmScale <= 1e-6f)
            return;
        if (!_authoredScaleCaptured)
        {
            _authoredLocalScale = transform.localScale;
            _authoredScaleCaptured = true;
        }
        transform.localScale = _authoredLocalScale * (_fitArmScale / referenceArmScale);
    }

    private void LateUpdate()
    {
        if (!_fitted || _hinge == null || splatArmBase == null) return;

        // The arm Scale slider (or a saved scale loaded after our Start) resized the arm:
        // resize the patient with it and refit, since every rigid attachment below was
        // captured at the old size.
        if (scaleWithArm && Application.isPlaying
            && Mathf.Abs(CurrentArmScale - _fitArmScale) > 1e-4f * Mathf.Max(_fitArmScale, 1e-3f))
        {
            Fit();
            if (!_fitted) return;
            Debug.Log($"[SplatArmAvatarFollower] Arm scale {_fitArmScale:F4} -> avatar scale " +
                      $"{transform.localScale.x:F3} (reference {referenceArmScale:F4})");
        }

        transform.rotation = splatArmBase.rotation * _rootRelBase;
        upperArmBone.localRotation = _upperArmLocal;
        if (_legsPosed)
        {
            _pelvis.localRotation = _pelvisLocal;
            for (int i = 0; i < 2; i++)
            {
                _thighs[i].localRotation = _thighLocal[i];
                _calves[i].localRotation = _calfLocal[i];
                _feet[i].localRotation = _footLocal[i];
            }
        }
        if (relaxOtherArm)
        {
            otherUpperArmBone.localRotation = _otherUpperArmLocal;
            otherForearmBone.localRotation = _otherForearmLocal;
        }
        TrunkPosing?.Invoke();

        // Body: fixed in the upper-arm splat frame at its rest height — it never follows the hinge angle.
        upperArmBone.localPosition = _upperArmLocalPos;
        transform.position += splatArmBase.TransformPoint(_restElbowInBase) - forearmBone.position;

        // The elbow point sits ~2 cm off the hinge pivot, so it orbits as the arm flexes. Instead of moving
        // the body, the shoulder joint slides along the upper-arm axis just enough for a rigid upper arm
        // to reach it (0 at rest, ~16 mm at most mid-flexion), then the upper arm re-aims at it.
        Vector3 elbowTarget = _hinge.TransformPoint(_elbowInHinge);
        Vector3 axis = splatArmBase.TransformDirection(_upperArmAxisInBase).normalized;
        upperArmBone.position += axis * ShoulderSlideToReach(upperArmBone.position, axis, elbowTarget, _upperArmLength);
        AlignSegment(upperArmBone, forearmBone.position - upperArmBone.position, elbowTarget - upperArmBone.position);

        forearmBone.rotation = _hinge.rotation * _forearmRelHinge;
        ArmSolved?.Invoke();
    }

    /// <summary>
    /// Thighs forward, shins vertical, feet kept at their pre-sit orientation (flat).
    /// Must run after the body faces its final direction.
    /// </summary>
    private void PoseSeated()
    {
        string[] sides = { "L", "R" };
        for (int i = 0; i < 2; i++)
        {
            _thighs[i] = FindBone($"CC_Base_{sides[i]}_Thigh");
            _calves[i] = FindBone($"CC_Base_{sides[i]}_Calf");
            _feet[i] = FindBone($"CC_Base_{sides[i]}_Foot");
            if (_thighs[i] == null || _calves[i] == null || _feet[i] == null)
            {
                Debug.LogWarning("[SplatArmAvatarFollower] Cannot sit: expected CC_Base_[L|R]_Thigh/Calf/Foot bones.");
                return;
            }
        }

        _pelvis = FindBone("CC_Base_Pelvis");
        if (_pelvis == null)
        {
            Debug.LogWarning("[SplatArmAvatarFollower] Cannot sit: expected a CC_Base_Pelvis bone.");
            return;
        }

        Vector3 right = _thighs[1].position - _thighs[0].position;
        Vector3 forward = Vector3.ProjectOnPlane(Vector3.Cross(right, Vector3.up), Vector3.up).normalized;
        if (forward.sqrMagnitude < 1e-6f) return;

        // Pitch the pelvis from its bind orientation, about the body's left-right axis.
        RecordUndo(_pelvis);
        Vector3 lateral = Vector3.Cross(Vector3.up, forward);
        _pelvis.localRotation = _pelvisBindLocal;
        _pelvis.rotation = Quaternion.AngleAxis(hipPitch, lateral) * _pelvis.rotation;
        _pelvisLocal = _pelvis.localRotation;

        for (int i = 0; i < 2; i++)
        {
            RecordUndo(_thighs[i], _calves[i], _feet[i]);

            // Captured relative to the root so re-fitting from an already seated pose is stable.
            Quaternion footRelRoot = Quaternion.Inverse(transform.rotation) * _feet[i].rotation;

            float outward = i == 0 ? -1f : 1f;
            Vector3 thighDir = Quaternion.AngleAxis(outward * thighSplay, Vector3.up) * forward;
            thighDir = Quaternion.AngleAxis(thighPitch + hipPitch, Vector3.Cross(Vector3.up, thighDir)) * thighDir;

            AlignSegment(_thighs[i], _calves[i].position - _thighs[i].position, thighDir);
            AlignSegment(_calves[i], _feet[i].position - _calves[i].position, Vector3.down);
            _feet[i].rotation = transform.rotation * footRelRoot;

            _thighLocal[i] = _thighs[i].localRotation;
            _calfLocal[i] = _calves[i].localRotation;
            _footLocal[i] = _feet[i].localRotation;
        }
        _legsPosed = true;
    }

    private void CaptureBindPose()
    {
        if (_bindCaptured && _spineBindLocalPos != null && _spineBindLocalPos.Length == SpineBones.Length) return;

        var pelvis = FindBone("CC_Base_Pelvis");
        _pelvisBindLocal = pelvis != null ? pelvis.localRotation : Quaternion.identity;
        _spineBindLocalPos = new Vector3[SpineBones.Length];
        for (int i = 0; i < SpineBones.Length; i++)
        {
            var b = FindBone(SpineBones[i]);
            _spineBindLocalPos[i] = b != null ? b.localPosition : Vector3.zero;
        }
        _bindCaptured = true;
    }

    /// <summary>Lengthens each spine segment along its own bind offset by an equal share.</summary>
    private void ApplyTorsoExtension()
    {
        float share = torsoExtension / SpineBones.Length;
        for (int i = 0; i < SpineBones.Length; i++)
        {
            var b = FindBone(SpineBones[i]);
            Vector3 bind = _spineBindLocalPos[i];
            if (b == null || bind.sqrMagnitude < 1e-10f) continue;
            RecordUndo(b);
            // localPosition is in the parent's (unscaled) bone space, which is metres for this rig.
            b.localPosition = bind + bind.normalized * share;
        }
    }

    private static void RecordUndo(params Object[] objects)
    {
#if UNITY_EDITOR
        if (!Application.isPlaying)
            UnityEditor.Undo.RecordObjects(objects, "Fit Avatar To Splat Arm");
#endif
    }

    private bool ResolveReferences(out string error)
    {
        error = null;
        if (telemetryController == null)
            telemetryController = FindArmTelemetry();
        if (telemetryController == null) { error = "no TelemetrySplatAvatarController"; return false; }

        _hinge = telemetryController.splatHingeTransform != null
            ? telemetryController.splatHingeTransform
            : telemetryController.transform;
        if (splatArmBase == null) { error = "splatArmBase is not assigned"; return false; }

        string side = trackedArm == ArmSide.Right ? "R" : "L";
        string other = trackedArm == ArmSide.Right ? "L" : "R";
        if (upperArmBone == null) upperArmBone = FindBone($"CC_Base_{side}_Upperarm");
        if (forearmBone == null) forearmBone = FindBone($"CC_Base_{side}_Forearm");
        if (handBone == null) handBone = FindBone($"CC_Base_{side}_Hand");
        if (otherUpperArmBone == null) otherUpperArmBone = FindBone($"CC_Base_{other}_Upperarm");
        if (otherForearmBone == null) otherForearmBone = FindBone($"CC_Base_{other}_Forearm");
        if (otherHandBone == null) otherHandBone = FindBone($"CC_Base_{other}_Hand");

        if (upperArmBone == null || forearmBone == null || handBone == null ||
            otherUpperArmBone == null || otherForearmBone == null || otherHandBone == null)
        {
            error = "could not resolve arm bones (expected CC_Base_[R|L]_Upperarm/Forearm/Hand)";
            return false;
        }
        return true;
    }

    private Transform FindBone(string boneName)
    {
        foreach (var t in GetComponentsInChildren<Transform>(true))
            if (t.name == boneName) return t;
        return null;
    }

    private Vector3 HingeAxisWorld()
    {
        Vector3 local;
        switch (telemetryController.splatHingeAxis)
        {
            case TelemetrySplatAvatarController.RotationAxis.PositiveX: local = Vector3.right; break;
            case TelemetrySplatAvatarController.RotationAxis.NegativeX: local = Vector3.left; break;
            case TelemetrySplatAvatarController.RotationAxis.PositiveY: local = Vector3.up; break;
            case TelemetrySplatAvatarController.RotationAxis.NegativeY: local = Vector3.down; break;
            case TelemetrySplatAvatarController.RotationAxis.PositiveZ: local = Vector3.forward; break;
            default: local = Vector3.back; break;
        }
        return (_hinge.rotation * local).normalized;
    }

    /// <summary>Elbow → forearm tip: principal axis of the forearm splats, through <paramref name="pointOnAxis"/>.</summary>
    private Vector3 ForearmDirectionWorld(out Vector3 pointOnAxis)
    {
        pointOnAxis = _hinge.position;
        var renderer = _hinge.GetComponentInChildren<GaussianSplatRenderer>();
        if (TrySplatSegmentAxis(renderer, _hinge.position, out Vector3 axis, out Vector3 centroid))
        {
            pointOnAxis = centroid;
            return axis;
        }

        // Bounds centre is skewed by uneven splat density (measured ~17° off on the forearm),
        // so it is only a fallback for compressed assets.
        if (renderer != null && renderer.asset != null)
        {
            Vector3 centreAsset = (renderer.asset.boundsMin + renderer.asset.boundsMax) * 0.5f;
            Vector3 dir = renderer.transform.TransformPoint(centreAsset) - _hinge.position;
            if (dir.sqrMagnitude > 1e-8f) return dir.normalized;
        }
        return -UpperArmDirectionWorld();
    }

    /// <summary>Elbow → shoulder: principal axis of the upper-arm splats.</summary>
    private Vector3 UpperArmDirectionWorld()
    {
        GaussianSplatRenderer upperRenderer = null;
        foreach (var r in splatArmBase.GetComponentsInChildren<GaussianSplatRenderer>(true))
        {
            if (!r.transform.IsChildOf(_hinge) && !_hinge.IsChildOf(r.transform)) { upperRenderer = r; break; }
        }
        if (TrySplatSegmentAxis(upperRenderer, _hinge.position, out Vector3 axis, out _))
            return axis;
        return splatArmBase.TransformDirection(upperArmDirectionInBase).normalized;
    }

    /// <summary>
    /// World-space principal axis of a splat segment, oriented away from <paramref name="pivotWorld"/>.
    /// </summary>
    private static bool TrySplatSegmentAxis(GaussianSplatRenderer renderer, Vector3 pivotWorld,
        out Vector3 axisWorld, out Vector3 centroidWorld)
    {
        axisWorld = Vector3.zero;
        centroidWorld = Vector3.zero;
        Vector3[] raw = renderer != null ? ReadSplatPositions(renderer.asset) : null;
        if (raw == null || raw.Length < 3) return false;
        Vector3[] pos = TrimOutliers(raw, renderer.transform.InverseTransformPoint(pivotWorld));
        if (pos.Length < 3) return false;
        int n = pos.Length;

        double mx = 0, my = 0, mz = 0;
        for (int i = 0; i < n; i++) { mx += pos[i].x; my += pos[i].y; mz += pos[i].z; }
        mx /= n; my /= n; mz /= n;

        double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
        for (int i = 0; i < n; i++)
        {
            double dx = pos[i].x - mx, dy = pos[i].y - my, dz = pos[i].z - mz;
            xx += dx * dx; xy += dx * dy; xz += dx * dz; yy += dy * dy; yz += dy * dz; zz += dz * dz;
        }

        // Power iteration for the dominant eigenvector (segments are long and thin, so it converges fast).
        double ax = 1, ay = 1, az = 1;
        for (int it = 0; it < 64; it++)
        {
            double nx = xx * ax + xy * ay + xz * az;
            double ny = xy * ax + yy * ay + yz * az;
            double nz = xz * ax + yz * ay + zz * az;
            double len = System.Math.Sqrt(nx * nx + ny * ny + nz * nz);
            if (len < 1e-12) return false;
            ax = nx / len; ay = ny / len; az = nz / len;
        }

        centroidWorld = renderer.transform.TransformPoint(new Vector3((float)mx, (float)my, (float)mz));
        axisWorld = renderer.transform.TransformVector(new Vector3((float)ax, (float)ay, (float)az)).normalized;
        if (Vector3.Dot(axisWorld, centroidWorld - pivotWorld) < 0f) axisWorld = -axisWorld;
        return true;
    }

    /// <summary>
    /// Drops non-finite centres and floaters before the PCA. The final_robot scans carry ~3-4%
    /// floaters out to 17x the segment length (forearm: p95 1.83 units, max 31.8) plus 3 NaN
    /// coordinates; untrimmed, the NaNs zeroed the forearm axis and the avatar's forearm was
    /// fitted 66° / 28 cm off the splat. The cut (1.25x the 90th-percentile distance from the
    /// pivot) lies beyond every splat of the older forearm2/upperarm scans, so their fit is
    /// unchanged.
    /// </summary>
    private static Vector3[] TrimOutliers(Vector3[] pos, Vector3 pivotLocal)
    {
        var finite = new System.Collections.Generic.List<Vector3>(pos.Length);
        foreach (var p in pos)
            if (!float.IsNaN(p.x + p.y + p.z) && !float.IsInfinity(p.x + p.y + p.z)) finite.Add(p);
        if (finite.Count < 3) return finite.ToArray();

        var dist = new float[finite.Count];
        for (int i = 0; i < dist.Length; i++) dist[i] = (finite[i] - pivotLocal).sqrMagnitude;
        var sorted = (float[])dist.Clone();
        System.Array.Sort(sorted);
        float cut = sorted[(int)(0.9f * (sorted.Length - 1))] * 1.25f * 1.25f; // squared

        var kept = new System.Collections.Generic.List<Vector3>(finite.Count);
        for (int i = 0; i < dist.Length; i++)
            if (dist[i] <= cut) kept.Add(finite[i]);
        return kept.ToArray();
    }

    /// <summary>
    /// Asset-space splat centres. Mirrors GaussianSplatAssetCreator's encoding: Float32 is raw;
    /// the Norm formats are 0..1 within each 256-splat chunk's position range.
    /// </summary>
    private static Vector3[] ReadSplatPositions(GaussianSplatAsset asset)
    {
        if (asset == null || asset.posData == null || asset.splatCount <= 0) return null;
        int count = asset.splatCount;
        var result = new Vector3[count];

        if (asset.posFormat == GaussianSplatAsset.VectorFormat.Float32)
        {
            var f = asset.posData.GetData<float>();
            if (f.Length < count * 3) return null;
            for (int i = 0; i < count; i++) result[i] = new Vector3(f[i * 3], f[i * 3 + 1], f[i * 3 + 2]);
            return result;
        }

        if (asset.chunkData == null) return null;
        var chunks = asset.chunkData.GetData<GaussianSplatAsset.ChunkInfo>();
        var b = asset.posData.GetData<byte>();
        int size = GaussianSplatAsset.GetVectorSize(asset.posFormat);
        if (b.Length < count * size) return null;

        for (int i = 0; i < count; i++)
        {
            int o = i * size;
            Vector3 t;
            switch (asset.posFormat)
            {
                case GaussianSplatAsset.VectorFormat.Norm16:
                    t = new Vector3((b[o] | b[o + 1] << 8) / 65535f, (b[o + 2] | b[o + 3] << 8) / 65535f, (b[o + 4] | b[o + 5] << 8) / 65535f);
                    break;
                case GaussianSplatAsset.VectorFormat.Norm11:
                {
                    uint e = (uint)(b[o] | b[o + 1] << 8 | b[o + 2] << 16 | b[o + 3] << 24);
                    t = new Vector3((e & 2047) / 2047f, ((e >> 11) & 1023) / 1023f, ((e >> 21) & 2047) / 2047f);
                    break;
                }
                default: // Norm6 (6.5.5)
                {
                    uint e = (uint)(b[o] | b[o + 1] << 8);
                    t = new Vector3((e & 63) / 63f, ((e >> 6) & 31) / 31f, ((e >> 11) & 31) / 31f);
                    break;
                }
            }
            var c = chunks[i / GaussianSplatAsset.kChunkSize];
            result[i] = new Vector3(Mathf.Lerp(c.posX.x, c.posX.y, t.x),
                                    Mathf.Lerp(c.posY.x, c.posY.y, t.y),
                                    Mathf.Lerp(c.posZ.x, c.posZ.y, t.z));
        }
        return result;
    }

    /// <summary>
    /// Smallest slide <c>u</c> along unit <paramref name="axis"/> such that |target − (shoulder + axis·u)| = length.
    /// Falls back to the closest approach when the target is out of reach sideways.
    /// </summary>
    private static float ShoulderSlideToReach(Vector3 shoulder, Vector3 axis, Vector3 target, float length)
    {
        Vector3 w = target - shoulder;
        float b = Vector3.Dot(w, axis);
        float disc = b * b - w.sqrMagnitude + length * length;
        if (disc < 0f) return b;
        float r = Mathf.Sqrt(disc);
        return Mathf.Abs(b - r) < Mathf.Abs(b + r) ? b - r : b + r;
    }

    /// <summary>Point on line A closest to line B (A itself when the lines are parallel).</summary>
    private static Vector3 ClosestPointOnLine(Vector3 pointA, Vector3 dirA, Vector3 pointB, Vector3 dirB)
    {
        Vector3 w = pointA - pointB;
        float b = Vector3.Dot(dirA, dirB);
        float denom = 1f - b * b; // dirs are unit length
        if (denom < 1e-6f) return pointA;
        float s = (b * Vector3.Dot(dirB, w) - Vector3.Dot(dirA, w)) / denom;
        return pointA + dirA * s;
    }

    private static Vector3 Abduct(Vector3 down, Vector3 outward, float degrees)
    {
        if (outward.sqrMagnitude < 1e-8f) return down;
        float rad = degrees * Mathf.Deg2Rad;
        return (down * Mathf.Cos(rad) + outward * Mathf.Sin(rad)).normalized;
    }

    private static void AlignSegment(Transform bone, Vector3 currentDir, Vector3 targetDir)
    {
        if (currentDir.sqrMagnitude < 1e-8f || targetDir.sqrMagnitude < 1e-8f) return;
        bone.rotation = Quaternion.FromToRotation(currentDir, targetDir) * bone.rotation;
    }
}
