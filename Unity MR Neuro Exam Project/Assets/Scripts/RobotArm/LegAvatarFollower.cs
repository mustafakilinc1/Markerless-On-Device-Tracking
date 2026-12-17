using UnityEngine;

/// <summary>
/// Drives the seated CC avatar's RIGHT leg from the leg robot's splat rig (LimbRig with limb == Leg)
/// and mirrors it onto the LEFT leg across the avatar's sagittal plane.
///
/// <para>Runs after <see cref="SplatArmAvatarFollower"/> (which owns the root and re-applies the seated
/// leg locals every LateUpdate). Each frame this component:</para>
/// <list type="number">
///   <item>puts the six leg bones back at their seated rest locals (so the result never depends on the
///         previous frame and VirtualPatientBehaviour's leg layer is simply overridden),</item>
///   <item>solves the right leg as a two-bone IK: hip is fixed by the seated body, the ankle target is
///         the leg rig's hinge, the knee lies on the circle of reachable knees nearest to
///         "ankle + shank-up * calf length" so the calf follows the splat shank; unreachable targets
///         straighten the leg toward the point, bones are never stretched,</item>
///   <item>sets the foot to hinge.rotation * (rest offset captured once), so the ankle follows the robot
///         hinge exactly; ToeBase stays at rest,</item>
///   <item>mirrors thigh/calf/foot rotation deltas (root space) onto the left leg.</item>
/// </list>
/// No-op (seated pose stays) when there is no Leg LimbRig, so other scenes are unaffected.
/// </summary>
[DefaultExecutionOrder(950)] // after SplatArmAvatarFollower (900) and LegRigPlacement (~850)
public class LegAvatarFollower : MonoBehaviour
{
    /// <summary>True while a LegAvatarFollower is posing the legs (VirtualPatientBehaviour yields its leg layer).</summary>
    public static bool IsDriving { get; private set; }

    [Tooltip("Right leg follows the leg splat rig, left leg mirrors it. Off or no leg rig: the follower's seated pose stays.")]
    public bool followLegRig = true;
    [Tooltip("Left leg mirrors the right across the avatar's sagittal plane.")]
    public bool mirrorLeftLeg = true;
    [Tooltip("Leg splat rig. Resolved from LimbRigManager (or any LimbRig with limb == Leg) when empty.")]
    public LimbRig legRig;
    [Tooltip("Seconds between [LegAvatar] status log lines (0 = off).")]
    public float logInterval = 3f;

    /// <summary>Distance between the avatar's right ankle and the splat hinge, metres (0 = on target).</summary>
    public float AnkleErrorM { get; private set; }
    /// <summary>Angle between the avatar's right calf and the splat shank axis, degrees.</summary>
    public float CalfVsShankDeg { get; private set; }

    private SplatArmAvatarFollower _follower;
    private readonly Transform[] _thigh = new Transform[2];   // [0] = left, [1] = right
    private readonly Transform[] _calf = new Transform[2];
    private readonly Transform[] _foot = new Transform[2];
    private readonly Quaternion[] _thighRest = new Quaternion[2];
    private readonly Quaternion[] _calfRest = new Quaternion[2];
    private readonly Quaternion[] _footRest = new Quaternion[2];
    private bool _restCaptured;
    private bool _footRelCaptured;
    private Quaternion _footRelHinge = Quaternion.identity;
    private float _nextResolve;
    private float _nextLog;
    private bool _bonesResolved;
    private bool _loggedActive;

    private void OnEnable()
    {
        _follower = GetComponent<SplatArmAvatarFollower>();
        if (_follower == null) return;
        _follower.Refitting += OnRefitting;
        _follower.Fitted += OnFitted;
    }

    private void OnDisable()
    {
        IsDriving = false;
        if (_follower == null) return;
        _follower.Refitting -= OnRefitting;
        _follower.Fitted -= OnFitted;
    }

    // A refit re-seats the legs from their CURRENT pose; give it the seated rest, not our IK output.
    private void OnRefitting()
    {
        if (_restCaptured) ApplyRest();
        _restCaptured = false;
        _footRelCaptured = false;
    }

    private void OnFitted()
    {
        if (!ResolveBones()) return;
        for (int i = 0; i < 2; i++)
        {
            _thighRest[i] = _thigh[i].localRotation;
            _calfRest[i] = _calf[i].localRotation;
            _footRest[i] = _foot[i].localRotation;
        }
        _restCaptured = true;
        _footRelCaptured = false;
    }

    private bool ResolveBones()
    {
        if (_bonesResolved) return true;
        string[] sides = { "L", "R" };
        for (int i = 0; i < 2; i++)
        {
            _thigh[i] = FindBone($"CC_Base_{sides[i]}_Thigh");
            _calf[i] = FindBone($"CC_Base_{sides[i]}_Calf");
            _foot[i] = FindBone($"CC_Base_{sides[i]}_Foot");
            if (_thigh[i] == null || _calf[i] == null || _foot[i] == null) return false;
        }
        _bonesResolved = true;
        return true;
    }

    private Transform FindBone(string boneName)
    {
        foreach (var t in GetComponentsInChildren<Transform>(true))
            if (t.name == boneName) return t;
        return null;
    }

    private void ApplyRest()
    {
        for (int i = 0; i < 2; i++)
        {
            _thigh[i].localRotation = _thighRest[i];
            _calf[i].localRotation = _calfRest[i];
            _foot[i].localRotation = _footRest[i];
        }
    }

    private LimbRig ResolveRig()
    {
        if (legRig != null) return legRig;
        if (Time.unscaledTime < _nextResolve) return null;
        _nextResolve = Time.unscaledTime + 1f;
        var mgr = LimbRigManager.Instance;
        if (mgr != null && mgr.legRig != null) legRig = mgr.legRig;
        else
        {
            foreach (var r in FindObjectsByType<LimbRig>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (r.limb == Limb.Leg) { legRig = r; break; }
        }
        return legRig;
    }

    private void LateUpdate()
    {
        IsDriving = false;
        if (!followLegRig || _follower == null || !_follower.IsFitted) return;
        if (!_restCaptured)
        {
            // Added after the follower's Fit (no Fitted event seen): the follower has just re-seated the legs.
            OnFitted();
            if (!_restCaptured) return;
        }
        var rig = ResolveRig();
        if (rig == null) return;
        Transform hinge = rig.hingeTransform != null ? rig.hingeTransform : rig.transform;
        if (!hinge.gameObject.activeInHierarchy) return;
        Transform legBase = rig.Base;

        ApplyRest();

        Transform thigh = _thigh[1], calf = _calf[1], foot = _foot[1];
        Quaternion rootRot = transform.rotation;
        Quaternion rootInv = Quaternion.Inverse(rootRot);

        // Rest rotations in root space (right and left), for the mirror.
        var restRoot = new Quaternion[2, 3];
        for (int i = 0; i < 2; i++)
        {
            restRoot[i, 0] = rootInv * _thigh[i].rotation;
            restRoot[i, 1] = rootInv * _calf[i].rotation;
            restRoot[i, 2] = rootInv * _foot[i].rotation;
        }

        Vector3 hip = thigh.position;
        Vector3 knee = calf.position;
        Vector3 ankle = foot.position;
        float l1 = (knee - hip).magnitude;
        float l2 = (ankle - knee).magnitude;
        if (l1 < 1e-4f || l2 < 1e-4f) return;

        Vector3 target = hinge.position;
        Vector3 shankUp = legBase.TransformDirection(Vector3.up).normalized;

        // Capture the foot's offset to the splat hinge once: with the calf exactly along the shank and the
        // foot in its seated relation to the calf, that is the foot orientation at hinge angle 0.
        if (!_footRelCaptured)
        {
            Quaternion calfRestW = calf.rotation;
            Quaternion footRestW = foot.rotation;
            Quaternion calfAligned = Quaternion.FromToRotation(ankle - knee, -shankUp) * calfRestW;
            Quaternion footAtZero = calfAligned * (Quaternion.Inverse(calfRestW) * footRestW);
            Quaternion h0 = hinge.parent != null ? hinge.parent.rotation : Quaternion.identity;
            _footRelHinge = Quaternion.Inverse(h0) * footAtZero;
            _footRelCaptured = true;
            LogRestSymmetry(restRoot);
        }

        // ── Two-bone IK, hip fixed ───────────────────────────────
        Vector3 toTarget = target - hip;
        float dist = toTarget.magnitude;
        float minReach = Mathf.Abs(l1 - l2) + 1e-3f;
        float maxReach = (l1 + l2) * 0.999f;
        float d = Mathf.Clamp(dist, minReach, maxReach);
        Vector3 u = dist > 1e-5f ? toTarget / dist : -transform.up;
        Vector3 anklePoint = hip + u * d;

        float x = (d * d + l1 * l1 - l2 * l2) / (2f * d);
        float h = Mathf.Sqrt(Mathf.Max(0f, l1 * l1 - x * x));
        Vector3 kneeCand = anklePoint + shankUp * l2;
        Vector3 pole = Vector3.ProjectOnPlane(kneeCand - hip, u);
        if (pole.sqrMagnitude < 1e-6f) pole = Vector3.ProjectOnPlane(knee - hip, u);          // keep rest bend
        if (pole.sqrMagnitude < 1e-6f) pole = Vector3.ProjectOnPlane(transform.forward, u);
        Vector3 newKnee = hip + u * x + pole.normalized * h;

        thigh.rotation = Quaternion.FromToRotation(knee - hip, newKnee - hip) * thigh.rotation;
        calf.rotation = Quaternion.FromToRotation(foot.position - calf.position, anklePoint - newKnee) * calf.rotation;
        foot.rotation = hinge.rotation * _footRelHinge;

        AnkleErrorM = (foot.position - target).magnitude;
        CalfVsShankDeg = Vector3.Angle(anklePoint - newKnee, -shankUp);

        // ── Mirror onto the left leg ─────────────────────────────
        if (mirrorLeftLeg)
        {
            Vector3 lat = rootInv * (_thigh[1].position - _thigh[0].position);
            lat.y = 0f;
            Vector3 n = lat.sqrMagnitude > 1e-8f ? lat.normalized : Vector3.right;   // root-space sagittal normal
            var cur = new[] { rootInv * thigh.rotation, rootInv * calf.rotation, rootInv * foot.rotation };
            var bones = new[] { _thigh[0], _calf[0], _foot[0] };
            for (int b = 0; b < 3; b++)
            {
                Quaternion delta = cur[b] * Quaternion.Inverse(restRoot[1, b]);
                Quaternion mirrored = MirrorRotation(delta, n);
                bones[b].rotation = rootRot * mirrored * restRoot[0, b];
            }
        }

        IsDriving = true;
        if (!_loggedActive)
        {
            _loggedActive = true;
            Debug.Log($"[LegAvatar] Right leg now follows '{rig.name}' (mirror={mirrorLeftLeg}); l1={l1:F3} l2={l2:F3} m.");
        }
        if (logInterval > 0f && Time.unscaledTime >= _nextLog)
        {
            _nextLog = Time.unscaledTime + logInterval;
            Debug.Log($"[LegAvatar] ankleErr={AnkleErrorM * 100f:F1} cm (reach {dist:F3}/{l1 + l2:F3} m" +
                      $"{(dist > maxReach ? ", UNREACHABLE" : "")}) calf-vs-shank={CalfVsShankDeg:F1} deg");
        }
    }

    /// <summary>Reflects a rotation across the plane with unit normal n (axial vector: -v + 2(v.n)n).</summary>
    private static Quaternion MirrorRotation(Quaternion q, Vector3 n)
    {
        Vector3 v = new Vector3(q.x, q.y, q.z);
        Vector3 m = -v + 2f * Vector3.Dot(v, n) * n;
        return new Quaternion(m.x, m.y, m.z, q.w);
    }

    private void LogRestSymmetry(Quaternion[,] restRoot)
    {
        Vector3 lat = Quaternion.Inverse(transform.rotation) * (_thigh[1].position - _thigh[0].position);
        lat.y = 0f;
        Vector3 n = lat.sqrMagnitude > 1e-8f ? lat.normalized : Vector3.right;
        Vector3 dirR = Quaternion.Inverse(transform.rotation) * (_foot[1].position - _calf[1].position);
        Vector3 dirL = Quaternion.Inverse(transform.rotation) * (_foot[0].position - _calf[0].position);
        Vector3 reflected = dirR - 2f * Vector3.Dot(dirR, n) * n;
        Vector3 thR = Quaternion.Inverse(transform.rotation) * (_calf[1].position - _thigh[1].position);
        Vector3 thL = Quaternion.Inverse(transform.rotation) * (_calf[0].position - _thigh[0].position);
        Vector3 thReflected = thR - 2f * Vector3.Dot(thR, n) * n;
        Debug.Log($"[LegAvatar] Rest symmetry: calf {Vector3.Angle(reflected, dirL):F1} deg, thigh " +
                  $"{Vector3.Angle(thReflected, thL):F1} deg off mirror (sagittal normal {n:F2} in root space).");
    }
}
