using UnityEngine;

/// <summary>
/// Procedural behaviour layer for the virtual patient: acts out a <see cref="PatientCondition"/>
/// (healthy, MS hemispasticity, Parkinsonian rigidity) on top of <see cref="SplatArmAvatarFollower"/>.
///
/// <para>The follower re-poses the body every LateUpdate and pins the tracked elbow to the robot
/// hinge, so this layer works through its hooks:</para>
/// <list type="bullet">
///   <item><see cref="SplatArmAvatarFollower.TrunkPosing"/>: stoop, breathing and sway on the spine
///         and clavicles, keeping the tracked shoulder where it was and the upper arm's world rotation,
///         so the elbow stays on the hinge without the body (and legs) sliding.</item>
///   <item><see cref="SplatArmAvatarFollower.ArmSolved"/>: head, jaw, eye gaze and face, both hands
///         and fingers (tone, tremor, fidgets), the free arm, and, only with <see cref="animateLegs"/>,
///         the legs. Jaw, eye and finger bones come from the Neutral_M rig transfer (Tools > Virtual
///         Patient > Transfer CC Face Rig); without them those motions are skipped.</item>
/// </list>
/// <para>The tracked forearm is never touched: its angle belongs to the arm robot. The legs stay
/// on the static leg trainer robot unless <see cref="animateLegs"/> is on.</para>
///
/// <para>Every bone is reset to the rest pose captured after the fit before offsets are applied, so
/// nothing accumulates whether or not the follower owns that bone. Switching condition crossfades
/// posture and tone over <see cref="transitionTime"/>.</para>
///
/// <para>Ankle reflex and clonus are elicited signs, so (with <see cref="animateLegs"/>) they play only
/// when asked (<see cref="TriggerAnkleReflex"/>, <see cref="TriggerAnkleClonus"/>), with the responses
/// of the current condition: brisk reflex and sustained clonus on the spastic side, normal elsewhere.</para>
/// </summary>
[DisallowMultipleComponent]
[RequireComponent(typeof(SplatArmAvatarFollower))]
public class VirtualPatientBehaviour : MonoBehaviour
{
    private const int Left = 0, Right = 1;
    // Profile movementSmoothTime of a healthy patient; noise-driven motion slows by the same ratio.
    private const float HealthyMovementTime = 0.35f;
    private const float ReflexLatency = 0.035f;
    private const float ClonusRampTime = 0.15f;
    private const float ClonusReleaseTime = 0.3f;
    private const float NodDuration = 0.6f;
    // CC4 expression profile, Jaw_Open: JawRoot rotation (0, 0, 0.2663, 0.9639) = 30.9°; + about
    // the head's right axis swings the chin down and back.
    private const float JawOpenDegrees = 30.9f;
    private const float EyeYawLimit = 25f, EyePitchLimit = 18f;
    private static readonly string[] FingerNames = { "Thumb", "Index", "Mid", "Ring", "Pinky" };
    // Finger flexion per joint (proximal, middle, distal), degrees: relaxed vs a spastic fist.
    private static readonly Vector3 RelaxedCurl = new Vector3(12f, 18f, 8f), FistCurl = new Vector3(60f, 80f, 45f);
    private static readonly Vector3 RelaxedThumb = new Vector3(5f, 8f, 6f), FistThumb = new Vector3(20f, 30f, 25f);

    [Header("Condition")]
    [SerializeField] private PatientCondition condition = PatientCondition.Healthy;

    [Tooltip("Severity grade of the current condition (MAS 1-4 for spasticity, UPDRS 1-3 for rigidity; " +
             "ignored for healthy). Clamped to PatientSeverity.Min/Max of the condition.")]
    [SerializeField] private int severity = 2;

    [Tooltip("Put the hemispasticity and the tremor-dominant side on the tracked (robot) arm, the one the trainee examines.")]
    [SerializeField] private bool affectedSideIsTrackedArm = true;
    [Tooltip("Affected side when it does not follow the tracked arm.")]
    [SerializeField] private SplatArmAvatarFollower.ArmSide affectedSide = SplatArmAvatarFollower.ArmSide.Right;

    [Tooltip("Seconds posture, tone and tremor take to blend when the condition changes.")]
    [Range(0f, 5f)] public float transitionTime = 1.5f;

    [Header("Profiles")]
    public PatientConditionProfile healthy = PatientConditionProfile.Healthy();
    public PatientConditionProfile spasticity = PatientConditionProfile.Spasticity();
    public PatientConditionProfile rigidity = PatientConditionProfile.Rigidity();

    [Header("MS extras (Spasticity condition only)")]
    [Tooltip("Cerebellar ataxia of the free (contralateral) arm: kinetic/intention tremor that grows toward the end " +
             "of each move, dysmetria and decomposed moves. No tremor at rest; no titubation. Crossfades with the condition.")]
    public bool msAtaxia = true;
    [Tooltip("Left internuclear ophthalmoplegia: on rightward gaze the left eye adducts slowly and falls a little short, " +
             "the right eye shows brief dissociated nystagmus. Leftward gaze and small glances stay normal.")]
    public bool msIno = true;

    [Header("Stooped posture (at stoop = 1)")]
    [Tooltip("Upper-trunk flexion spread over Spine01/Spine02. The waist leans back to keep the tracked shoulder on the arm robot.")]
    [Range(0f, 40f)] public float trunkFlexDeg = 28f;
    [Tooltip("Clavicle protraction (rounded shoulders).")]
    [Range(0f, 25f)] public float shoulderRoundDeg = 14f;
    [Tooltip("Neck flexion: the head juts forward and down.")]
    [Range(0f, 40f)] public float neckFlexDeg = 30f;
    [Tooltip("Head extension on top of the flexed neck, so the patient still looks ahead.")]
    [Range(0f, 30f)] public float headLiftDeg = 12f;
    [Tooltip("Free arm held forward and flexed at the elbow.")]
    [Range(0f, 30f)] public float freeArmFlexDeg = 12f;

    [Header("Legs")]
    [Tooltip("Off: the legs stay exactly as the follower seats them, on the static leg trainer robot. " +
             "On: foot posture, fidgets and the ankle reflex / clonus tests move the avatar's legs.")]
    public bool animateLegs;
    [Tooltip("Seconds the examiner holds the foot dorsiflexed in the clonus test.")]
    [Range(1f, 8f)] public float clonusHoldSeconds = 4f;
    [Tooltip("Passive dorsiflexion of the clonus test, degrees.")]
    [Range(5f, 30f)] public float clonusDorsiflexDeg = 15f;

    [Header("Attention")]
    [Tooltip("What the patient looks at when attending to the examiner. The main camera when empty.")]
    public Transform examiner;
    [Tooltip("Seed for the spontaneous behaviour. 0 = different every run.")]
    public int randomSeed;

    public event System.Action<PatientCondition> ConditionChanged;
    /// <summary>Raised with the clamped grade whenever condition or severity changes.</summary>
    public event System.Action<int> SeverityChanged;

    public PatientCondition Condition
    {
        get => condition;
        set => SetCondition(value);
    }

    /// <summary>Severity grade of the current condition, clamped to its scale.</summary>
    public int Severity
    {
        get => PatientSeverity.Clamp(condition, severity);
        set => SetSeverity(value);
    }

    public SplatArmAvatarFollower.ArmSide AffectedSide =>
        affectedSideIsTrackedArm && _follower != null ? _follower.trackedArm : affectedSide;

    /// <summary>Live (blended) parameters. Read-only for callers.</summary>
    public PatientConditionProfile Current => _current;

    public PatientFaceRig Face => _face;

    /// <summary>Breathing cycle phase in radians; chest inhale = 0.5 - 0.5·cos(phase). For audio sync.</summary>
    public float BreathPhase => _breathPhase;

    /// <summary>Speed of the hand fidget of a side (0 = Left, 1 = Right), degrees/s. For audio cues.</summary>
    public float HandFidgetSpeed(int side) => _handFidget[side].velocity.magnitude;

    private struct Bone
    {
        public Transform t;
        public Quaternion rest;
        public void Restore() { if (t != null) t.localRotation = rest; }
    }

    private enum AnkleTestKind { None, Reflex, Clonus }

    private struct AnkleTest
    {
        public AnkleTestKind kind;
        public float time;
        public float reflexDeg, riseTime, clonusHz, clonusDeg;
        public int afterBeats, clonusBeats;
    }

    private struct Fidget
    {
        public Vector3 value, velocity, target;
        public float next;
    }

    private SplatArmAvatarFollower _follower;
    private PatientFaceRig _face;
    private System.Random _rng;
    private bool _captured;
    private bool _handAxesValid;

    private Bone _waist, _spine01, _spine02, _neck01, _neck02, _head;
    private Vector3 _waistRestPosition;
    private readonly Bone[] _clavicle = new Bone[2];
    private readonly Bone[] _upperArm = new Bone[2];
    private readonly Bone[] _forearm = new Bone[2];
    private readonly Bone[] _hand = new Bone[2];
    private readonly Bone[] _thigh = new Bone[2];
    private readonly Bone[] _foot = new Bone[2];
    // Hand-local wrist axes and forearm-local elbow flexion axis, from the bind pose.
    private readonly Vector3[] _handDistal = new Vector3[2];
    private readonly Vector3[] _handFlexAxis = new Vector3[2];
    private readonly Vector3[] _elbowFlexAxis = new Vector3[2];
    // Face and finger bones from the Neutral_M rig transfer; without them those motions are skipped.
    private Bone _jaw;
    private readonly Bone[] _eye = new Bone[2];
    private readonly Bone[][] _fingers = { new Bone[15], new Bone[15] };   // [side][finger * 3 + joint], thumb first
    private Vector3 _jawAxisInParent, _eyeUpInHead, _eyeRightInHead;

    private PatientCondition _activeCondition;
    private int _activeSeverity = -1;
    // Base profile of the condition adjusted to the current severity: what _current blends toward.
    private PatientConditionProfile _target;
    private PatientConditionProfile _current;
    private PatientConditionProfile _blendFrom;
    private float _blend = 1f;

    private float _time, _noiseTime;
    private float _breathPhase;
    private readonly float[] _tremorPhase = new float[2];
    private float _nextBlink, _blinkTime = -1f;
    private bool _doubleBlink;
    private float _nextSmile, _smileUntil, _smile, _smileVelocity;
    private float _nextGlance;
    private bool _attendExaminer;
    private float _nodTime = -1f;
    private Vector2 _glance, _headAngles, _headVelocity;
    private Vector2 _eyeAngles, _eyeVelocity, _microSaccade;
    private float _nextMicroSaccade;
    // Per-eye yaw actually applied (index Left/Right = the patient's anatomical sides). Equal to _eyeAngles.x
    // unless INO is active. _inoYaw is the slowed left-eye follower, always tracking so it can be blended in.
    private readonly float[] _eyeYaw = new float[2];
    private float _inoYaw, _inoVelocity, _eyeTargetPrev, _saccadeTime = 1e3f, _nystagmusDeg;
    private int _nystagmusBeats;
    private float _inoGate, _ataxiaGate;
    // Rest-tremor episodes per hand: envelope (0-1), on/off state and the time it flips.
    private readonly float[] _tremorEnv = new float[2];
    private readonly bool[] _tremorOn = new bool[2];
    private readonly float[] _tremorFlip = new float[2];
    // Ataxia of the free arm: size of the current sub-move, linger envelope of the kinetic tremor, its phase,
    // pending second stage (decomposition / dysmetria correction) and the wrist term for the hand loop.
    private float _freeArmMoveSize, _ataxiaEnv, _ataxiaPhase, _ataxiaWrist, _ataxiaPauseUntil = -1f;
    private Vector3 _ataxiaNext;
    private int _ataxiaStage;   // 0 none, 1 decomposition (pause then final), 2 overshoot (pause then correct)
    private readonly Fidget[] _handFidget = new Fidget[2];
    private readonly Fidget[] _footFidget = new Fidget[2];
    // Free-arm spontaneous repositioning: x shoulder flexion (+ forward), y abduction (>= 0, away from the
    // body), z elbow flexion, degrees.
    private Fidget _freeArm;
    private readonly AnkleTest[] _ankle = new AnkleTest[2];

    // ── Public API ──────────────────────────────────────────

    public void SetCondition(PatientCondition value)
    {
        condition = value;
        if (value == _activeCondition && _current != null) return;
        _activeCondition = value;
        _activeSeverity = Severity;
        RebuildTarget();
        StartBlend();
        Debug.Log($"[VirtualPatient] Condition → {condition} ({PatientSeverity.Label(condition, Severity)})");
        ConditionChanged?.Invoke(condition);
        SeverityChanged?.Invoke(Severity);
    }

    /// <summary>Sets the grade (kept per patient, clamped to the current condition's scale)
    /// and crossfades to it like a condition change.</summary>
    public void SetSeverity(int level)
    {
        severity = level;
        int clamped = Severity;
        if (clamped == _activeSeverity && _current != null) return;
        _activeSeverity = clamped;
        RebuildTarget();
        StartBlend();
        Debug.Log($"[VirtualPatient] Severity → {PatientSeverity.Label(condition, clamped)}");
        SeverityChanged?.Invoke(clamped);
    }

    /// <summary>The condition's base profile (Inspector-tunable, at its reference grade).</summary>
    public PatientConditionProfile ProfileFor(PatientCondition c)
    {
        switch (c)
        {
            case PatientCondition.Spasticity: return spasticity;
            case PatientCondition.Rigidity: return rigidity;
            default: return healthy;
        }
    }

    /// <summary>Achilles tendon tap on the patient's <paramref name="side"/>.</summary>
    public void TriggerAnkleReflex(SplatArmAvatarFollower.ArmSide side) =>
        StartAnkleTest(side, AnkleTestKind.Reflex);

    /// <summary>Brisk passive dorsiflexion held for <see cref="clonusHoldSeconds"/>, then released.</summary>
    public void TriggerAnkleClonus(SplatArmAvatarFollower.ArmSide side) =>
        StartAnkleTest(side, AnkleTestKind.Clonus);

    // ── Lifecycle ───────────────────────────────────────────

    private void Awake()
    {
        _follower = GetComponent<SplatArmAvatarFollower>();
        _rng = randomSeed != 0 ? new System.Random(randomSeed) : new System.Random();
        for (int i = 0; i < 2; i++) _tremorPhase[i] = (float)_rng.NextDouble() * Mathf.PI * 2f;
    }

    private void OnEnable()
    {
        if (_follower == null) return;
        _follower.Refitting += OnRefitting;
        _follower.TrunkPosing += OnTrunkPosing;
        _follower.ArmSolved += OnArmSolved;
    }

    private void OnDisable()
    {
        if (_follower != null)
        {
            _follower.Refitting -= OnRefitting;
            _follower.TrunkPosing -= OnTrunkPosing;
            _follower.ArmSolved -= OnArmSolved;
        }
        // Leave the avatar exactly as the follower posed it.
        if (_captured) RestoreAll();
        _face?.ResetAll();
    }

    private void OnValidate()
    {
        // Condition or severity picked in the Inspector during Play; profile edits show live.
        if (!Application.isPlaying || _current == null) return;
        if (condition != _activeCondition) SetCondition(condition);
        else if (Severity != _activeSeverity) SetSeverity(severity);
        else RebuildTarget();
    }

    private void OnRefitting()
    {
        if (_captured) RestoreAll();
        _captured = false;
    }

    // ── Follower hooks ──────────────────────────────────────

    private void OnTrunkPosing()
    {
        if (!_captured && !Capture()) return;

        Simulate(Mathf.Min(Time.deltaTime, 0.1f));

        Transform root = transform;
        Vector3 right = root.right, up = root.up, forward = root.forward;
        PatientConditionProfile p = _current;
        float amp = p.movementAmplitude;

        _waist.Restore();
        if (_waist.t != null) _waist.t.localPosition = _waistRestPosition;
        _spine01.Restore();
        _spine02.Restore();
        for (int i = 0; i < 2; i++) _clavicle[i].Restore();

        // The follower aims the tracked upper arm at the hinge after this; keeping its world
        // rotation through the trunk change keeps the avatar's upper arm on the splat's.
        Transform trackedUpperArm = _follower.UpperArmBone;
        Quaternion trackedUpperArmRotation = trackedUpperArm.rotation;

        Vector3 shoulderRest = trackedUpperArm.position;

        float inhale = 0.5f - 0.5f * Mathf.Cos(_breathPhase);
        float flex = p.stoop * trunkFlexDeg;
        float swayPitch = 0.6f * amp * Noise(11f, 0.13f);

        Rotate(_spine01.t, Quaternion.AngleAxis(0.45f * flex + swayPitch - 0.3f * inhale, right));
        Rotate(_spine02.t, Quaternion.AngleAxis(0.55f * flex - 0.7f * inhale, right));
        for (int i = 0; i < 2; i++)
        {
            Transform clavicle = _clavicle[i].t;
            Transform shoulder = _upperArm[i].t;
            if (clavicle == null || shoulder == null) continue;
            Vector3 dir = shoulder.position - clavicle.position;
            Rotate(clavicle, Quaternion.AngleAxis(p.stoop * shoulderRoundDeg, Vector3.Cross(dir, forward).normalized) *
                             Quaternion.AngleAxis(0.8f * inhale, Vector3.Cross(dir, up).normalized));
        }

        // Both robots are static: the leg trainer holds the hips, the arm trainer the shoulder.
        // Leaning the lower trunk back by the angle the upper curve moved the tracked shoulder
        // brings the shoulder home, so the stoop reads as a seated slump (posterior pelvic tilt
        // + kyphosis) and the follower doesn't have to slide the body (and legs) to reach the hinge.
        if (_waist.t != null)
        {
            Vector3 pivot = _waist.t.position;
            float lean = Vector3.SignedAngle(Vector3.ProjectOnPlane(trackedUpperArm.position - pivot, right),
                Vector3.ProjectOnPlane(shoulderRest - pivot, right), right);
            Rotate(_waist.t, Quaternion.AngleAxis(lean, right));
            // The curve also shortens the waist-shoulder chord (~9 mm at full stoop); the waist
            // joint takes it up so the legs don't drop by that much.
            _waist.t.position += shoulderRest - trackedUpperArm.position;
        }

        trackedUpperArm.rotation = trackedUpperArmRotation;
    }

    private void OnArmSolved()
    {
        if (!_captured) return;
        Transform root = transform;
        Vector3 right = root.right, up = root.up, forward = root.forward;
        PatientConditionProfile p = _current;
        float amp = p.movementAmplitude;
        int affected = AffectedSide == SplatArmAvatarFollower.ArmSide.Left ? Left : Right;
        int tracked = _follower.trackedArm == SplatArmAvatarFollower.ArmSide.Left ? Left : Right;

        // ── Head: attention + micro-movement, on a stooped neck ──
        float yaw = _headAngles.x + 1.2f * amp * Noise(31f, 0.21f);
        float nod = _nodTime >= 0f ? 6f * amp * Mathf.Sin(Mathf.PI * _nodTime / NodDuration) : 0f;
        float pitch = _headAngles.y + nod + 0.8f * amp * Noise(37f, 0.17f);
        float roll = 1.0f * amp * Noise(41f, 0.11f);
        PoseNeckBone(ref _neck01, 0.3f, yaw, pitch + 0.5f * neckFlexDeg * p.stoop, roll, right, up, forward);
        PoseNeckBone(ref _neck02, 0.3f, yaw, pitch + 0.5f * neckFlexDeg * p.stoop, roll, right, up, forward);
        PoseNeckBone(ref _head, 0.4f, yaw, pitch - headLiftDeg * p.stoop, roll, right, up, forward);

        // ── Jaw (parted lips) and eyes ──
        if (_jaw.t != null)
        {
            _jaw.Restore();
            float open = p.lipsParted * (1f - 0.5f * _smile) * PatientFaceRig.LipsPartedJawShare;
            Rotate(_jaw.t, Quaternion.AngleAxis(open * JawOpenDegrees, _jaw.t.parent.TransformDirection(_jawAxisInParent)));
        }
        if (_head.t != null && _eye[0].t != null)
        {
            Vector3 eyeUp = _head.t.TransformDirection(_eyeUpInHead);
            Vector3 eyeRight = _head.t.TransformDirection(_eyeRightInHead);
            for (int i = 0; i < 2; i++)
            {
                _eye[i].Restore();
                Rotate(_eye[i].t, Quaternion.AngleAxis(_eyeYaw[i], eyeUp) * Quaternion.AngleAxis(_eyeAngles.y, eyeRight));
            }
            // The Look* blendshapes are lid-follow shapes (the eyeballs are bones) shared by both eyes:
            // they follow the mean yaw, so they never fight the per-eye INO rotation.
            _face?.SetGaze(0.5f * (_eyeYaw[Left] + _eyeYaw[Right]), _eyeAngles.y);
        }

        // ── Free arm: forward and flexed with stoop, flexor tone if it is the affected one ──
        int free = 1 - tracked;
        _upperArm[free].Restore();
        _forearm[free].Restore();
        if (_upperArm[free].t != null && _forearm[free].t != null)
        {
            Vector3 armDir = _forearm[free].t.position - _upperArm[free].t.position;
            Vector3 motion = FreeArmMotion(p, free == affected);   // shoulder flex, abduction, elbow (deg)
            Vector3 outward = free == Right ? right : -right;
            Rotate(_upperArm[free].t, Quaternion.AngleAxis(freeArmFlexDeg * 0.6f * p.stoop + motion.x,
                Vector3.Cross(armDir, forward).normalized));
            if (motion.y != 0f)
                Rotate(_upperArm[free].t, Quaternion.AngleAxis(motion.y, Vector3.Cross(armDir, outward).normalized));
            if (_handAxesValid)
            {
                float elbow = freeArmFlexDeg * p.stoop + (free == affected ? p.spasticElbowFlexDeg : 0f)
                              + _handFidget[free].value.z;
                elbow = Mathf.Max(0f, elbow + motion.z);   // never past full extension
                Vector3 axis = _forearm[free].t.rotation * _elbowFlexAxis[free];
                Rotate(_forearm[free].t, Quaternion.AngleAxis(elbow, axis));
            }
        }

        // ── Hands: fidgets, held wrist flexion/pronation, pill-rolling rest tremor ──
        for (int i = 0; i < 2; i++)
        {
            Bone hand = _hand[i];
            hand.Restore();
            if (hand.t == null || !_handAxesValid) continue;
            bool isAffected = i == affected;
            float pronationSign = i == Right ? 1f : -1f;

            // Rest tremor fades while the hand is moving on its own.
            float handSpeed = _handFidget[i].velocity.magnitude;
            float tremor = p.restTremorDeg * (isAffected ? 1f : p.tremorOtherSide)
                           * (0.7f + 0.3f * Noise(53f + i * 7f, 0.25f))
                           * Mathf.Clamp01(1f - handSpeed / 25f)
                           * _tremorEnv[i];   // episodes: present only part of the time (tremorDutyCycle)
            float flexDeg = _handFidget[i].value.x + (isAffected ? p.spasticWristFlexDeg : 0f)
                            + 0.4f * tremor * Mathf.Cos(_tremorPhase[i]);
            float pronDeg = _handFidget[i].value.y + pronationSign * (isAffected ? p.spasticPronationDeg : 0f)
                            + tremor * Mathf.Sin(_tremorPhase[i]);
            if (i == free)   // ataxic kinetic tremor of the free hand follows its arm (zero unless moving)
            {
                flexDeg += 0.8f * _ataxiaWrist;
                pronDeg += 0.6f * _ataxiaWrist;
            }

            Quaternion r = hand.t.rotation;
            hand.t.rotation = Quaternion.AngleAxis(pronDeg, r * _handDistal[i]) *
                              Quaternion.AngleAxis(flexDeg, r * _handFlexAxis[i]) * r;

            // Fingers: a relaxed curl, flexor tone toward a fist, and the thumb rolling against
            // the index finger with the tremor (pill-rolling). They flex about the wrist's axis,
            // which in the palms-down bind runs across the knuckles too.
            Vector3 flexAxis = hand.t.rotation * _handFlexAxis[i];
            float fist = isAffected ? p.spasticFistCurl : 0f;
            float rub = 0.6f * tremor * Mathf.Sin(_tremorPhase[i] + 1.2f);
            for (int f = 0; f < 5; f++)
            {
                Vector3 curl = f == 0 ? Vector3.Lerp(RelaxedThumb, FistThumb, fist) : Vector3.Lerp(RelaxedCurl, FistCurl, fist);
                float extra = f == 0 ? -rub : f == 1 ? rub : 0f;
                for (int j = 0; j < 3; j++)
                {
                    Bone b = _fingers[i][f * 3 + j];
                    b.Restore();
                    if (b.t != null) Rotate(b.t, Quaternion.AngleAxis(curl[j] + (j < 2 ? extra : 0f), flexAxis));
                }
            }
        }

        // ── Legs: foot posture, fidgets, ankle tests ──
        for (int i = 0; i < 2; i++)
        {
            _thigh[i].Restore();
            _foot[i].Restore();
            // The leg robot drives the legs (LegAvatarFollower runs after this and would overwrite them anyway).
            if (!animateLegs || LegAvatarFollower.IsDriving) continue;
            bool isAffected = i == affected;
            Fidget f = _footFidget[i];
            if (_thigh[i].t != null)
                Rotate(_thigh[i].t, Quaternion.AngleAxis(f.value.z, up));
            if (_foot[i].t == null) continue;

            float plantarflex = f.value.x + (isAffected ? p.equinusDeg : 0f) + AnkleTestAngle(i);
            float inversion = f.value.y + (isAffected ? p.inversionDeg : 0f);
            float inversionSign = i == Right ? -1f : 1f;   // sole turns toward the midline
            Rotate(_foot[i].t, Quaternion.AngleAxis(inversionSign * inversion, forward) *
                               Quaternion.AngleAxis(plantarflex, right));
        }

        // ── Face ──
        if (_face != null)
        {
            _face.Set(PatientFaceRig.Channel.Blink, BlinkWeight());
            _face.Set(PatientFaceRig.Channel.Smile, _smile);
            _face.Set(PatientFaceRig.Channel.BrowRaise, 0.35f * _smile);
            _face.Set(PatientFaceRig.Channel.LipsParted, p.lipsParted * (1f - 0.5f * _smile));
            _face.Set(PatientFaceRig.Channel.EyeWide, p.stare);
        }
    }

    // ── Simulation ──────────────────────────────────────────

    private void Simulate(float dt)
    {
        if (_current == null) StartBlend();
        if (_blend < 1f) _blend = transitionTime > 0f ? Mathf.Min(1f, _blend + dt / transitionTime) : 1f;
        // Re-applied every frame; OnValidate rebuilds _target so Inspector edits show live.
        _current.SetBlend(_blendFrom, _target, Mathf.SmoothStep(0f, 1f, _blend));
        PatientConditionProfile p = _current;

        _time += dt;
        _noiseTime += dt * HealthyMovementTime / p.movementSmoothTime;
        _breathPhase += dt * p.breathsPerMinute / 60f * Mathf.PI * 2f;
        for (int i = 0; i < 2; i++)
            _tremorPhase[i] += dt * Mathf.PI * 2f * (p.restTremorHz + 0.3f * Noise(61f + i * 5f, 0.4f));
        if (p.restTremorDeg > 0.01f)
            for (int i = 0; i < 2; i++) UpdateTremorEpisode(i, dt, p.tremorDutyCycle);
        else
            for (int i = 0; i < 2; i++) _tremorEnv[i] = Mathf.MoveTowards(_tremorEnv[i], 0f, dt / 0.75f);
        _ataxiaGate = Mathf.MoveTowards(_ataxiaGate, msAtaxia ? 1f : 0f, dt / 1.5f);

        // Blinks
        if (_blinkTime >= 0f)
        {
            _blinkTime += dt;
            if (_blinkTime > 0.3f)
            {
                _blinkTime = _doubleBlink ? 0f : -1f;
                _doubleBlink = false;
            }
        }
        else if (_time >= _nextBlink)
        {
            _blinkTime = 0f;
            _doubleBlink = Random01() < 0.1f * p.movementAmplitude;
            _nextBlink = _time + RandomInterval(60f / Mathf.Max(0.1f, p.blinksPerMinute), 1f);
        }

        // Smiles: onset and offset slow down with bradykinesia.
        if (_time >= _nextSmile)
        {
            _smileUntil = _time + Mathf.Lerp(1.2f, 3f, Random01());
            _nextSmile = _time + RandomInterval(60f / Mathf.Max(0.05f, p.smilesPerMinute), 3f);
        }
        float smileTarget = _time < _smileUntil ? p.smileAmplitude : 0f;
        _smile = Mathf.SmoothDamp(_smile, smileTarget, ref _smileVelocity, 0.15f + 0.5f * p.movementSmoothTime, Mathf.Infinity, dt);

        // Head: glance at the examiner or around the room.
        if (_time >= _nextGlance)
        {
            _attendExaminer = Random01() < p.lookAtExaminer;
            // A small acknowledging nod on meeting the examiner's eyes; rare and small when hypokinetic.
            if (_attendExaminer && Random01() < 0.4f * p.movementAmplitude) _nodTime = 0f;
            float reach = Mathf.Max(0.3f, p.movementAmplitude);
            _glance = new Vector2(Mathf.Lerp(-35f, 35f, Random01()) * reach, Mathf.Lerp(-10f, 15f, Random01()) * reach);
            _nextGlance = _time + RandomInterval(60f / Mathf.Max(0.1f, p.glancesPerMinute), 1f);
        }
        Vector2 headTarget = _glance;
        if (_attendExaminer && TryExaminerAngles(out Vector2 examinerAngles)) headTarget = examinerAngles;
        _headAngles = Vector2.SmoothDamp(_headAngles, headTarget, ref _headVelocity, 0.7f * p.movementSmoothTime,
            Mathf.Infinity, dt);
        if (_nodTime >= 0f)
        {
            _nodTime += dt;
            if (_nodTime > NodDuration) _nodTime = -1f;
        }

        // Eyes lead the head: they jump to the target and the head catches up, so the eyes carry
        // whatever the head hasn't turned yet (and, stooped, look up from under the brow).
        // Hypokinetic gaze moves less and slower; microsaccades keep a healthy fixation alive.
        if (_time >= _nextMicroSaccade)
        {
            _microSaccade = new Vector2(RandomSigned(), RandomSigned()) * 0.8f * p.movementAmplitude;
            _nextMicroSaccade = _time + RandomInterval(0.9f / Mathf.Max(0.2f, p.movementAmplitude), 0.3f);
        }
        float stoopPitch = (0.3f * neckFlexDeg - 0.4f * headLiftDeg) * p.stoop;   // see the neck posing
        float gazeGain = Mathf.Lerp(0.5f, 1f, Mathf.Clamp01(p.movementAmplitude));
        var eyeTarget = new Vector2(
            Mathf.Clamp((headTarget.x - _headAngles.x) * gazeGain, -EyeYawLimit, EyeYawLimit),
            Mathf.Clamp((headTarget.y - _headAngles.y - stoopPitch) * gazeGain, -EyePitchLimit, EyePitchLimit));
        _eyeAngles = Vector2.SmoothDamp(_eyeAngles, eyeTarget + _microSaccade, ref _eyeVelocity,
            0.03f + 0.08f * p.movementSmoothTime, Mathf.Infinity, dt);
        UpdateIno(dt, p, eyeTarget.x + _microSaccade.x, eyeTarget.x, 0.03f + 0.08f * p.movementSmoothTime);

        // Fidgets: hands (wrist flex, pronation, elbow) and feet (ankle pitch, inversion, knee sway).
        int affected = AffectedSide == SplatArmAvatarFollower.ArmSide.Left ? Left : Right;
        for (int i = 0; i < 2; i++)
        {
            float scale = p.movementAmplitude * (i == affected ? p.affectedFidget : 1f);
            UpdateFidget(ref _handFidget[i], dt, p, scale, new Vector3(8f, 6f, 4f));
            if (animateLegs) UpdateFidget(ref _footFidget[i], dt, p, scale, new Vector3(6f, 3f, 2.5f));
            if (_ankle[i].kind != AnkleTestKind.None) _ankle[i].time += dt;
        }
        int freeSide = _follower.trackedArm == SplatArmAvatarFollower.ArmSide.Left ? Right : Left;
        UpdateFreeArm(dt, p, freeSide == affected);
    }

    /// <summary>Left INO on top of the shared eye follower (see <see cref="PatientIno"/>). The left eye is
    /// the patient's left; yaw + = the patient's right. Both eyes equal the shared yaw when the effect is 0.</summary>
    private void UpdateIno(float dt, PatientConditionProfile p, float target, float macroTarget, float baseSmooth)
    {
        _inoGate = Mathf.MoveTowards(_inoGate, msIno ? 1f : 0f, dt / 1.5f);
        float a = _inoGate * p.inoAmount;
        float shared = _eyeAngles.x;

        // A large rightward jump of the gaze target is a saccade: it starts a short nystagmus burst.
        float jump = macroTarget - _eyeTargetPrev;
        _eyeTargetPrev = macroTarget;
        _saccadeTime += dt;
        if (a > 0.01f && jump > PatientIno.OnsetDeg && PatientIno.Eccentricity(macroTarget) > 0.3f)
        {
            _saccadeTime = 0f;
            _nystagmusBeats = 3 + (int)(Random01() * 4f);   // 3-6 beats
            _nystagmusDeg = Mathf.Lerp(1f, 3f, Random01());
        }

        _inoYaw = Mathf.SmoothDamp(_inoYaw, PatientIno.LeftEyeTarget(target, a), ref _inoVelocity,
            PatientIno.LeftEyeSmoothTime(baseSmooth, target, a), Mathf.Infinity, dt);
        _eyeYaw[Left] = Mathf.Lerp(shared, _inoYaw, Mathf.Clamp01(a));
        _eyeYaw[Right] = shared + (a > 0.01f
            ? a * PatientIno.Eccentricity(macroTarget) * PatientIno.NystagmusOffset(_saccadeTime, _nystagmusBeats, _nystagmusDeg)
            : 0f);
    }

    /// <summary>Rest-tremor episodes: fades in and out over ~0.75 s, on for 2.5-6 s, off long enough that the
    /// long-run on-fraction equals <paramref name="duty"/>.</summary>
    private void UpdateTremorEpisode(int i, float dt, float duty)
    {
        if (duty >= 0.98f) _tremorOn[i] = true;
        else if (duty <= 0.02f) _tremorOn[i] = false;
        else if (_time >= _tremorFlip[i])
        {
            _tremorOn[i] = !_tremorOn[i];
            float on = Mathf.Lerp(2.5f, 6f, Random01());
            _tremorFlip[i] = _time + (_tremorOn[i] ? on : on * (1f - duty) / duty * Mathf.Lerp(0.5f, 1.5f, Random01()));
        }
        _tremorEnv[i] = Mathf.MoveTowards(_tremorEnv[i], _tremorOn[i] ? 1f : 0f, dt / 0.75f);
    }

    /// <summary>Peak free-arm excursion scale: swing degrees x hypokinesia, reduced if this arm is the affected one.</summary>
    private static float FreeArmScale(PatientConditionProfile p, bool isAffected) =>
        p.freeArmSwingDeg * p.movementAmplitude * (isAffected ? p.affectedFidget : 1f);

    /// <summary>Strength (0-1) of the MS ataxia of the free arm: profile amount x smoothed toggle.</summary>
    private float AtaxiaAmount(PatientConditionProfile p) => p.ataxiaAmount * _ataxiaGate;

    /// <summary>Free-arm repositioning timer and settle; seated, so only a few degrees and slower
    /// with bradykinesia. With ataxia the moves are larger and slower, about half show dysmetria
    /// (overshoot or undershoot, then a corrective sub-move), 30% are decomposed (shoulder first, a short
    /// pause, then the elbow), and a kinetic tremor envelope grows toward the end of each sub-move.</summary>
    private void UpdateFreeArm(float dt, PatientConditionProfile p, bool isAffected)
    {
        float a = AtaxiaAmount(p);
        if (_time >= _freeArm.next)
        {
            float s = FreeArmScale(p, isAffected) * (1f + 0.5f * a);
            // A third of the moves settle back to rest; extension is smaller than flexion, abduction only
            // goes outward (the hand hangs beside the hip), the elbow rarely extends past rest.
            Vector3 intended = Random01() < 0.35f
                ? Vector3.zero
                : new Vector3(Mathf.Lerp(-0.5f, 1f, Random01()), 0.6f * Random01(), 1.6f * Mathf.Lerp(-0.3f, 1f, Random01())) * s;
            _freeArm.target = intended;
            _ataxiaStage = 0;
            _ataxiaPauseUntil = -1f;
            if (a > 0.01f)
            {
                Vector3 delta = intended - _freeArm.value;
                if (delta.magnitude > 1f)
                {
                    float r = Random01();
                    if (r < 0.5f)
                    {
                        // Dysmetria: go past (70%) or stop short of the target, then correct.
                        float k = (Random01() < 0.7f ? 0.3f : -0.25f) * a;
                        _freeArm.target = _freeArm.value + delta * (1f + k);
                        _ataxiaNext = intended;
                        _ataxiaStage = 2;
                    }
                    else if (r < 0.8f)
                    {
                        // Decomposition: shoulder first, elbow after a short pause.
                        _freeArm.target = _freeArm.value + new Vector3(delta.x, delta.y, 0f);
                        _ataxiaNext = intended;
                        _ataxiaStage = 1;
                    }
                }
            }
            _freeArmMoveSize = (_freeArm.target - _freeArm.value).magnitude;
            _freeArm.next = _time + RandomInterval(60f / Mathf.Max(0.05f, p.freeArmMovesPerMinute), 3f);
        }
        _freeArm.value = Vector3.SmoothDamp(_freeArm.value, _freeArm.target, ref _freeArm.velocity,
            2f * p.movementSmoothTime * (1f + 0.35f * a), Mathf.Infinity, dt);

        float remaining = (_freeArm.target - _freeArm.value).magnitude;
        bool moving = _freeArmMoveSize > 0.5f && remaining > 0.12f * _freeArmMoveSize;

        // Second stage: after arriving at the first target and pausing 100-200 ms (decomposition) or
        // 50-150 ms (dysmetria), head for the intended target.
        if (_ataxiaStage != 0 && !moving)
        {
            if (_ataxiaPauseUntil < 0f)
                _ataxiaPauseUntil = _time + (_ataxiaStage == 1 ? Mathf.Lerp(0.1f, 0.2f, Random01()) : Mathf.Lerp(0.05f, 0.15f, Random01()));
            else if (_time >= _ataxiaPauseUntil)
            {
                _freeArm.target = _ataxiaNext;
                _freeArmMoveSize = (_freeArm.target - _freeArm.value).magnitude;
                _ataxiaStage = 0;
                _ataxiaPauseUntil = -1f;
            }
        }

        // Kinetic tremor: nothing at rest, grows (quadratically) toward the end of each sub-move and
        // lingers ~1 s after arrival. 4 Hz with a slow wander.
        if (a > 0.001f)
        {
            float progress = Mathf.Clamp01(1f - remaining / Mathf.Max(0.01f, _freeArmMoveSize));
            float raw = moving ? progress * progress : 0f;
            _ataxiaEnv = Mathf.Max(raw, _ataxiaEnv - dt);
            _ataxiaPhase += dt * Mathf.PI * 2f * (4f + 0.5f * Noise(91f, 0.3f));
        }
        else
        {
            _ataxiaEnv = 0f;
        }
    }

    /// <summary>Single place the free-arm motion is computed: (shoulder flexion, shoulder abduction, elbow
    /// flexion) offsets in degrees from the posed rest, plus the ataxic kinetic tremor (peak 1.5 degrees
    /// of elbow, ~1 of shoulder and wrist for mild MS). No tremor at rest, no titubation.</summary>
    private Vector3 FreeArmMotion(PatientConditionProfile p, bool isAffected)
    {
        float sway = 0.2f * FreeArmScale(p, isAffected);   // subtle continuous sway, <= 1 deg healthy
        Vector3 m = _freeArm.value;
        m.x += sway * Noise(81f, 0.2f);
        m.y = Mathf.Max(0f, m.y + sway * Noise(83f, 0.17f));
        m.z += 1.5f * sway * Noise(87f, 0.15f);
        float a = AtaxiaAmount(p);
        float tremor = a * _ataxiaEnv * 1.5f;
        if (tremor > 0f)
        {
            m.x += 0.7f * tremor * Mathf.Sin(_ataxiaPhase + 0.9f);
            m.y = Mathf.Max(0f, m.y + 0.5f * tremor * Mathf.Sin(_ataxiaPhase + 1.9f));
            m.z += tremor * Mathf.Sin(_ataxiaPhase);
        }
        _ataxiaWrist = tremor * Mathf.Sin(_ataxiaPhase + 0.4f);
        return m;
    }


    private void UpdateFidget(ref Fidget f, float dt, PatientConditionProfile p, float scale, Vector3 range)
    {
        if (_time >= f.next)
        {
            // Half of the repositionings settle back to neutral.
            f.target = Random01() < 0.5f
                ? Vector3.zero
                : Vector3.Scale(range, new Vector3(RandomSigned(), RandomSigned(), RandomSigned())) * scale;
            f.next = _time + RandomInterval(60f / Mathf.Max(0.05f, p.fidgetsPerMinute), 2f);
        }
        f.value = Vector3.SmoothDamp(f.value, f.target, ref f.velocity, 1.5f * p.movementSmoothTime, Mathf.Infinity, dt);
    }

    /// <summary>Rebuilds <see cref="_target"/>: the condition's base profile adjusted to the
    /// current severity grade.</summary>
    private void RebuildTarget()
    {
        _target = ApplySeverity(ProfileFor(condition).Clone(), condition, Severity);
    }

    /// <summary>Adjusts a base profile (authored at the reference grade) to <paramref name="level"/>
    /// from the per-grade tables; healthy ignores severity.</summary>
    public static PatientConditionProfile ApplySeverity(PatientConditionProfile p, PatientCondition c, int level) =>
        PatientSeverityTable.Apply(p, c, level);

    private void StartBlend()
    {
        _activeCondition = condition;
        _activeSeverity = Severity;
        if (_target == null) RebuildTarget();
        _blendFrom = _current != null ? _current.Clone() : _target.Clone();
        if (_current == null) _current = _blendFrom.Clone();
        _blend = 0f;
        // Let the new rates take effect now rather than after the old, slower schedule.
        _nextBlink = Mathf.Min(_nextBlink, _time + 2f);
        _nextSmile = Mathf.Min(_nextSmile, _time + 4f);
        _nextGlance = Mathf.Min(_nextGlance, _time + 1f);
    }

    private void StartAnkleTest(SplatArmAvatarFollower.ArmSide side, AnkleTestKind kind)
    {
        if (!animateLegs || LegAvatarFollower.IsDriving)
        {
            Debug.LogWarning($"[VirtualPatient] {kind} test ignored: " +
                             (LegAvatarFollower.IsDriving ? "the legs follow the leg robot." : "Animate Legs is off (static leg trainer)."));
            return;
        }
        if (_current == null) StartBlend();
        int i = side == SplatArmAvatarFollower.ArmSide.Left ? Left : Right;
        // The unaffected side always answers like a healthy patient.
        PatientConditionProfile p = side == AffectedSide ? (_target ?? ProfileFor(condition)) : healthy;
        _ankle[i] = new AnkleTest
        {
            kind = kind,
            time = 0f,
            reflexDeg = p.reflexDeg,
            riseTime = p.reflexRiseTime,
            afterBeats = p.reflexAfterBeats,
            clonusBeats = p.clonusBeats,
            clonusHz = p.clonusHz,
            clonusDeg = p.clonusDeg,
        };
        Debug.Log($"[VirtualPatient] {kind} test, {side} ankle ({condition})");
    }

    /// <summary>Plantarflexion (degrees, + = toes down) the running ankle test adds.</summary>
    private float AnkleTestAngle(int i)
    {
        ref AnkleTest a = ref _ankle[i];
        float t = a.time;
        switch (a.kind)
        {
            case AnkleTestKind.Reflex:
            {
                float s = t - ReflexLatency;
                float beat = 1f / a.clonusHz;
                if (s > 1.2f + a.afterBeats * beat) { a.kind = AnkleTestKind.None; return 0f; }
                float angle = 0f;
                for (int k = 0; k <= a.afterBeats; k++)
                    angle += a.reflexDeg * Mathf.Pow(0.45f, k) * AlphaPulse(s - k * beat, a.riseTime);
                return angle;
            }
            case AnkleTestKind.Clonus:
            {
                float hold = clonusHoldSeconds;
                if (t > hold + ClonusReleaseTime) { a.kind = AnkleTestKind.None; return 0f; }
                float dorsiflex = t < hold
                    ? Mathf.SmoothStep(0f, 1f, t / ClonusRampTime)
                    : 1f - Mathf.SmoothStep(0f, 1f, (t - hold) / ClonusReleaseTime);
                float angle = -clonusDorsiflexDeg * dorsiflex;

                // Beats run against the held stretch and stop when it is released.
                float s = t - ClonusRampTime * 0.8f;
                if (a.clonusBeats != 0 && s > 0f && t < hold)
                {
                    float n = s * a.clonusHz;
                    float envelope = a.clonusBeats < 0 ? 1f : Mathf.Clamp01(1f - n / a.clonusBeats);
                    envelope *= 0.85f + 0.15f * Noise(71f + i, 0.8f);
                    angle += a.clonusDeg * envelope * (0.5f - 0.5f * Mathf.Cos(2f * Mathf.PI * n));
                }
                return angle;
            }
            default:
                return 0f;
        }
    }

    private float BlinkWeight()
    {
        if (_blinkTime < 0f) return 0f;
        // ~100 ms to close, ~200 ms to open.
        return _blinkTime < 0.1f ? _blinkTime / 0.1f : Mathf.Clamp01(1f - (_blinkTime - 0.1f) / 0.2f);
    }

    /// <summary>Head yaw (+ right) and pitch (+ down), in the body frame, that face the examiner.</summary>
    private bool TryExaminerAngles(out Vector2 angles)
    {
        angles = Vector2.zero;
        Transform target = examiner;
        if (target == null)
        {
            Camera main = Camera.main;
            if (main == null) return false;
            target = main.transform;
        }
        if (_head.t == null) return false;

        Transform root = transform;
        Vector3 d = target.position - _head.t.position;
        float x = Vector3.Dot(d, root.right), y = Vector3.Dot(d, root.up), z = Vector3.Dot(d, root.forward);
        float yaw = Mathf.Atan2(x, z) * Mathf.Rad2Deg;
        if (Mathf.Abs(yaw) > 100f) return false;   // behind the patient: no head turn reaches
        float pitch = -Mathf.Atan2(y, Mathf.Sqrt(x * x + z * z)) * Mathf.Rad2Deg;
        angles = new Vector2(Mathf.Clamp(yaw, -55f, 55f), Mathf.Clamp(pitch, -25f, 30f));
        return true;
    }

    // ── Setup ───────────────────────────────────────────────

    private bool Capture()
    {
        if (_follower == null || !_follower.IsFitted || _follower.UpperArmBone == null) return false;

        var bones = new System.Collections.Generic.Dictionary<string, Transform>();
        foreach (Transform t in GetComponentsInChildren<Transform>(true))
            if (!bones.ContainsKey(t.name)) bones.Add(t.name, t);
        Bone Find(string name)
        {
            bones.TryGetValue("CC_Base_" + name, out Transform t);
            return new Bone { t = t, rest = t != null ? t.localRotation : Quaternion.identity };
        }

        _waist = Find("Waist");
        if (_waist.t != null) _waistRestPosition = _waist.t.localPosition;
        _spine01 = Find("Spine01");
        _spine02 = Find("Spine02");
        _neck01 = Find("NeckTwist01");
        _neck02 = Find("NeckTwist02");
        _head = Find("Head");
        string[] sides = { "L", "R" };
        for (int i = 0; i < 2; i++)
        {
            _clavicle[i] = Find($"{sides[i]}_Clavicle");
            _upperArm[i] = Find($"{sides[i]}_Upperarm");
            _forearm[i] = Find($"{sides[i]}_Forearm");
            _hand[i] = Find($"{sides[i]}_Hand");
            _thigh[i] = Find($"{sides[i]}_Thigh");
            _foot[i] = Find($"{sides[i]}_Foot");
        }
        _jaw = Find("JawRoot");
        for (int i = 0; i < 2; i++)
        {
            _eye[i] = Find($"{sides[i]}_Eye");
            for (int f = 0; f < 5; f++)
                for (int j = 0; j < 3; j++)
                    _fingers[i][f * 3 + j] = Find($"{sides[i]}_{FingerNames[f]}{j + 1}");
        }
        // Captured with the head at rest, facing the root's forward.
        if (_jaw.t != null) _jawAxisInParent = _jaw.t.parent.InverseTransformDirection(transform.right);
        if (_head.t != null)
        {
            _eyeUpInHead = _head.t.InverseTransformDirection(transform.up);
            _eyeRightInHead = _head.t.InverseTransformDirection(transform.right);
        }
        _handAxesValid = CaptureLimbAxes();

        _face = new PatientFaceRig(transform);
        if (_current == null) StartBlend();
        _nextBlink = _time + RandomInterval(3f, 1f);
        _nextSmile = _time + RandomInterval(8f, 3f);
        _captured = true;
        int fingers = System.Array.FindAll(_fingers[Left], b => b.t != null).Length +
                      System.Array.FindAll(_fingers[Right], b => b.t != null).Length;
        Debug.Log($"[VirtualPatient] Ready ({condition}, affected side {AffectedSide}). " +
                  $"Rig: jaw={_jaw.t != null}, eyes={_eye[0].t != null && _eye[1].t != null}, {fingers}/30 finger bones. " +
                  $"Face: {_face.Describe()}" +
                  (_handAxesValid ? "" : ". No bind pose for the arms: wrist and free-elbow motion disabled."));
        return true;
    }

    /// <summary>
    /// Wrist and elbow axes in bone-local space, from the skinning bind pose (a palms-down
    /// T-pose facing the avatar root's +Z): distal = forearm → hand, palm = −root up, and the
    /// elbow flexes toward +Z. Bone-local axes don't depend on the live pose.
    /// </summary>
    private bool CaptureLimbAxes()
    {
        SkinnedMeshRenderer skin = null;
        foreach (SkinnedMeshRenderer r in GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            if (r.sharedMesh == null) continue;
            if (System.Array.IndexOf(r.bones, _hand[Left].t) >= 0 && System.Array.IndexOf(r.bones, _hand[Right].t) >= 0)
            {
                skin = r;
                break;
            }
        }
        if (skin == null) return false;

        Matrix4x4[] bindposes = skin.sharedMesh.bindposes;
        bool BindWorld(Transform bone, out Matrix4x4 m)
        {
            int index = bone != null ? System.Array.IndexOf(skin.bones, bone) : -1;
            m = index >= 0 && index < bindposes.Length
                ? skin.transform.localToWorldMatrix * bindposes[index].inverse
                : Matrix4x4.identity;
            return index >= 0 && index < bindposes.Length;
        }

        Vector3 palm = -transform.up, anterior = transform.forward;
        for (int i = 0; i < 2; i++)
        {
            if (!BindWorld(_forearm[i].t, out Matrix4x4 forearm) || !BindWorld(_hand[i].t, out Matrix4x4 hand))
                return false;
            Vector3 distal = ((Vector3)hand.GetColumn(3) - (Vector3)forearm.GetColumn(3)).normalized;
            Quaternion handBind = hand.rotation, forearmBind = forearm.rotation;
            _handDistal[i] = Quaternion.Inverse(handBind) * distal;
            // Rotating a vector a toward b is +angle about Cross(a, b).
            _handFlexAxis[i] = Quaternion.Inverse(handBind) * Vector3.Cross(distal, palm).normalized;
            _elbowFlexAxis[i] = Quaternion.Inverse(forearmBind) * Vector3.Cross(distal, anterior).normalized;
        }
        return true;
    }

    private void RestoreAll()
    {
        _waist.Restore(); _spine01.Restore(); _spine02.Restore();
        if (_waist.t != null) _waist.t.localPosition = _waistRestPosition;
        _neck01.Restore(); _neck02.Restore(); _head.Restore(); _jaw.Restore();
        for (int i = 0; i < 2; i++)
        {
            _clavicle[i].Restore();
            _hand[i].Restore();
            _thigh[i].Restore();
            _foot[i].Restore();
            _eye[i].Restore();
            foreach (Bone b in _fingers[i]) b.Restore();
        }
        // Tracked upper arm and forearm belong to the follower.
        int free = _follower != null && _follower.trackedArm == SplatArmAvatarFollower.ArmSide.Left ? Right : Left;
        _upperArm[free].Restore();
        _forearm[free].Restore();
    }

    // ── Helpers ─────────────────────────────────────────────

    private static void PoseNeckBone(ref Bone bone, float share, float yaw, float pitch, float roll,
        Vector3 right, Vector3 up, Vector3 forward)
    {
        bone.Restore();
        if (bone.t == null) return;
        // Pitch then yaw: the head nods about its own turned axis.
        Rotate(bone.t, Quaternion.AngleAxis(share * yaw, up) * Quaternion.AngleAxis(share * pitch, right) *
                       Quaternion.AngleAxis(share * roll, forward));
    }

    private static void Rotate(Transform bone, Quaternion worldDelta)
    {
        if (bone != null) bone.rotation = worldDelta * bone.rotation;
    }

    /// <summary>Peaks at 1 when <paramref name="s"/> = <paramref name="rise"/>, 0 for s ≤ 0.</summary>
    private static float AlphaPulse(float s, float rise) => s <= 0f ? 0f : s / rise * Mathf.Exp(1f - s / rise);

    /// <summary>Smooth noise in [-1, 1] on the bradykinesia-scaled clock.</summary>
    private float Noise(float seed, float hz) => Mathf.PerlinNoise(seed, _noiseTime * hz) * 2f - 1f;

    private float Random01() => (float)_rng.NextDouble();
    private float RandomSigned() => Random01() * 2f - 1f;

    /// <summary>Exponentially distributed wait with the given mean, never shorter than <paramref name="min"/>.</summary>
    private float RandomInterval(float mean, float min) =>
        min + Mathf.Max(0f, mean - min) * -Mathf.Log(Mathf.Max(1e-4f, 1f - Random01()));
}
