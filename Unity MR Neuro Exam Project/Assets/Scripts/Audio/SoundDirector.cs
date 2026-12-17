using System;
using System.Threading;
using UnityEngine;

/// <summary>
/// Owns the procedurally synthesized acoustic layer (patient physiology, room tone, robot-noise masker) and the
/// experimenter-facing <see cref="SoundCondition"/> switch. Self-bootstraps in Play mode and builds its audio
/// sources once a <see cref="SplatArmAvatarFollower"/> / <see cref="VirtualPatientBehaviour"/> exists (re-checked
/// every second, so a patient added at runtime is picked up).
///
/// <para><b>Audio path.</b> Every voice is a looping streaming <see cref="AudioClip"/> fed by a PCMReaderCallback
/// (generators in <see cref="ProceduralSounds"/>). Chosen over OnAudioFilterRead because the clip callback is the
/// <i>source signal</i> that the Meta XR Audio spatializer then processes; an OnAudioFilterRead filter needs a
/// playing clip anyway, and Unity runs the spatializer as the last effect of the voice (spatializePostEffects is
/// off), so both would work, but the clip path has no ordering ambiguity. Main-thread values reach the audio thread
/// through Volatile float fields only.</para>
///
/// <para><b>Levels.</b> Digital RMS = 10^((dBA - 70)/20), i.e. 70 dBA at 1 m is 0 dBFS. 3D sources have logarithmic
/// rolloff, minDistance 0.3 m, so at 1 m the source is 10.5 dB below its internal level; internal levels already add
/// that. Targets at 1 m: breath ~30 dBA, rustle burst ~34, room tone ~40 (two vents, at ~2.5 m), clock ~33,
/// masker idle ~42 (ducks +9 dB with robot motion). These are starting points to calibrate on device with an SPL
/// meter and fixed system volume; the group gain fields scale them.</para>
/// </summary>
[DefaultExecutionOrder(500)]
public class SoundDirector : MonoBehaviour
{
    public static SoundDirector Instance { get; private set; }

    [Header("Condition")]
    [SerializeField] private SoundCondition condition = SoundCondition.Ambient;
    public event Action<SoundCondition> ConditionChanged;

    public SoundCondition Condition
    {
        get => condition;
        set
        {
            if (value == condition) return;
            condition = value;
            Debug.Log($"[Sound] Condition -> {condition}" +
                      $" (patient={(PatientOn ? "on" : "off")}, room={(PatientOn ? "on" : "off")}, masker={(MaskerOn ? "on" : "off")})");
            ConditionChanged?.Invoke(condition);
        }
    }

    public bool PatientOn => condition != SoundCondition.Off;
    public bool MaskerOn => condition == SoundCondition.AmbientMasking;

    [Header("Group gains (linear multipliers on the calibrated levels)")]
    [Range(0f, 2f)] public float maskerGain = 1f;
    [Range(0f, 2f)] public float patientGain = 1f;
    [Range(0f, 2f)] public float roomGain = 1f;
    [Tooltip("Patient sounds are scaled by this at immersion level 0 (patient only).")]
    [Range(0f, 1f)] public float patientLevel0Scale = 0.8f;

    [Header("Masker")]
    [Tooltip("Masker idle RMS (digital). 0.04 = -28 dBFS = ~42 dBA by the 70 dBA = 0 dBFS convention.")]
    public float maskerIdleRms = 0.04f;
    [Range(0f, 15f)] public float maskerDuckMaxDb = 9f;
    public float duckAttackSec = 0.15f, duckReleaseSec = 0.6f;
    [Tooltip("Hinge speed (deg/s) below which the robot counts as still (hinge angle noise).")]
    public float robotDeadZoneDegPerSec = 4f;
    [Tooltip("Hinge speed (deg/s) that gives the full duck.")]
    public float robotFullDegPerSec = 40f;
    [Tooltip("Smoothing time constant of the hinge speed estimate.")]
    public float robotSpeedSmoothSec = 0.12f;

    [Header("Patient")]
    public float breathRms = 0.0316f;      // ~30 dBA at 1 m after 3D rolloff (internal +10.5 dB)
    public float rustleRms = 0.05f;        // ~34 dBA burst peak at 1 m
    [Tooltip("Hand fidget speed (deg/s) above which a rustle burst starts.")]
    public float rustleThreshold = 6f;
    [Tooltip("Hand fidget speed (deg/s) giving a full-scale rustle.")]
    public float rustleFullSpeed = 30f;
    [Tooltip("Nose position in the follower's local frame (x right, y up, z forward).")]
    public Vector3 noseOffset = new Vector3(0f, 0.02f, 0.10f);

    [Header("Room")]
    public float roomToneRms = 0.056f;     // per vent; ~40 dBA total at ~2.5 m
    public float clockRms = 0.05f;
    [Tooltip("Room source positions in the follower's local frame (x right, y up, z forward).")]
    public Vector3 ventAOffset = new Vector3(2.5f, 2.4f, -1.0f);
    public Vector3 ventBOffset = new Vector3(-2.5f, 2.4f, 2.0f);
    public Vector3 clockOffset = new Vector3(-3.0f, 1.8f, 1.0f);
    [Tooltip("Seconds for the room level to follow the immersion level.")]
    public float immersionRampSec = 1.5f;

    // read-outs for logging
    public float RobotSpeedDegPerSec => _robotSpeed;
    public float MaskerDuckDb => _duckDb;
    public float MaskerLevelRms => _maskerSent;
    public bool IsBuilt => _built;

    private SplatArmAvatarFollower _follower;
    private VirtualPatientBehaviour _patient;
    private TelemetrySplatAvatarController _telemetry;
    private ImmersiveModeController _immersive;
    private Transform _head;
    private bool _built;
    private float _nextDiscover;

    private sealed class Voice
    {
        public AudioSource src; public ProceduralSounds.Generator gen; public bool playing;
    }
    private Voice _masker, _breath, _rustle, _ventA, _ventB, _clock;
    private Transform _breathT, _rustleT, _ventAT, _ventBT, _clockT;
    private Transform _rustleBone;

    private float _fadePatient, _fadeRoom, _fadeMasker;
    private float _roomScale = 1f, _clockScale = 1f;
    private float _lastAngle, _robotSpeed, _duckDb, _maskerSent;
    private bool _haveAngle;
    private float _rustleCooldown;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void Bootstrap()
    {
        if (Instance != null) return;
        // The director idles (no AudioSources) until an avatar exists, so it is safe to create in any scene.
        var go = new GameObject("SoundDirector");
        DontDestroyOnLoad(go);
        go.AddComponent<SoundDirector>();
    }

    private void Awake()
    {
        if (Instance != null && Instance != this) { Destroy(this); return; }
        Instance = this;
    }

    private void OnDestroy()
    {
        if (Instance == this) Instance = null;
    }

    // ---- discovery / construction -------------------------------------------------------------------------------

    private void Discover()
    {
        if (_follower == null)
        {
            _patient = FindFirstObjectByType<VirtualPatientBehaviour>();
            _follower = _patient != null ? _patient.GetComponent<SplatArmAvatarFollower>()
                                         : FindFirstObjectByType<SplatArmAvatarFollower>();
            if (_follower == null) return;
            _built = false;
        }
        if (_patient == null) _patient = _follower.GetComponent<VirtualPatientBehaviour>()
                                         ?? FindFirstObjectByType<VirtualPatientBehaviour>();
        if (_telemetry == null) _telemetry = _follower.telemetryController != null
            ? _follower.telemetryController : TelemetrySplatAvatarController.Active;
        if (_immersive == null) _immersive = FindFirstObjectByType<ImmersiveModeController>();
        if (_head == null) _head = FindHead();
        if (!_built) Build();
    }

    private Transform FindHead()
    {
        foreach (var t in _follower.GetComponentsInChildren<Transform>(true))
            if (t.name == "CC_Base_Head") return t;
        if (_follower.transform.parent != null)
            foreach (var t in _follower.transform.parent.GetComponentsInChildren<Transform>(true))
                if (t.name == "CC_Base_Head") return t;
        return null;
    }

    private void Build()
    {
        int sr = AudioSettings.outputSampleRate > 0 ? AudioSettings.outputSampleRate : 48000;
        _masker = MakeVoice("Masker", new ProceduralSounds.Masker(sr), false, out _);
        _breath = MakeVoice("Breath", new ProceduralSounds.Breath(sr), true, out _breathT);
        _rustle = MakeVoice("Rustle", new ProceduralSounds.Rustle(sr), true, out _rustleT);
        _ventA = MakeVoice("VentA", new ProceduralSounds.RoomTone(sr, 101), true, out _ventAT, 1f, 15f);
        _ventB = MakeVoice("VentB", new ProceduralSounds.RoomTone(sr, 202), true, out _ventBT, 1f, 15f);
        _clock = MakeVoice("Clock", new ProceduralSounds.Clock(sr), true, out _clockT, 0.5f, 10f);
        PlaceRoom();
        _built = true;
        Debug.Log($"[Sound] Built 6 voices at {sr} Hz; head={(_head != null ? _head.name : "none (using follower root)")}");
    }

    private Voice MakeVoice(string name, ProceduralSounds.Generator gen, bool spatial, out Transform t,
                            float minDist = 0.3f, float maxDist = 8f)
    {
        var go = new GameObject("Snd_" + name);
        go.transform.SetParent(transform, false);
        t = go.transform;
        var src = go.AddComponent<AudioSource>();
        var g = gen;
        var clip = AudioClip.Create("proc_" + name, gen.SampleRate, gen.Channels, gen.SampleRate, true,
            data => g.Render(data));
        src.clip = clip;
        src.loop = true;
        src.playOnAwake = false;
        src.volume = 1f;
        src.dopplerLevel = 0f;
        src.spread = 0f;
        src.priority = 64;
        if (spatial)
        {
            src.spatialize = true;
            src.spatializePostEffects = false;
            src.spatialBlend = 1f;
            src.rolloffMode = AudioRolloffMode.Logarithmic;
            src.minDistance = minDist;
            src.maxDistance = maxDist;
        }
        else
        {
            src.spatialize = false;
            src.spatialBlend = 0f;
        }
        src.Play();
        return new Voice { src = src, gen = gen, playing = true };
    }

    private void PlaceRoom()
    {
        Transform r = _follower.transform;
        // Flatten the follower frame so offsets stay horizontal/vertical regardless of the root's tilt.
        Vector3 fwd = Vector3.ProjectOnPlane(r.forward, Vector3.up).normalized;
        if (fwd.sqrMagnitude < 0.5f) fwd = Vector3.forward;
        Vector3 right = Vector3.Cross(Vector3.up, fwd);
        Vector3 Pos(Vector3 o) => r.position + right * o.x + Vector3.up * o.y + fwd * o.z;
        _ventAT.position = Pos(ventAOffset);
        _ventBT.position = Pos(ventBOffset);
        _clockT.position = Pos(clockOffset);
    }

    // ---- per-frame ------------------------------------------------------------------------------------------------

    private void Update()
    {
        float dt = Time.unscaledDeltaTime;
        if (!_built || _follower == null || _head == null)
        {
            if (Time.unscaledTime >= _nextDiscover)
            {
                _nextDiscover = Time.unscaledTime + 1f;
                if (_follower == null && _built) { DestroyVoices(); }
                Discover();
            }
            if (!_built) return;
        }

        UpdateGroupFades(dt);
        UpdateRobotMotion(dt);
        UpdateMasker();
        UpdatePatient(dt);
        UpdateRoom();
    }

    private void DestroyVoices()
    {
        foreach (Transform c in transform) Destroy(c.gameObject);
        _built = false; _head = null; _telemetry = null; _patient = null;
    }

    private void UpdateGroupFades(float dt)
    {
        float k = 1f - Mathf.Exp(-dt / 0.4f);
        _fadePatient += ((PatientOn ? 1f : 0f) - _fadePatient) * k;
        _fadeRoom += ((PatientOn ? 1f : 0f) - _fadeRoom) * k;
        _fadeMasker += ((MaskerOn ? 1f : 0f) - _fadeMasker) * k;

        // Immersion: level 0 = 0, 1 = 50 %, 2 = 100 %. ImmersiveModeController only exposes the discrete level.
        float roomT = 1f, clockT = 1f;
        if (_immersive != null)
        {
            int lvl = _immersive.GetCurrentLevel();
            roomT = lvl <= 0 ? 0f : lvl == 1 ? 0.5f : 1f;
            clockT = lvl >= 2 ? 1f : 0f;
        }
        float kr = 1f - Mathf.Exp(-dt / Mathf.Max(0.05f, immersionRampSec * 0.5f));
        _roomScale += (roomT - _roomScale) * kr;
        _clockScale += (clockT - _clockScale) * kr;
    }

    // Robot motion = |d(hinge angle)/dt| of TelemetrySplatAvatarController.CurrentAngle (the smoothed angle that
    // drives the splat arm, whatever the source: vision EKF, BLE or simulation), low-passed.
    private void UpdateRobotMotion(float dt)
    {
        if (_telemetry == null) { _robotSpeed = 0f; return; }
        float a = _telemetry.CurrentAngle;
        if (!_haveAngle) { _lastAngle = a; _haveAngle = true; return; }
        if (dt > 1e-4f)
        {
            float v = Mathf.Abs(a - _lastAngle) / dt;
            if (v > 2000f) v = 0f; // calibration/teleport jump, not motion
            _robotSpeed += (v - _robotSpeed) * (1f - Mathf.Exp(-dt / Mathf.Max(0.01f, robotSpeedSmoothSec)));
        }
        _lastAngle = a;
    }

    private void UpdateMasker()
    {
        float norm = Mathf.Clamp01((_robotSpeed - robotDeadZoneDegPerSec) /
                                   Mathf.Max(1f, robotFullDegPerSec - robotDeadZoneDegPerSec));
        float target = norm * maskerDuckMaxDb;
        float tau = target > _duckDb ? duckAttackSec : duckReleaseSec;
        _duckDb += (target - _duckDb) * (1f - Mathf.Exp(-Time.unscaledDeltaTime / Mathf.Max(0.01f, tau)));
        _maskerSent = maskerIdleRms * maskerGain * _fadeMasker * Mathf.Pow(10f, _duckDb / 20f);
        Send(_masker, _maskerSent);
    }

    private void UpdatePatient(float dt)
    {
        float g = patientGain * _fadePatient;
        if (_immersive != null && _immersive.GetCurrentLevel() <= 0) g *= patientLevel0Scale;

        // Breathing: flow ~ d(inhale)/dphase = 0.5 sin(phase); exhale a little louder and darker.
        float flow = 0f, cutoff = 700f;
        if (_patient != null)
        {
            float s = Mathf.Sin(_patient.BreathPhase);
            flow = s > 0f ? s : -s * 1.15f;
            cutoff = s > 0f ? 600f + 900f * flow : 450f + 500f * flow;
            flow = 0.04f + 0.96f * flow;
        }
        var br = (ProceduralSounds.Breath)_breath.gen;
        Volatile.Write(ref br.Cutoff, cutoff);
        Send(_breath, breathRms * g * flow);

        // Rustle bursts from hand fidget speed.
        _rustleCooldown -= dt;
        var ru = (ProceduralSounds.Rustle)_rustle.gen;
        Send(_rustle, 1f); // audible whenever a burst is running; amplitude is per burst
        if (_patient != null && g > 0.001f && _rustleCooldown <= 0f)
        {
            float sl = _patient.HandFidgetSpeed(0), sr2 = _patient.HandFidgetSpeed(1);
            int side = sl >= sr2 ? 0 : 1;
            float speed = Mathf.Max(sl, sr2);
            if (speed > rustleThreshold)
            {
                float k = Mathf.Clamp01((speed - rustleThreshold) / Mathf.Max(1f, rustleFullSpeed - rustleThreshold));
                float dur = Mathf.Lerp(0.08f, 0.25f, k);
                _rustleBone = HandBone(side);
                Volatile.Write(ref ru.Amp, rustleRms * g * (0.3f + 0.7f * k));
                Volatile.Write(ref ru.Duration, dur);
                Interlocked.Increment(ref ru.Trigger);
                _rustleCooldown = dur + 0.05f;
            }
        }

        if (_head != null)
            _breathT.position = _head.position + _follower.transform.TransformVector(noseOffset);
        if (_rustleBone != null) _rustleT.position = _rustleBone.position;
        else if (_head != null) _rustleT.position = _head.position;
    }

    private Transform HandBone(int side)
    {
        // VirtualPatientBehaviour: 0 = Left, 1 = Right.
        bool tracked = (side == 1) == (_follower.trackedArm == SplatArmAvatarFollower.ArmSide.Right);
        return tracked ? _follower.handBone : _follower.otherHandBone;
    }

    private void UpdateRoom()
    {
        float g = roomGain * _fadeRoom * _roomScale;
        Send(_ventA, roomToneRms * g);
        Send(_ventB, roomToneRms * g);
        Send(_clock, clockRms * roomGain * _fadeRoom * _clockScale);
    }

    private static void Send(Voice v, float level)
    {
        switch (v.gen)
        {
            case ProceduralSounds.Masker m: Volatile.Write(ref m.Level, level); break;
            case ProceduralSounds.Breath b: Volatile.Write(ref b.Level, level); break;
            case ProceduralSounds.RoomTone r: Volatile.Write(ref r.Level, level); break;
            case ProceduralSounds.Clock c: Volatile.Write(ref c.Level, level); break;
            case ProceduralSounds.Rustle _: break; // amplitude carried by the trigger
        }
        // Park silent voices to save a voice slot; resume as soon as there is level.
        bool silent = level < 1e-4f && !(v.gen is ProceduralSounds.Rustle);
        if (silent && v.playing) { v.src.Pause(); v.playing = false; }
        else if (!silent && !v.playing) { v.src.UnPause(); v.playing = true; }
    }
}
