using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;
using Sample = VisionSweepSolver.Sample;

/// <summary>
/// "Sweep Calibrate" (vision ON, BLE tracking OFF).
/// Step 1 (vision only): hold one stop, press right-A; hold the other stop, press A. The two vision medians are
/// the joint's min/max and become the limb's range.
/// Step 2: sweep stop to stop exactly 3 times (counted from BLE, shown "sweep k/3"); it finishes by itself. BLE's
/// min and max over the sweeps are mapped linearly onto the vision min/max (direction from BLE/vision correlation)
/// (<see cref="VisionSweepSolver"/>, <see cref="VisionSweepCalibration"/>). Works for whichever limb is active.
/// BLE samples arrive in bursts (hundreds per second): the handler is O(1) per sample.
///
/// Right-A ownership: this component's own InputAction is enabled ONLY while a calibration runs (it lingers
/// until the button is released and one frame has passed, see <see cref="ClaimsRightPrimary"/>), and
/// AnchorPinController ignores A for that whole window, so neither side reacts to the other's presses.
/// Keyboard fallback in the Editor: N.
/// </summary>
[DefaultExecutionOrder(50)]   // after BleRangeCalibrator (0) so the saved sweep wins on startup
public class VisionSweepCalibrator : MonoBehaviour
{
    public enum Phase { Idle, WaitExtended, WaitFlexed, Sweeping, Done, Failed }

    [SerializeField] private Button button;
    [SerializeField] private TMP_Text label;

    [SerializeField] private float holdWindowSeconds = 0.8f;
    [SerializeField] private float maxHoldMotionDeg = 6f;      // p10..p90 spread of the hold window
    [SerializeField] private float minEndpointSeparationDeg = 15f;
    [SerializeField] private float sweepTimeoutSeconds = 120f;
    [SerializeField] private int targetSweeps = 3;
    [SerializeField] private float rangeMarginWhileCalibratingDeg = 20f;

    private Phase _phase = Phase.Idle;
    private string _message = "";
    private float _messageUntil;
    private InputAction _aAction;
    private bool _actionLive;           // true from start until (ended && released && a frame passed)
    private int _endFrame;
    private Limb _limb;
    private TelemetrySplatAvatarController _tel;
    private KalmanPoseFusion _fusion;
    private ForearmKeypointDetector _detector;
    private float _lastDetection = float.NegativeInfinity;
    private bool _bleSubscribed;
    private float _lastLabel;

    private readonly List<Sample> _vision = new List<Sample>();
    private readonly List<Sample> _raw = new List<Sample>();   // BLE during the sweeps only
    private float _v1, _v2;
    private readonly float[] _mw = new float[VisionSweepSolver.FilterWindow];   // online median window
    private readonly float[] _mt = new float[VisionSweepSolver.FilterWindow];
    private int _mwN, _mwPos;
    private float _bleLive = float.NaN, _bleFiltered = float.NaN, _bleSeed = float.NaN, _runMin, _runMax;
    private float _thirdSweepAt = -1f;
    private float _sweepStart;
    private int _sweeps;
    private int _zone;                  // -1 low end, +1 high end, 0 between/unknown
    private float _phaseStart;
    private float _origMin, _origMax;
    private bool _rangeWidened;
    private string _lastResultLine = "";
    private string _lastHoldLine = "";

    /// <summary>True while right-A belongs to this calibration (AnchorPinController must ignore it).</summary>
    public static bool ClaimsRightPrimary => Instance != null && Instance._actionLive;
    public static VisionSweepCalibrator Instance { get; private set; }
    public Phase CurrentPhase => _phase;
    public bool IsActive => _phase == Phase.WaitExtended || _phase == Phase.WaitFlexed || _phase == Phase.Sweeping;
    public string Prompt => BuildPrompt();

    public void Configure(Button b, TMP_Text l)
    {
        if (button != null) button.onClick.RemoveListener(OnButton);
        button = b; label = l;
        if (button != null) button.onClick.AddListener(OnButton);
        RefreshLabel();
    }

    private void Awake()
    {
        Instance = this;
        _aAction = new InputAction("VisionSweepA", InputActionType.Button, "<XRController>{RightHand}/primaryButton");
        _aAction.performed += OnAPressed;   // handler ignores everything unless IsActive; action itself is off when idle
    }

    private void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; }

    private void OnDisable()
    {
        LimbRigManager.LimbChanged -= OnLimbChanged;
        if (IsActive) Fail("component disabled", apply: false);
        ReleaseAction(force: true);
    }

    private void OnDestroy()
    {
        if (button != null) button.onClick.RemoveListener(OnButton);
        if (_aAction != null) { _aAction.performed -= OnAPressed; _aAction.Dispose(); }
        if (Instance == this) Instance = null;
    }

    private void Start()
    {
        _limb = LimbRigManager.CurrentLimb;
        VisionSweepCalibration.TryApply(_limb, ActiveTelemetry());
        RefreshLabel();
    }

    private TelemetrySplatAvatarController ActiveTelemetry()
    {
        var rig = LimbRigManager.ActiveRigOrNull;
        return rig != null && rig.telemetry != null ? rig.telemetry : TelemetrySplatAvatarController.Active;
    }

    private void OnLimbChanged(Limb limb)
    {
        if (IsActive) Fail("limb switched", apply: false);
        _limb = limb;
        _lastResultLine = "";
        VisionSweepCalibration.TryApply(limb, ActiveTelemetry());
        RefreshLabel();
    }

    // ── Input ────────────────────────────────────────────────

    private void OnButton() { if (IsActive) Fail("cancelled", apply: false); else StartCalibration(); }

    private void OnAPressed(InputAction.CallbackContext ctx) { if (IsActive) OnConfirmPress(); }

    private void ReleaseAction(bool force)
    {
        if (!_actionLive) return;
        // Not inside the press callback: wait one frame AND for the button to be released, so the press that
        // ended the last step can never fall through to AnchorPinController.
        if (!force && (Time.frameCount <= _endFrame + 1 || _aAction.IsPressed())) return;
        _aAction.Disable();
        _actionLive = false;
    }

    private void Update()
    {
        if (!IsActive)
        {
            ReleaseAction(force: false);
            if (Time.unscaledTime - _lastLabel > 0.5f) RefreshLabel();
            return;
        }

        var kb = Keyboard.current;
        if (kb != null && kb.nKey.wasPressedThisFrame) OnConfirmPress();
        if (!IsActive) return;

        // Abort conditions.
        var rig = LimbRigManager.ActiveRigOrNull;
        if (_fusion == null) _fusion = FindFirstObjectByType<KalmanPoseFusion>();
        if (_fusion == null || !_fusion.IsVisionTracking) { Fail("vision tracking turned off", apply: false); return; }
        if (BleTrackingOn()) { Fail("BLE Tracking turned on", apply: false); return; }

        float now = Time.realtimeSinceStartup;
        if (_tel != null && _tel.ActiveHingeSource == TelemetrySplatAvatarController.HingeSource.VisionFused)
            _vision.Add(new Sample(now, _tel.CurrentAngle));
        if (_phase != Phase.Sweeping) Trim(_vision, now - 5f); // sweeps keep everything (vision ~30 Hz, small)

        if (_phase == Phase.Sweeping)
        {
            if (now - _phaseStart > sweepTimeoutSeconds)
            {
                Fail($"timeout, only {_sweeps}/{targetSweeps} sweeps", apply: false);
                return;
            }
        }
        if (Time.unscaledTime - _lastLabel > 0.1f) RefreshLabel();
    }

    private static void Trim(List<Sample> l, float olderThan)
    {
        int n = 0; while (n < l.Count && l[n].t < olderThan) n++;
        if (n > 0) l.RemoveRange(0, n);
    }

    private bool BleTrackingOn()
    {
        var c = FindFirstObjectByType<BleTrackingController>();
        return (c != null && c.BleTrackingEnabled) || (_tel != null && _tel.BleHingeDriveEnabled);
    }

    // ── State machine ────────────────────────────────────────

    public void StartCalibration()
    {
        _limb = LimbRigManager.CurrentLimb;
        _tel = ActiveTelemetry();
        _fusion = FindFirstObjectByType<KalmanPoseFusion>();
        _detector = FindFirstObjectByType<ForearmKeypointDetector>();
        if (_tel == null) { Say("no limb telemetry found"); return; }
        if (_fusion == null || !_fusion.IsVisionTracking) { Say("turn Vision Tracking on first"); return; }
        if (BleTrackingOn()) { Say("turn BLE Tracking off first"); return; }

        _vision.Clear(); _raw.Clear(); _sweeps = 0; _zone = 0; _lastHoldLine = ""; _bleLive = float.NaN;
        _mwN = 0; _mwPos = 0; _thirdSweepAt = -1f;
        var ble = HM10BluetoothManager.Instance;
        if (ble == null) { Say("no BLE manager"); return; }
        ble.OnRawSensorDataReceived += OnRawBle; _bleSubscribed = true;
        if (ble.ConnectionState != BLEConnectionState.Ready)
        {
            try { ble.ConnectToLastOrScan(); } catch (Exception e) { Debug.LogWarning($"[VisionSweep] BLE connect failed: {e.Message}"); }
        }
        if (_detector != null) { _detector.OnForearmDetected -= OnDetection; _detector.OnForearmDetected += OnDetection; }

        // Widen the limits while calibrating so vision is not clipped at the OLD range (restored/replaced at the end).
        _origMin = _tel.minAngleLimit; _origMax = _tel.maxAngleLimit;
        _tel.minAngleLimit = _origMin - rangeMarginWhileCalibratingDeg;
        _tel.maxAngleLimit = _origMax + rangeMarginWhileCalibratingDeg;
        _rangeWidened = true;
        VisionSweepCalibration.SyncEstimator(_tel);

        _aAction.Enable(); _actionLive = true;
        _phase = Phase.WaitExtended; _phaseStart = Time.realtimeSinceStartup;
        Debug.Log($"[VisionSweep] Started ({_limb}). BLE state={ble.ConnectionState}.");
        RefreshLabel();
    }

    private void OnDetection(ForearmDetection d) { _lastDetection = Time.realtimeSinceStartup; }

    // Called for every BLE frame (can be several per Unity frame): keep it O(1).
    private void OnRawBle(ArmSensorData d)
    {
        if (!IsActive) return;
        float v = d.flexAngle;
        if (float.IsNaN(v) || float.IsInfinity(v)) return;
        _bleLive = v;
        if (_phase != Phase.Sweeping) return;
        _raw.Add(new Sample(Time.realtimeSinceStartup, v));
        TrackSweep(v);
    }

    private void OnConfirmPress()
    {
        if (_phase == Phase.WaitExtended || _phase == Phase.WaitFlexed) CaptureEndpoint();
        else if (_phase == Phase.Sweeping)
        {
            if (_sweeps < targetSweeps) { Say($"need {targetSweeps} full sweeps, have {_sweeps}"); return; }
            FinishSweeps();
        }
    }

    // Step 1: vision only. Median of the vision estimates over a short hold window = one stop.
    private void CaptureEndpoint()
    {
        float now = Time.realtimeSinceStartup, t0 = now - holdWindowSeconds;
        var v = Window(_vision, t0);
        if (v.Count < 5 || (_detector != null && now - _lastDetection > holdWindowSeconds))
        { Say("vision lost, hold still where vision tracks"); return; }
        v.Sort();
        float spread = VisionSweepSolver.Percentile(v, 0.9f) - VisionSweepSolver.Percentile(v, 0.1f);
        if (spread > maxHoldMotionDeg) { Say($"vision moving ({spread:F1} deg), hold still"); return; }
        float vm = VisionSweepSolver.Percentile(v, 0.5f);

        if (_phase == Phase.WaitExtended)
        {
            _v1 = vm;
            _phase = Phase.WaitFlexed; _phaseStart = now;
            _lastHoldLine = $"stop 1: {vm:F0}";
            Debug.Log($"[VisionSweep] Stop 1 (vision only): {vm:F1} (n={v.Count}, spread {spread:F1})");
        }
        else
        {
            if (Mathf.Abs(vm - _v1) < minEndpointSeparationDeg) { Say($"vision stops only {Mathf.Abs(vm - _v1):F0} deg apart"); return; }
            _v2 = vm;
            var ble = HM10BluetoothManager.Instance;
            if (ble == null || ble.ConnectionState != BLEConnectionState.Ready) { Say("BLE not connected yet, wait, press A again"); return; }
            _phase = Phase.Sweeping; _phaseStart = now; _sweepStart = now; _sweeps = 0; _zone = 0;
            _raw.Clear(); _mwN = 0; _mwPos = 0; _thirdSweepAt = -1f;
            _runMin = float.MaxValue; _runMax = float.MinValue;
            _bleSeed = _bleLive;   // BLE reading at the stop we are standing on (start end of the first sweep)
            _lastHoldLine += $"  stop 2: {vm:F0}";
            Debug.Log($"[VisionSweep] Stop 2 (vision only): {vm:F1} (n={v.Count}); range {Mathf.Min(_v1, vm):F1}..{Mathf.Max(_v1, vm):F1}; sweeping x{targetSweeps}.");
        }
        RefreshLabel();
    }

    private static List<float> Window(List<Sample> l, float t0)
    {
        var o = new List<float>();
        for (int i = l.Count - 1; i >= 0 && l[i].t >= t0; i--) o.Add(l[i].v);
        return o;
    }

    // Online sweep counter on BLE alone (vision lag/dropouts irrelevant). A sweep = a traverse from one 25% zone of the
    // running BLE range to the opposite one. The start end is seeded from the BLE value at stop 2.
    private void TrackSweep(float raw)
    {
        _mw[_mwPos] = raw; _mwPos = (_mwPos + 1) % _mw.Length; if (_mwN < _mw.Length) _mwN++;
        Array.Copy(_mw, _mt, _mwN); Array.Sort(_mt, 0, _mwN);
        float f = _mt[_mwN / 2]; _bleFiltered = f;
        if (_mwN < _mw.Length) return;
        if (f < _runMin) _runMin = f;
        if (f > _runMax) _runMax = f;
        float span = _runMax - _runMin;
        if (span < VisionSweepSolver.MinBleSpanDeg) return;
        float frac = (f - _runMin) / span;
        int z = frac <= 0.25f ? -1 : (frac >= 0.75f ? 1 : 0);
        if (_zone == 0) _zone = float.IsNaN(_bleSeed) ? z : ((_bleSeed - _runMin) / span >= 0.5f ? 1 : -1);
        if (z != 0 && z != _zone)
        {
            _zone = z; _sweeps++;
            if (_sweeps == targetSweeps) _thirdSweepAt = Time.realtimeSinceStartup;
        }
        // Done once the 3rd traverse has actually reached the stop (extreme), or after a short dwell.
        if (_sweeps >= targetSweeps && (frac <= 0.08f || frac >= 0.92f || Time.realtimeSinceStartup - _thirdSweepAt > 1.5f)) FinishSweeps();
    }

    private void FinishSweeps()
    {
        if (_phase != Phase.Sweeping) return;
        float t0 = _sweepStart;
        var rawS = new List<Sample>(); var visS = new List<Sample>();
        foreach (var s in _raw) if (s.t >= t0) rawS.Add(s);
        foreach (var s in _vision) if (s.t >= t0) visS.Add(s);
        var res = VisionSweepSolver.Solve(new VisionSweepSolver.Input
        { vision1 = _v1, vision2 = _v2, rawSweep = rawS, visionSweep = visS });
        WriteCsv(rawS, visS, res);
        if (!res.ok) { Fail(res.reason, apply: false); return; }

        var tel = _tel;
        RestoreRange();
        var stored = new VisionSweepCalibration.Stored
        {
            multiplier = res.multiplier, offset = res.offset - tel.BleManualOffsetNudgeDeg, nudgeDeg = tel.BleManualOffsetNudgeDeg,
            visionMin = res.visionMin, visionMax = res.visionMax, vision1 = _v1, vision2 = _v2, raw1 = res.rawA, raw2 = res.rawB,
            sweepCount = _sweeps, residualMedian = res.residualMedian, residualP95 = res.residualP95,
            lagMs = res.lagSeconds * 1000f, savedUtc = DateTime.UtcNow.ToString("o"), source = "device",
        };
        VisionSweepCalibration.Apply(stored, tel);
        VisionSweepCalibration.Save(_limb, stored);
        _lastResultLine = $"mult {res.multiplier:F2} range {res.visionMin:F0}..{res.visionMax:F0} (BLE {res.rawA:F0}..{res.rawB:F0})";
        Debug.Log($"[VisionSweep] DONE {_limb}: mult={res.multiplier:F4} offset={res.offset:F2} (telemetry offset {stored.offset:F2} + nudge {stored.nudgeDeg:F2}) " +
                  $"range=[{res.visionMin:F1},{res.visionMax:F1}] BLE min/max {res.rawA:F1}/{res.rawB:F1} sweeps={_sweeps} nBle={rawS.Count} " +
                  $"corr={res.correlation:F2} visits lo/hi={res.bleLowVisits}/{res.bleHighVisits} residual(info) median={res.residualMedian:F2} p95={res.residualP95:F2} lag={res.lagSeconds * 1000f:F0}ms");
        End(Phase.Done);
    }

    private void Fail(string reason, bool apply)
    {
        RestoreRange();
        _lastResultLine = "failed: " + reason;
        Debug.LogWarning($"[VisionSweep] FAILED ({_limb}): {reason}. Nothing applied.");
        End(Phase.Failed);
    }

    private void RestoreRange()
    {
        if (_rangeWidened && _tel != null)
        {
            _tel.minAngleLimit = _origMin; _tel.maxAngleLimit = _origMax;
            VisionSweepCalibration.SyncEstimator(_tel);
        }
        _rangeWidened = false;
    }

    private void End(Phase p)
    {
        _phase = p;
        var ble = HM10BluetoothManager.Instance;
        if (_bleSubscribed && ble != null) ble.OnRawSensorDataReceived -= OnRawBle;
        _bleSubscribed = false;
        if (_detector != null) _detector.OnForearmDetected -= OnDetection;
        _endFrame = Time.frameCount;      // action stays live until released + 1 frame (see ReleaseAction)
        RefreshLabel();
    }

    // ── Prompt / label ───────────────────────────────────────

    private void Say(string msg) { _message = msg; _messageUntil = Time.realtimeSinceStartup + 4f; RefreshLabel(); }

    private bool IsLeg => _limb == Limb.Leg;
    private string EndName(bool first)
    {
        // Order-agnostic: endpoint 1 is asked as "extended / toes up", endpoint 2 as the opposite.
        if (IsLeg) return first ? "toes fully UP" : "toes fully DOWN";
        return first ? "fully EXTENDED" : "fully FLEXED";
    }

    private string BuildPrompt()
    {
        string note = Time.realtimeSinceStartup < _messageUntil ? "\n" + _message : "";
        string live = "";
        if (IsActive)
        {
            float v = _vision.Count > 0 ? _vision[_vision.Count - 1].v : float.NaN;
            live = $"vision {v:F0}  BLE {_bleLive:F0}";
        }
        switch (_phase)
        {
            case Phase.WaitExtended:
                return $"Step 1/2: hold {EndName(true)} until vision matches, press A\n{live}{note}";
            case Phase.WaitFlexed:
                return $"Step 1/2: now hold {EndName(false)}, press A\n{live}{note}";
            case Phase.Sweeping:
                return $"Step 2/2: sweep stop to stop, sweep {Mathf.Min(_sweeps, targetSweeps)}/{targetSweeps}\n{live}{note}";
            default:
                if (!string.IsNullOrEmpty(_lastResultLine)) return "Sweep Calibrate\n" + _lastResultLine;
                if (VisionSweepCalibration.TryLoad(_limb, out var s))
                    return $"Sweep Calibrate\nsaved: x{s.multiplier:F2} {s.visionMin:F0}..{s.visionMax:F0}";
                return "Sweep Calibrate" + note;
        }
    }

    private void RefreshLabel()
    {
        _lastLabel = Time.unscaledTime;
        if (label != null) label.text = IsActive ? BuildPrompt() : BuildPrompt();
    }

    // ── CSV (NOT under calibration/: LimbCalibrationPull only pulls arm.json/leg.json, CSVs must not be baked) ──

    private void WriteCsv(List<Sample> rawS, List<Sample> visS, VisionSweepSolver.Result res)
    {
        try
        {
            string dir = Path.Combine(Application.persistentDataPath, "calibration_logs");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, $"vision_sweep_{LimbCalibrationStore.Name(_limb)}_{DateTime.Now:yyyyMMdd_HHmmss}.csv");
            var ci = CultureInfo.InvariantCulture; var sb = new StringBuilder();
            sb.AppendLine($"# limb={_limb} ok={res.ok} reason={res.reason}");
            sb.AppendLine(string.Format(ci, "# vision stops {0:F2} / {1:F2}", _v1, _v2));
            sb.AppendLine(string.Format(ci, "# mult={0:F5} offset={1:F3} bleMin={2:F2} bleMax={3:F2} visionRange=[{4:F2},{5:F2}] residualMedian={6:F3} p95={7:F3} lagMs={8:F0} corr={9:F3} n={10} sweeps={11}",
                res.multiplier, res.offset, res.rawA, res.rawB, res.visionMin, res.visionMax, res.residualMedian, res.residualP95, res.lagSeconds * 1000f, res.correlation, res.pairedSamples, _sweeps));
            sb.AppendLine("stream,t_s,deg");
            float t0 = _sweepStart;
            foreach (var s in rawS) sb.AppendLine(string.Format(ci, "raw,{0:F4},{1:F3}", s.t - t0, s.v));
            foreach (var s in visS) sb.AppendLine(string.Format(ci, "vision,{0:F4},{1:F3}", s.t - t0, s.v));
            File.WriteAllText(path, sb.ToString());
            Debug.Log($"[VisionSweep] Raw run -> {path}");
        }
        catch (Exception e) { Debug.LogWarning($"[VisionSweep] CSV write failed: {e.Message}"); }
    }
}
