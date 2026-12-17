#if UNITY_EDITOR
using System;
using System.Globalization;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Editor-only lag test bench: drives the on-screen splat forearm through a known
/// motion so a headset pointed at the monitor can measure end-to-end vision lag
/// without the physical arm or BLE.
///
/// Enter Play Mode in a scene with a <see cref="TelemetrySplatAvatarController"/>
/// (e.g. "MR Trainer 3DGS RobotDataset Generation 1", Simulate In Editor on), then:
///   1 / 2 / 3 — sine sweep at 0.2 / 0.5 / 1.0 Hz (slow / medium / fast)
///   4         — step pattern: jump to a new angle, hold 2 s
///   0         — stop (holds the current angle)
/// While a pattern runs, every rendered frame is logged to
/// &lt;project&gt;/Logs/lag_sweeps/sweep_yyyyMMdd_HHmmss.csv with UTC time and the angle
/// actually displayed. The headset's VisionLagRecorder CSV carries the same UTC
/// column, so the two traces can be aligned and cross-correlated; the shift is the
/// end-to-end lag (plus the monitor's own few tens of ms).
///
/// Smoothing on the controller is forced to 0 while sweeping so the logged angle is
/// exactly what is on screen; it is restored on stop.
/// </summary>
public class SimulatedAngleSweeper : MonoBehaviour
{
    public const float MinDeg = -120f;
    public const float MaxDeg = -10f;
    public const float StepHoldSec = 2f;

    private enum Pattern { None, Sine, Steps }

    private TelemetrySplatAvatarController _telemetry;
    private Pattern _pattern = Pattern.None;
    private float _sineHz;
    private float _startTime;
    private float _nextStepTime;
    private float _stepTarget;
    private float _savedSmoothing;
    private StreamWriter _writer;
    private string _label;
    private System.Random _rng = new System.Random(1337);

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void AutoCreate()
    {
        if (TelemetrySplatAvatarController.Active == null) return;
        if (FindFirstObjectByType<SimulatedAngleSweeper>() != null) return;
        new GameObject("SimulatedAngleSweeper (editor lag bench)").AddComponent<SimulatedAngleSweeper>();
        Debug.Log("[SimulatedAngleSweeper] Ready: 1/2/3 = sine 0.2/0.5/1.0 Hz, 4 = steps, 0 = stop.");
    }

    private void Update()
    {
        var kb = Keyboard.current;
        if (kb != null)
        {
            if (kb.digit1Key.wasPressedThisFrame) StartSine(0.2f);
            if (kb.digit2Key.wasPressedThisFrame) StartSine(0.5f);
            if (kb.digit3Key.wasPressedThisFrame) StartSine(1.0f);
            if (kb.digit4Key.wasPressedThisFrame) StartSteps();
            if (kb.digit0Key.wasPressedThisFrame) Stop();
        }

        if (_pattern == Pattern.None || _telemetry == null) return;

        float t = Time.realtimeSinceStartup - _startTime;
        float mid = 0.5f * (MinDeg + MaxDeg), amp = 0.5f * (MaxDeg - MinDeg);
        float commanded;
        if (_pattern == Pattern.Sine)
        {
            commanded = mid + amp * Mathf.Sin(2f * Mathf.PI * _sineHz * t);
        }
        else
        {
            if (Time.realtimeSinceStartup >= _nextStepTime)
            {
                // Alternate halves of the range so every step is a large, visible jump.
                bool upper = _stepTarget < mid;
                _stepTarget = upper
                    ? Mathf.Lerp(mid + 10f, MaxDeg, (float)_rng.NextDouble())
                    : Mathf.Lerp(MinDeg, mid - 10f, (float)_rng.NextDouble());
                _nextStepTime = Time.realtimeSinceStartup + StepHoldSec;
            }
            commanded = _stepTarget;
        }
        _telemetry.simulatedAngle = commanded;
    }

    private void LateUpdate()
    {
        // After the controller's Update applied the joint, so the logged angle is the
        // one rendered this frame.
        if (_writer == null || _telemetry == null) return;
        var c = CultureInfo.InvariantCulture;
        long utcMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        _writer.WriteLine(string.Join(",",
            utcMs.ToString(c),
            Time.realtimeSinceStartup.ToString("F4", c),
            _telemetry.simulatedAngle.ToString("F2", c),
            _telemetry.CurrentAngle.ToString("F2", c),
            _label));
    }

    private bool Begin(string label)
    {
        Stop();
        _telemetry = TelemetrySplatAvatarController.Active;
        if (_telemetry == null)
        {
            Debug.LogWarning("[SimulatedAngleSweeper] No TelemetrySplatAvatarController in scene.");
            return false;
        }
        if (!_telemetry.simulateInEditor)
            Debug.LogWarning("[SimulatedAngleSweeper] Simulate In Editor is OFF — the arm will not move. Tick it (or press Space).");

        _savedSmoothing = _telemetry.smoothingFactor;
        _telemetry.smoothingFactor = 0f;

        string dir = Path.Combine(Application.dataPath, "..", "Logs", "lag_sweeps");
        Directory.CreateDirectory(dir);
        string path = Path.GetFullPath(Path.Combine(dir, $"sweep_{DateTime.Now:yyyyMMdd_HHmmss}_{label}.csv"));
        _writer = new StreamWriter(path, false) { AutoFlush = false };
        _writer.WriteLine("utc_ms,t,commanded_deg,displayed_deg,pattern");
        _label = label;
        _startTime = Time.realtimeSinceStartup;
        Debug.Log($"[SimulatedAngleSweeper] {label} → {path}");
        return true;
    }

    private void StartSine(float hz)
    {
        if (!Begin($"sine{hz:0.0}Hz".Replace('.', 'p'))) return;
        _sineHz = hz;
        _pattern = Pattern.Sine;
    }

    private void StartSteps()
    {
        if (!Begin("steps")) return;
        _stepTarget = MaxDeg;
        _nextStepTime = Time.realtimeSinceStartup; // first jump immediately
        _pattern = Pattern.Steps;
    }

    private void Stop()
    {
        if (_pattern == Pattern.None && _writer == null) return;
        _pattern = Pattern.None;
        if (_telemetry != null) _telemetry.smoothingFactor = _savedSmoothing;
        if (_writer != null)
        {
            _writer.Flush();
            _writer.Dispose();
            _writer = null;
            Debug.Log("[SimulatedAngleSweeper] Stopped; log closed.");
        }
    }

    private void OnDisable() => Stop();
}
#endif
