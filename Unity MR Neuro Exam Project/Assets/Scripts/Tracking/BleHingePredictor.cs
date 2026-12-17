using System;
using UnityEngine;

/// <summary>
/// Singer-model Kalman filter over the BLE hinge angle: state [phi, phiDot, phiDDot] in
/// model-space degrees, acceleration a first-order Markov process (time constant
/// <see cref="AccelTauSec"/>, stationary std <see cref="SigmaAccelDegPerSec2"/>). Pure maths,
/// no MonoBehaviour, so the Editor self-test drives it with synthetic trajectories.
///
/// Why this and not the existing EKF: ErrorStateEKF is constant-velocity with a covariance
/// pinned at its ceiling (a pass-through). BLE is the physically accurate hinge source, so
/// this filter is built only on it, to answer "where is the hinge at time t" for t between
/// samples (BLE is ~18 Hz on device) and a little ahead of the last one.
/// </summary>
public sealed class BleHingeKalman
{
    public float AccelTauSec = 0.1f;
    public float SigmaAccelDegPerSec2 = 1500f;
    public float MeasNoiseDeg = 0.5f;
    public float ResetGapSec = 0.3f;
    public float MaxHorizonSec = 0.2f;
    public float RangeMinDeg = -140f;
    public float RangeMaxDeg = 0f;
    /// <summary>Prior velocity std (deg/s) on the first sample; the arm can already be moving.</summary>
    public float InitialRateSigmaDegPerSec = 300f;

    // state and covariance at LastSampleTime
    private readonly double[] _x = new double[3];
    private readonly double[,] _p = new double[3, 3];
    private bool _hasSample;
    private double _lastT;

    public bool HasSample => _hasSample;
    public double LastSampleTime => _lastT;
    public int Resets { get; private set; }

    public void Reset()
    {
        _hasSample = false;
        Array.Clear(_x, 0, 3);
        Array.Clear(_p, 0, 9);
    }

    /// <summary>Feeds one measurement. Out-of-order (or duplicate-time) samples are ignored; a
    /// gap longer than <see cref="ResetGapSec"/> restarts the filter at the new sample.</summary>
    public void AddSample(double tSec, float angleDeg)
    {
        if (float.IsNaN(angleDeg) || float.IsInfinity(angleDeg)) return;
        if (_hasSample)
        {
            double dt = tSec - _lastT;
            if (dt <= 1e-4) return;
            if (dt > ResetGapSec) { Reset(); Resets++; }
        }
        if (!_hasSample)
        {
            _x[0] = angleDeg; _x[1] = 0; _x[2] = 0;
            Array.Clear(_p, 0, 9);
            _p[0, 0] = MeasNoiseDeg * MeasNoiseDeg;
            _p[1, 1] = InitialRateSigmaDegPerSec * InitialRateSigmaDegPerSec;
            _p[2, 2] = SigmaAccelDegPerSec2 * SigmaAccelDegPerSec2;
            _lastT = tSec;
            _hasSample = true;
            return;
        }

        Propagate(_x, _p, tSec - _lastT);
        _lastT = tSec;

        double r = (double)MeasNoiseDeg * MeasNoiseDeg;
        double s = _p[0, 0] + r;
        double k0 = _p[0, 0] / s, k1 = _p[1, 0] / s, k2 = _p[2, 0] / s;
        double innov = angleDeg - _x[0];
        _x[0] += k0 * innov; _x[1] += k1 * innov; _x[2] += k2 * innov;
        double p00 = _p[0, 0], p01 = _p[0, 1], p02 = _p[0, 2];
        // P = P - K * P[0,:]  (H = [1 0 0])
        double[] row = { p00, p01, p02 };
        double[] k = { k0, k1, k2 };
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                _p[i, j] -= k[i] * row[j];
        // symmetrise
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++)
            {
                double m = 0.5 * (_p[i, j] + _p[j, i]);
                _p[i, j] = m; _p[j, i] = m;
            }
    }

    /// <summary>Predicted angle/rate at <paramref name="tSec"/> and its 1-sigma angle
    /// uncertainty. False when there is no sample or the time is more than
    /// <see cref="MaxHorizonSec"/> from the last sample (before it is tolerated to the same bound:
    /// a frame captured just before the latest sample).</summary>
    public bool TryPredict(double tSec, out float angle, out float rate, out float sigmaDeg)
    {
        angle = rate = sigmaDeg = 0f;
        if (!_hasSample) return false;
        double dt = tSec - _lastT;
        if (Math.Abs(dt) > MaxHorizonSec) return false;

        var x = new double[3] { _x[0], _x[1], _x[2] };
        var p = (double[,])_p.Clone();
        Propagate(x, p, dt);

        float lo = Mathf.Min(RangeMinDeg, RangeMaxDeg), hi = Mathf.Max(RangeMinDeg, RangeMaxDeg);
        double a = x[0], v = x[1];
        if (a <= lo) { a = lo; if (v < 0) v = 0; }
        else if (a >= hi) { a = hi; if (v > 0) v = 0; }
        angle = (float)a;
        rate = (float)v;
        sigmaDeg = (float)Math.Sqrt(Math.Max(0.0, p[0, 0]));
        return true;
    }

    // ---- Singer transition and process noise ------------------------------------------

    private void Transition(double dt, double[,] f)
    {
        double al = 1.0 / Math.Max(1e-3, AccelTauSec);
        double e = Math.Exp(-al * dt);
        f[0, 0] = 1; f[0, 1] = dt; f[0, 2] = (al * dt - 1 + e) / (al * al);
        f[1, 0] = 0; f[1, 1] = 1;  f[1, 2] = (1 - e) / al;
        f[2, 0] = 0; f[2, 1] = 0;  f[2, 2] = e;
    }

    /// <summary>Q(T) = integral over u in [0,T] of q * g(T-u) g(T-u)^T, with g(s) the third
    /// column of the transition matrix and q = 2*alpha*sigma^2 (white-noise density that
    /// gives acceleration its stationary variance). Simpson quadrature (exact enough: the
    /// integrand is smooth over T of tens of ms).</summary>
    private void ProcessNoise(double dt, double[,] q)
    {
        Array.Clear(q, 0, 9);
        double al = 1.0 / Math.Max(1e-3, AccelTauSec);
        double qd = 2.0 * al * SigmaAccelDegPerSec2 * (double)SigmaAccelDegPerSec2;
        const int n = 8; // intervals, even
        double h = dt / n;
        for (int i = 0; i <= n; i++)
        {
            double s = i * h;
            double e = Math.Exp(-al * s);
            double g0 = (al * s - 1 + e) / (al * al), g1 = (1 - e) / al, g2 = e;
            double w = (i == 0 || i == n) ? 1 : (i % 2 == 1 ? 4 : 2);
            w *= h / 3.0 * qd;
            q[0, 0] += w * g0 * g0; q[0, 1] += w * g0 * g1; q[0, 2] += w * g0 * g2;
            q[1, 0] += w * g1 * g0; q[1, 1] += w * g1 * g1; q[1, 2] += w * g1 * g2;
            q[2, 0] += w * g2 * g0; q[2, 1] += w * g2 * g1; q[2, 2] += w * g2 * g2;
        }
    }

    /// <summary>x := F x, P := F P F^T + Q(|dt|). Negative dt runs the state backward (the
    /// transition is invertible) and still inflates P by the elapsed magnitude.</summary>
    private void Propagate(double[] x, double[,] p, double dt)
    {
        var f = new double[3, 3];
        Transition(dt, f);
        var q = new double[3, 3];
        ProcessNoise(Math.Abs(dt), q);

        double x0 = f[0, 0] * x[0] + f[0, 1] * x[1] + f[0, 2] * x[2];
        double x1 = f[1, 0] * x[0] + f[1, 1] * x[1] + f[1, 2] * x[2];
        double x2 = f[2, 0] * x[0] + f[2, 1] * x[1] + f[2, 2] * x[2];
        x[0] = x0; x[1] = x1; x[2] = x2;

        var fp = new double[3, 3];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                fp[i, j] = f[i, 0] * p[0, j] + f[i, 1] * p[1, j] + f[i, 2] * p[2, j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                p[i, j] = fp[i, 0] * f[j, 0] + fp[i, 1] * f[j, 1] + fp[i, 2] * f[j, 2] + q[i, j];
    }
}

/// <summary>
/// Feeds <see cref="BleHingeKalman"/> from the BLE stream and exposes the hinge angle at an
/// arbitrary realtime. Auto-created next to a ForearmKeypointDetector (same pattern as
/// TrackingSessionConditions), so no scene edit is needed. Absent when there is no detector
/// or no BLE (offline replay): consumers must treat <see cref="Instance"/> == null / not fresh
/// as "no prediction" and keep their previous behaviour.
///
/// Sensor to model mapping is the avatar controller's single mapping (BleAngleMapping); the
/// UNCLAMPED model angle is fed so a limit-saturated reading does not corrupt the rate.
/// </summary>
[DefaultExecutionOrder(-50)]
public class BleHingePredictor : MonoBehaviour
{
    public static BleHingePredictor Instance { get; private set; }

    [Tooltip("Fixed BLE transport latency subtracted from the measurement time (s). UNMEASURED: " +
             "LastMeasurementRealtime already removes device-clock jitter but not this offset.")]
    [Range(0f, 0.2f)] public float transportLatencySec = 0.025f;
    [Tooltip("Singer acceleration time constant (s).")]
    [Range(0.05f, 1f)] public float accelTauSec = 0.1f;
    [Tooltip("Singer acceleration std (deg/s^2). Tuned on BleHingePredictorSelfTest.")]
    [Range(50f, 3000f)] public float sigmaAccelDegPerSec2 = 1500f;
    [Tooltip("BLE angle noise (deg).")]
    [Range(0.05f, 3f)] public float measNoiseDeg = 0.5f;
    [Tooltip("Restart the filter after a gap this long (s).")]
    [Range(0.1f, 1f)] public float resetGapSec = 0.3f;
    [Tooltip("Beyond this far from the last sample (s) there is no prediction.")]
    [Range(0.05f, 0.5f)] public float maxHorizonSec = 0.2f;
    [Tooltip("A sample older than this (s) makes the predictor not fresh.")]
    [Range(0.1f, 1f)] public float freshSec = 0.3f;

    private readonly BleHingeKalman _kf = new BleHingeKalman();
    private HM10BluetoothManager _subscribed;
    private TelemetrySplatAvatarController _telemetry;
    private float _lastMult = float.NaN, _lastOffset = float.NaN, _lastNudge = float.NaN;

    public BleHingeKalman Filter => _kf;
    public double LastSampleRealtime => _kf.HasSample ? _kf.LastSampleTime : double.NegativeInfinity;

    /// <summary>True while BLE is streaming and the latest sample is younger than freshSec.</summary>
    public bool IsFresh
    {
        get
        {
            var m = _subscribed;
            if (m == null || !m.IsStreaming || !_kf.HasSample) return false;
            return Time.realtimeSinceStartup - (_kf.LastSampleTime + transportLatencySec) < freshSec;
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void AutoCreate()
    {
        if (FindFirstObjectByType<ForearmKeypointDetector>() == null) return;
        if (FindFirstObjectByType<BleHingePredictor>() != null) return;
        new GameObject("BleHingePredictor (auto)").AddComponent<BleHingePredictor>();
    }

    private void Awake()
    {
        if (Instance != null && Instance != this) { Destroy(gameObject); return; }
        Instance = this;
        ApplyKnobs();
        LimbRigManager.LimbChanged += OnLimbChanged;
    }

    private void OnLimbChanged(Limb limb)
    {
        _telemetry = TelemetrySplatAvatarController.Active;
        _kf.Reset();
        _lastMult = _lastOffset = _lastNudge = float.NaN;
    }

    private void OnDestroy()
    {
        Unsubscribe();
        LimbRigManager.LimbChanged -= OnLimbChanged;
        if (Instance == this) Instance = null;
    }

    private void OnDisable() => Unsubscribe();

    private void Update()
    {
        // The manager / avatar controller may be created after this object; pick them up lazily.
        var m = HM10BluetoothManager.Instance;
        if (m != _subscribed) { Unsubscribe(); if (m != null) { m.OnSensorDataReceived += OnSample; _subscribed = m; } }
        if (_telemetry == null) _telemetry = TelemetrySplatAvatarController.Active;
        ApplyKnobs();
    }

    private void Unsubscribe()
    {
        if (_subscribed != null) _subscribed.OnSensorDataReceived -= OnSample;
        _subscribed = null;
    }

    private void ApplyKnobs()
    {
        _kf.AccelTauSec = accelTauSec;
        _kf.SigmaAccelDegPerSec2 = sigmaAccelDegPerSec2;
        _kf.MeasNoiseDeg = measNoiseDeg;
        _kf.ResetGapSec = resetGapSec;
        _kf.MaxHorizonSec = maxHorizonSec;
    }

    private void OnSample(ArmSensorData data)
    {
        if (_telemetry == null) _telemetry = TelemetrySplatAvatarController.Active;
        BleMappingParams mapping = BleAngleMapping.FromController(_telemetry);
        // A calibration change steps the model-space angle; do not let the filter read it as motion.
        if (mapping.Multiplier != _lastMult || mapping.Offset != _lastOffset || mapping.ManualNudgeDeg != _lastNudge)
        {
            _lastMult = mapping.Multiplier; _lastOffset = mapping.Offset; _lastNudge = mapping.ManualNudgeDeg;
            _kf.Reset();
        }
        BleAngleMapping.ToModelSpace(data.flexAngle, in mapping, out float unclamped, out _);
        // Physical range for the clamp comes from the same mapping (finite limits only).
        if (mapping.MinLimitDeg > -1e6f && mapping.MaxLimitDeg < 1e6f)
        { _kf.RangeMinDeg = mapping.MinLimitDeg; _kf.RangeMaxDeg = mapping.MaxLimitDeg; }

        var mgr = _subscribed;
        double t = (mgr != null && !float.IsNegativeInfinity(mgr.LastMeasurementRealtime))
            ? mgr.LastMeasurementRealtime : Time.realtimeSinceStartup;
        _kf.AddSample(t - transportLatencySec, unclamped);
    }

    /// <summary>Predicted model-space hinge at a Time.realtimeSinceStartup instant.</summary>
    public bool TryPredictAt(double realtime, out float angle, out float rate, out float sigma)
    {
        angle = rate = sigma = 0f;
        return IsFresh && _kf.TryPredict(realtime, out angle, out rate, out sigma);
    }
}
