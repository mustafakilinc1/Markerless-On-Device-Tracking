using UnityEngine;

/// <summary>
/// One-Euro filter (Casiez, Roussel &amp; Vogel, CHI 2012): a first-order low-pass whose
/// cutoff rises with the signal's speed. Still input gets cut at <see cref="MinCutoffHz"/>
/// (jitter removed); fast motion raises the cutoff by <see cref="Beta"/> × |rate|
/// (lag removed). That is the right shape for the hinge angle: the network's ±5° noise
/// shows as wobble only while the arm is still, and lag only matters while it moves.
///
/// Time-based, so irregular measurement intervals (dropped or gated detections) are
/// handled correctly. A gap longer than <see cref="MaxGapSec"/> restarts the filter
/// rather than smoothing across a tracking loss.
/// </summary>
public sealed class OneEuroFilter
{
    /// <summary>Cutoff (Hz) while still. Lower = smoother and laggier at rest.</summary>
    public float MinCutoffHz;
    /// <summary>Cutoff increase per unit/s of speed. Higher = less lag while moving.</summary>
    public float Beta;
    /// <summary>Cutoff (Hz) of the speed estimate that drives the adaptation.</summary>
    public float DCutoffHz;
    public float MaxGapSec = 0.5f;

    private float _x, _dx, _t;
    private bool _has;

    public OneEuroFilter(float minCutoffHz, float beta, float dCutoffHz = 1f)
    {
        MinCutoffHz = minCutoffHz;
        Beta = beta;
        DCutoffHz = dCutoffHz;
    }

    public void Reset() => _has = false;

    /// <summary>Filters sample <paramref name="x"/> taken at time <paramref name="t"/> (s).</summary>
    public float Filter(float x, float t)
    {
        float dt = t - _t;
        if (!_has || dt > MaxGapSec || dt < 0f)
        {
            _x = x;
            _dx = 0f;
            _t = t;
            _has = true;
            return x;
        }
        if (dt < 1e-4f) return _x; // same instant: nothing new to integrate
        _t = t;

        float rawRate = (x - _x) / dt;
        _dx = Mathf.Lerp(_dx, rawRate, Alpha(DCutoffHz, dt));
        float cutoff = MinCutoffHz + Beta * Mathf.Abs(_dx);
        _x = Mathf.Lerp(_x, x, Alpha(cutoff, dt));
        return _x;
    }

    private static float Alpha(float cutoffHz, float dt)
    {
        float tau = 1f / (2f * Mathf.PI * Mathf.Max(cutoffHz, 1e-3f));
        return 1f / (1f + tau / dt);
    }
}
