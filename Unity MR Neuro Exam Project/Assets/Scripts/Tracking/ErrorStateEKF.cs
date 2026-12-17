// ──────────────────────────────────────────────────────────────
// ErrorStateEKF.cs
// 8-state multi-rate error-state Extended Kalman Filter for
// markerless robot arm tracking.
//
// State:  x = [p_x, p_y, p_z, δθ_x, δθ_y, δθ_z, φ, φ̇]
//         └─ position 3 ─┘ └─ error rot 3 ─┘ └ hinge ┘
//
// Nominal rotation q_ref is stored separately.  The error
// rotation δθ is always kept small; after each base visual
// update, δθ is injected into q_ref and reset to zero.
//
// This decouples the large orientation (q_ref, from the anchor)
// from the small tracking corrections (δθ), preventing Euler-
// angle gimbal lock and keeping the linearisation valid.
//
// Hinge uses a constant-velocity model (φ, φ̇) to interpolate
// smoothly between 20 Hz BLE measurements at 72 Hz output rate.
//
// Phase 5 — replaces the 7-state additive Kalman in
// KalmanPoseFusion with a proper error-state formulation.
// ──────────────────────────────────────────────────────────────

using System;
using UnityEngine;

[System.Serializable]
public class ErrorStateEKF
{
    // ── State indices ────────────────────────────────────────────

    private const int STATE_DIM = 8;
    private const int IDX_PX = 0, IDX_PY = 1, IDX_PZ = 2;
    private const int IDX_DT1 = 3, IDX_DT2 = 4, IDX_DT3 = 5; // δθ (degrees)
    private const int IDX_PHI = 6, IDX_PHI_DOT = 7;

    // ── Internal state ───────────────────────────────────────────

    private float[]     _x = new float[STATE_DIM];
    private float[,]    _P = new float[STATE_DIM, STATE_DIM];
    private Quaternion  _qRef = Quaternion.identity;
    private float       _lastPredictTime;
    private bool        _initialised;

    // Scratch copy of the φ row, used by the measurement update so the
    // in-place P update never reads a row it has already overwritten.
    private readonly float[] _rowPhiScratch = new float[STATE_DIM];
    // Variance floor: keeps the diagonal positive-definite (also catches NaN,
    // since NaN fails every comparison).
    private const float MinVariance = 1e-6f;

    // Visual-hinge innovation gate state (see UpdateVisualHinge)
    private int _consecHingeInnovRejects;
    private float _lastVisualHingeTime = -1f;
    private const float HingeNisGate = 9f;        // 3σ normalized-innovation-squared threshold
    // Accept on the 2nd consecutive outlier so a genuine snap recovers in one
    // missed visual frame (~0.25 s) instead of waiting ~0.75–1 s (was 3).
    private const int MaxConsecHingeRejects = 1;
    // Human-scale snap envelope: -50→50° in ≤1 s ⇒ 100°/s; leave headroom.
    private const float MaxHingeSnapDegPerSec = 180f;
    private const float MaxVisualPredictionRateDegPerSec = 120f;
    // Largest innovation (degrees) allowed to hard-seed φ̇ from the finite
    // difference. Beyond this the jump is more likely a bad detection than real
    // motion, and seeding would saturate φ̇ (see ApplyHingeAngleMeasurement).
    private const float MaxSeedInnovDeg = 30f;
    // Ceiling on the capture→fuse latency credited in the retrodiction. The measured
    // end-to-end budget is ~179 ms; anything much beyond that is a stalled pipeline or
    // a bad clock, and extrapolating φ̇ across it would inject more error than it removes.
    private const float MaxMeasurementLatencySec = 0.5f;
    // Constant-velocity extrapolation is only meaningful for roughly one
    // measurement interval. Vision runs at ~5–6 Hz and most frames are gated
    // out, so past this window φ̇ is decayed instead of integrated — otherwise
    // a saturated rate free-runs φ into the ±joint limit while blind.
    private const float HingeCoastSec = 0.4f;
    // Time constant (seconds) of the φ̇ decay once past HingeCoastSec.
    private const float HingeCoastDecayTau = 0.35f;
    // Bound visual extrapolation around the last trusted measurement. This keeps
    // the useful low-latency prediction while preventing a stale learned rate
    // from running the displayed arm to a joint limit during a detection gap.
    public const float DefaultMaxVisualPredictionLeadDeg = 10f;
    // Settable so the lag A/B test (VisionLagRecorder) can loosen the bound live and
    // measure the lag-vs-overshoot trade-off without a rebuild. Defaults to the
    // shipped constant.
    public float MaxVisualPredictionLeadDeg { get; set; } = DefaultMaxVisualPredictionLeadDeg;
    private const float VisualMotionDeadbandDeg = 2f;
    /// <summary>
    /// Optional smoothing of visual hinge measurements before they reach the filter
    /// (null = off). Without it the 2° motion deadband below sits inside the network's
    /// ±5° frame-to-frame noise, so on a STILL arm almost every noisy step is taken as
    /// motion and extrapolated up to MaxVisualPredictionLeadDeg — measured on device
    /// 2026-10-04 as ±11° displayed wobble from ±5° raw noise. Smoothed input keeps
    /// still-arm deltas inside the deadband while fast motion passes through. Lives here,
    /// not in KalmanPoseFusion, so GeometryReplaySelfTest exercises the same code.
    /// </summary>
    public OneEuroFilter VisualHingePrefilter;

    private float _lastVisualHingeMeasurement;
    private float _lastVisualMeasurementTime;
    private float _visualPredictionRate;
    private int _visualMotionDirection;
    private int _pendingVisualDirection;
    private bool _hasVisualHingeMeasurement;

    // ── Clock ────────────────────────────────────────────────────
    //
    // Null everywhere in normal operation, where Now is exactly Time.time. The
    // offline replay harness sets it to the capture timestamp of the frame being
    // replayed so the filter's own time-dependent behaviour — the coast window, the
    // measurement-rate estimate behind the visual prediction — is exercised at the
    // rate the device saw, not at editor wall-clock.
    public System.Func<float> Clock;
    private float Now => Clock != null ? Clock() : Time.time;

    // ── Public properties ────────────────────────────────────────

    public bool IsInitialised => _initialised;

    public Vector3 Position => new Vector3(_x[IDX_PX], _x[IDX_PY], _x[IDX_PZ]);

    public Quaternion Rotation
    {
        get
        {
            Quaternion deltaQ = QuaternionFromAngleAxisDeg(
                new Vector3(_x[IDX_DT1], _x[IDX_DT2], _x[IDX_DT3]));
            return _qRef * deltaQ;
        }
    }

    public float HingeAngle     => _x[IDX_PHI];
    public float HingeVelocity  => _x[IDX_PHI_DOT];

    public Vector3 DeltaTheta => new Vector3(_x[IDX_DT1], _x[IDX_DT2], _x[IDX_DT3]);

    public float GetCovariance(int i, int j) => _P[i, j];

    /// <summary>Read-only access to the state vector for debugging.</summary>
    public float[] StateVector => (float[])_x.Clone();

    /// <summary>Read-only access to the covariance matrix for debugging.</summary>
    public float[,] CovarianceMatrix
    {
        get
        {
            float[,] copy = new float[STATE_DIM, STATE_DIM];
            Array.Copy(_P, copy, _P.Length);
            return copy;
        }
    }

    // ── Initialisation ───────────────────────────────────────────

    /// <summary>
    /// Initialise the EKF with the anchor pose and uncertainty.
    /// </summary>
    /// <param name="worldPos">Anchor world position.</param>
    /// <param name="worldRot">Anchor world rotation (becomes q_ref).</param>
    /// <param name="hingeAngle">Initial hinge angle (degrees).</param>
    /// <param name="initPosStd">Initial position uncertainty (m).</param>
    /// <param name="initRotStdDeg">Initial rotation uncertainty (degrees).</param>
    /// <param name="initHingeStdDeg">Initial hinge angle uncertainty (degrees).</param>
    /// <param name="initHingeRateStd">Initial hinge velocity uncertainty (deg/s).</param>
    public void Initialize(
        Vector3 worldPos, Quaternion worldRot, float hingeAngle,
        float initPosStd, float initRotStdDeg, float initHingeStdDeg, float initHingeRateStd)
    {
        _x[IDX_PX]      = worldPos.x;
        _x[IDX_PY]      = worldPos.y;
        _x[IDX_PZ]      = worldPos.z;
        _x[IDX_DT1]     = 0f;
        _x[IDX_DT2]     = 0f;
        _x[IDX_DT3]     = 0f;
        _x[IDX_PHI]     = hingeAngle;
        _x[IDX_PHI_DOT] = 0f;

        _qRef = worldRot;

        // Initial covariance — diagonal
        for (int i = 0; i < STATE_DIM; i++)
            for (int j = 0; j < STATE_DIM; j++)
                _P[i, j] = 0f;

        _P[IDX_PX, IDX_PX] = _P[IDX_PY, IDX_PY] = _P[IDX_PZ, IDX_PZ]
            = initPosStd * initPosStd;
        _P[IDX_DT1, IDX_DT1] = _P[IDX_DT2, IDX_DT2] = _P[IDX_DT3, IDX_DT3]
            = initRotStdDeg * initRotStdDeg;
        _P[IDX_PHI, IDX_PHI]
            = initHingeStdDeg * initHingeStdDeg;
        _P[IDX_PHI_DOT, IDX_PHI_DOT]
            = initHingeRateStd * initHingeRateStd;

        _initialised     = true;
        _lastPredictTime = Now;
        _lastVisualHingeTime = -1f;
        _consecHingeInnovRejects = 0;
        _lastVisualHingeMeasurement = hingeAngle;
        _lastVisualMeasurementTime = -1f;
        _visualPredictionRate = 0f;
        _visualMotionDirection = 0;
        _pendingVisualDirection = 0;
        _hasVisualHingeMeasurement = false;
        VisualHingePrefilter?.Reset();

        Debug.Log($"[ErrorStateEKF] Initialised. " +
            $"pos=({worldPos.x:F3},{worldPos.y:F3},{worldPos.z:F3}), " +
            $"hinge={hingeAngle:F1}°, " +
            $"σ_pos={initPosStd:F3}m, σ_rot={initRotStdDeg:F1}°, σ_hinge={initHingeStdDeg:F1}°");
    }

    /// <summary>Reset the EKF (re-initialisation needed before next use).</summary>
    public void Reset()
    {
        _initialised = false;
        Array.Clear(_x, 0, STATE_DIM);
        Array.Clear(_P, 0, STATE_DIM * STATE_DIM);
        _qRef = Quaternion.identity;
        _lastVisualHingeTime = -1f;
        _consecHingeInnovRejects = 0;
        _lastVisualMeasurementTime = -1f;
        _visualPredictionRate = 0f;
        _visualMotionDirection = 0;
        _pendingVisualDirection = 0;
        _hasVisualHingeMeasurement = false;
        VisualHingePrefilter?.Reset();
    }

    // ══════════════════════════════════════════════════════════════
    // ── Predict step ──────────────────────────────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Time-update (prediction).  Propagates the state and covariance forward
    /// by dt seconds using the dynamics model.
    ///
    /// Dynamics:
    ///   Position:     constant (random walk, process noise only)
    ///   δθ:           constant (random walk, process noise only)
    ///   Hinge:        constant-velocity:  φ  += φ̇·Δt
    ///                                      φ̇ unchanged
    ///   F = [I₃,  0,   0,    0 ]
    ///       [ 0,  I₃,  0,    0 ]
    ///       [ 0,   0,  1,   Δt ]
    ///       [ 0,   0,  0,   1  ]
    /// </summary>
    /// <param name="dt">Time step (seconds).</param>
    /// <param name="sigmaPosWalk">Position random walk noise (m/s^0.5).</param>
    /// <param name="sigmaRotWalkDeg">δθ random walk noise (deg/s^0.5).</param>
    /// <param name="sigmaHingeAccelDeg">Hinge white-noise acceleration (deg/s^1.5).</param>
    public void Predict(float dt, float sigmaPosWalk, float sigmaRotWalkDeg, float sigmaHingeAccelDeg)
    {
        if (!_initialised) return;
        if (dt <= 0f) return;

        // ── State propagation ─────────────────────────────────
        // Decay φ̇ once the last hinge measurement is older than one measurement
        // interval. Without this the constant-velocity model extrapolates a
        // (possibly saturated) rate for seconds at a time — with vision at
        // ~5–6 Hz and ~78 % of frames gated out, that is the normal case, and it
        // drove φ to the -140°/0° joint limits for most of the 2026-08-10 session.
        if (_lastVisualHingeTime > 0f
            && Now - _lastVisualHingeTime > HingeCoastSec)
        {
            _x[IDX_PHI_DOT] *= Mathf.Exp(-dt / HingeCoastDecayTau);
        }

        _x[IDX_PHI] += _x[IDX_PHI_DOT] * dt;

        if (_hasVisualHingeMeasurement)
        {
            float lead = _x[IDX_PHI] - _lastVisualHingeMeasurement;
            if (Mathf.Abs(lead) > MaxVisualPredictionLeadDeg)
            {
                _x[IDX_PHI] = _lastVisualHingeMeasurement
                    + Mathf.Sign(lead) * MaxVisualPredictionLeadDeg;

                // Stop only motion that would continue farther beyond the bound.
                // A following trusted measurement can immediately establish a new
                // rate, while a stale measurement cannot accumulate more overshoot.
                if (Mathf.Sign(_x[IDX_PHI_DOT]) == Mathf.Sign(lead))
                    _x[IDX_PHI_DOT] = 0f;
            }
        }

        // ── Build F (8×8) ─────────────────────────────────────
        // Identity except F[φ, φ̇] = dt
        float[,] F = Identity8();

        // ── Build Q = G·Q_diag·Gᵀ ─────────────────────────────
        // Position noise: σ²·dt  (random walk)
        float qPos = sigmaPosWalk * sigmaPosWalk * dt;
        if (qPos < 0f) qPos = 0f;

        // δθ noise: σ²·dt
        float qRot = sigmaRotWalkDeg * sigmaRotWalkDeg * dt;
        if (qRot < 0f) qRot = 0f;

        // Hinge constant-velocity noise (piecewise white-noise acceleration):
        // Q_hinge = σ_a² * [[Δt³/3,  Δt²/2],
        //                   [Δt²/2,   Δt  ]]
        float dt2 = dt * dt;
        float dt3 = dt2 * dt;
        float sa2 = sigmaHingeAccelDeg * sigmaHingeAccelDeg;
        float qHingePhi    = sa2 * dt3 / 3f;
        float qHingePhiDot = sa2 * dt;
        float qHingeCross  = sa2 * dt2 / 2f;

        // ── P⁻ = F·P·Fᵀ + Q ──────────────────────────────────
        // Since F is identity (except hinge), F·P·Fᵀ = P for all but hinge rows
        // The hinge covariance transforms as:
        //   P[6,6] += 2·dt·P[6,7] + dt²·P[7,7]
        //   P[6,7] += dt·P[7,7]
        //   P[7,6] = P[6,7]
        //   P[7,7] unchanged

        // Update hinge cross-terms due to F propagation
        float oldP67 = _P[IDX_PHI, IDX_PHI_DOT];
        float oldP77 = _P[IDX_PHI_DOT, IDX_PHI_DOT];

        _P[IDX_PHI, IDX_PHI]         += 2f * dt * oldP67 + dt2 * oldP77;
        _P[IDX_PHI, IDX_PHI_DOT]     += dt * oldP77;
        _P[IDX_PHI_DOT, IDX_PHI]      = _P[IDX_PHI, IDX_PHI_DOT];

        // Add process noise Q
        for (int i = 0; i < 3; i++)
        {
            _P[i, i] += qPos;       // position
            _P[i + 3, i + 3] += qRot; // δθ
        }
        _P[IDX_PHI, IDX_PHI]             += qHingePhi;
        _P[IDX_PHI_DOT, IDX_PHI_DOT]     += qHingePhiDot;
        _P[IDX_PHI, IDX_PHI_DOT]         += qHingeCross;
        _P[IDX_PHI_DOT, IDX_PHI]         += qHingeCross;

        // WI-6(3): Cap hinge covariance growth so a few blind frames can't push it
        // to millions (prevents the 3M+ blowups seen with visLock=False).
        // Lowered from 5000→400 (≈70°→20° std) to prevent measurement-overwrite
        // when visual updates are sparse.  A 20° std still gives reasonable
        // Kalman gain (~0.75 with visualHingeNoiseStd=0.2) for filtering.
        const float maxHingeCov = 400f;  // ~20° std
        const float maxHingeRateCov = 10000f; // ~100°/s std
        _P[IDX_PHI, IDX_PHI]     = Mathf.Min(_P[IDX_PHI, IDX_PHI],         maxHingeCov);
        _P[IDX_PHI_DOT, IDX_PHI_DOT] = Mathf.Min(_P[IDX_PHI_DOT, IDX_PHI_DOT], maxHingeRateCov);

        _lastPredictTime += dt;
    }

    // ══════════════════════════════════════════════════════════════
    // ── BLE hinge measurement update ──────────────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Update the EKF with a BLE hinge-angle measurement.
    /// H = [0₆, 1, 0]  — observes φ directly.
    ///
    /// If the measurement timestamp differs from the EKF's last predict
    /// time, the caller should Predict() to the measurement time first.
    /// </summary>
    /// <param name="phiDeg">Measured hinge angle (degrees).</param>
    /// <param name="sigmaBleDeg">BLE measurement standard deviation (degrees).</param>
    public void UpdateBLE(float phiDeg, float sigmaBleDeg)
    {
        if (!_initialised) return;
        ApplyHingeAngleMeasurement(phiDeg, sigmaBleDeg, gateOutliers: false);

        // BLE is now the newest hinge evidence, so the visual lead bound in Predict()
        // must stop anchoring to the last visual angle. While BLE is authoritative,
        // visual updates are skipped and that angle goes stale; the bound then pulled φ
        // back to (stale ± MaxVisualPredictionLeadDeg) on every frame without a BLE
        // packet — the 2026-10-18 log flickered between the true angle and -10.2°.
        _hasVisualHingeMeasurement = false;
        _visualPredictionRate = 0f;
        _visualMotionDirection = 0;
        _pendingVisualDirection = 0;
    }

    // ══════════════════════════════════════════════════════════════
    // ── Visual base measurement update ────────────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Update the EKF with a full 6-DOF visual base measurement.
    /// H = [I₆, 0₆ₓ₂]  — observes position and δθ directly.
    ///
    /// The six measurements are processed sequentially (scalar updates),
    /// which is equivalent to a batch update for diagonal R.
    ///
    /// After the update, the δθ error is injected into q_ref
    /// and reset to zero, keeping the error state small.
    /// The covariance is propagated through the reset.
    /// </summary>
    /// <param name="innovPos">Position innovation (measured — predicted), meters.</param>
    /// <param name="innovDThetaDeg">δθ innovation (measured — predicted), degrees.</param>
    /// <param name="RdiagPos">Measurement noise variance for position (3 values, m²).</param>
    /// <param name="RdiagRot">Measurement noise variance for δθ (3 values, deg²).</param>
    public void UpdateVisualBase(Vector3 innovPos, Vector3 innovDThetaDeg,
        float[] RdiagPos, float[] RdiagRot)
    {
        if (!_initialised) return;

        // ── Sequential scalar Kalman updates for 6 independent measurements ─
        // For each DOF i (0-5):
        //   K = P[:,i] / (P[i,i] + R[i])
        //   x += K * innov[i]
        //   P = P - K·row_i    (Joseph-form covariance update)

        float[] innov = new float[] {
            innovPos.x, innovPos.y, innovPos.z,
            innovDThetaDeg.x, innovDThetaDeg.y, innovDThetaDeg.z
        };

        for (int i = 0; i < 6; i++)
        {
            float ri = i < 3 ? RdiagPos[i] : RdiagRot[i - 3];
            if (ri <= 0f) continue;

            float pii = _P[i, i];
            float invS = 1f / (pii + ri);

            // State update: x[i] += K_i * innov[i],  where K_i = P[i,i] / (P[i,i] + R[i])
            float ki = pii * invS;
            _x[i] += ki * innov[i];

            // Covariance update: P = P - K * row_i
            // K is a column vector: K[j] = P[j,i] * invS
            // row_i is the i-th row of P: row_i[j] = P[i,j]
            // P_new[r,c] = P[r,c] - K[r] * row_i[c] = P[r,c] - P[r,i] * P[i,c] * invS
            for (int r = 0; r < STATE_DIM; r++)
            {
                float kr = _P[r, i] * invS;
                for (int c = 0; c < STATE_DIM; c++)
                    _P[r, c] -= kr * _P[i, c];
            }
        }

        // ── Inject δθ into q_ref and reset δθ state ───────────
        Vector3 dThetaNew = new Vector3(_x[IDX_DT1], _x[IDX_DT2], _x[IDX_DT3]);
        float angleDeg = dThetaNew.magnitude;

        if (angleDeg > 0.001f)
        {
            Quaternion deltaQ = QuaternionFromAngleAxisDeg(dThetaNew);
            _qRef = _qRef * deltaQ;

            // Reset δθ to zero
            _x[IDX_DT1] = 0f;
            _x[IDX_DT2] = 0f;
            _x[IDX_DT3] = 0f;

            // ── Covariance propagation through reset ─────────────
            // J_reset ≈ [I₃,      0,    0, 0]
            //            [ 0, R_reset,    0, 0]
            //            [ 0,      0,    1, 0]
            //            [ 0,      0,    0, 1]
            // where R_reset = I - ½[δθ_rad]×  (for small δθ)
            ApplyCovarianceReset(dThetaNew);
        }
    }

    /// <summary>
    /// Propagate the covariance matrix through the δθ injection/reset.
    /// J_reset = diag(I₃, R_reset, I₂) where R_reset = I - ½[δθ]×
    /// for a small-angle reset, or the exact Jacobian of the composition
    /// for larger angles.
    /// </summary>
    private void ApplyCovarianceReset(Vector3 dThetaDeg)
    {
        // Convert to radians for the skew matrix computation
        float angleDeg = dThetaDeg.magnitude;
        if (angleDeg < 0.001f) return; // negligible — covariance unchanged

        // Build I - ½[δθ_rad]×
        Vector3 dtRad = dThetaDeg * Mathf.Deg2Rad;
        float half = 0.5f;

        // R_reset = [[  1,   ½·θz,  -½·θy],
        //            [-½·θz,  1,    ½·θx],
        //            [ ½·θy, -½·θx,   1  ]]
        float[,] R = new float[3, 3];
        R[0, 0] = 1f;          R[0, 1] =  half * dtRad.z; R[0, 2] = -half * dtRad.y;
        R[1, 0] = -half * dtRad.z; R[1, 1] = 1f;           R[1, 2] =  half * dtRad.x;
        R[2, 0] =  half * dtRad.y; R[2, 1] = -half * dtRad.x;  R[2, 2] = 1f;

        // Apply to covariance rows/columns 3-5:
        // P[3:5, 3:5] = R · P[3:5, 3:5] · Rᵀ
        // P[3:5, j]    = R · P[3:5, j]    for j ∉ [3,5]
        // P[i, 3:5]    = P[i, 3:5] · Rᵀ  for i ∉ [3,5]
        
        float[,] Pnew = new float[STATE_DIM, STATE_DIM];
        Array.Copy(_P, Pnew, STATE_DIM * STATE_DIM);

        // Block [3-5, 3-5]: R · P_blk · Rᵀ
        float[,] Pblk = new float[3, 3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                Pblk[r, c] = _P[IDX_DT1 + r, IDX_DT1 + c];

        // temp = P_blk · Rᵀ
        float[,] temp = new float[3, 3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++)
                    temp[r, c] += Pblk[r, k] * R[c, k]; // Rᵀ[k,c] = R[c,k]

        // result = R · temp
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
            {
                float sum = 0f;
                for (int k = 0; k < 3; k++)
                    sum += R[r, k] * temp[k, c];
                Pnew[IDX_DT1 + r, IDX_DT1 + c] = sum;
            }

        // Blocks [3-5, other]: R · P[3-5, j]
        for (int j = 0; j < STATE_DIM; j++)
        {
            if (j >= IDX_DT1 && j <= IDX_DT3) continue;

            float v0 = _P[IDX_DT1, j];
            float v1 = _P[IDX_DT2, j];
            float v2 = _P[IDX_DT3, j];

            Pnew[IDX_DT1, j] = R[0, 0] * v0 + R[0, 1] * v1 + R[0, 2] * v2;
            Pnew[IDX_DT2, j] = R[1, 0] * v0 + R[1, 1] * v1 + R[1, 2] * v2;
            Pnew[IDX_DT3, j] = R[2, 0] * v0 + R[2, 1] * v1 + R[2, 2] * v2;

            // Symmetric: P[j, 3-5] = P[3-5, j]ᵀ but since we're doing R·P,
            // and R is approx I for small angles, keep the transposed copy
            Pnew[j, IDX_DT1] = Pnew[IDX_DT1, j];
            Pnew[j, IDX_DT2] = Pnew[IDX_DT2, j];
            Pnew[j, IDX_DT3] = Pnew[IDX_DT3, j];
        }

        Array.Copy(Pnew, _P, STATE_DIM * STATE_DIM);
    }

    // ══════════════════════════════════════════════════════════════
    // ── Visual hinge measurement update ───────────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Update the EKF with a visual hinge-angle measurement.
    /// H = [0₆, 1, 0]  — observes φ directly (same as BLE update,
    /// but typically with different noise characteristics).
    /// </summary>
    /// <param name="phiDeg">Measured hinge angle (degrees).</param>
    /// <param name="sigmaHingeDeg">Visual hinge measurement standard deviation (degrees).</param>
    /// <param name="measurementLatencySec">Seconds between the camera frame this angle was
    /// measured from and now. The measurement is applied retroactively at the capture
    /// instant; pass 0 only when the measurement really is current.</param>
    public bool UpdateVisualHinge(float phiDeg, float sigmaHingeDeg, float measurementLatencySec = 0f)
    {
        if (!_initialised) return false;
        float now = Now;
        // Timestamped at capture so variable pipeline latency doesn't distort the
        // filter's notion of speed.
        if (VisualHingePrefilter != null)
            phiDeg = VisualHingePrefilter.Filter(phiDeg,
                now - Mathf.Clamp(measurementLatencySec, 0f, MaxMeasurementLatencySec));
        bool hadPreviousMeasurement = _hasVisualHingeMeasurement;
        float previousMeasurement = _lastVisualHingeMeasurement;
        float measurementDt = _lastVisualMeasurementTime > 0f
            ? Mathf.Clamp(now - _lastVisualMeasurementTime, 0.05f, 1f)
            : 0.25f;

        if (!ApplyHingeAngleMeasurement(phiDeg, sigmaHingeDeg, gateOutliers: true, measurementLatencySec))
            return false;

        if (hadPreviousMeasurement)
        {
            float measurementDelta = phiDeg - previousMeasurement;
            int measuredDirection = Mathf.Abs(measurementDelta) > VisualMotionDeadbandDeg
                ? (int)Mathf.Sign(measurementDelta)
                : 0;

            if (measuredDirection == 0)
            {
                // Stable keypoints should hold the angle, not turn sub-degree
                // measurement noise into alternating predictive motion.
                _visualPredictionRate = 0f;
                _visualMotionDirection = 0;
                _pendingVisualDirection = 0;
            }
            else if (_visualMotionDirection == 0 || measuredDirection == _visualMotionDirection)
            {
                float measuredRate = Mathf.Clamp(
                    measurementDelta / measurementDt,
                    -MaxVisualPredictionRateDegPerSec,
                    MaxVisualPredictionRateDegPerSec);
                _visualPredictionRate = _visualMotionDirection == measuredDirection
                    ? Mathf.Lerp(_visualPredictionRate, measuredRate, 0.5f)
                    : measuredRate;
                _visualMotionDirection = measuredDirection;
                _pendingVisualDirection = 0;
            }
            else if (_pendingVisualDirection == measuredDirection)
            {
                // A real reversal persists. Confirm it on the second trusted
                // sample before extrapolating in the opposite direction.
                _visualPredictionRate = Mathf.Clamp(
                    measurementDelta / measurementDt,
                    -MaxVisualPredictionRateDegPerSec,
                    MaxVisualPredictionRateDegPerSec);
                _visualMotionDirection = measuredDirection;
                _pendingVisualDirection = 0;
            }
            else
            {
                // One opposite delta is usually measurement jitter or EKF
                // correction. Apply the measured angle, but do not predict it.
                _visualPredictionRate = 0f;
                _pendingVisualDirection = measuredDirection;
            }
        }
        else
        {
            _visualPredictionRate = 0f;
            _visualMotionDirection = 0;
            _pendingVisualDirection = 0;
        }

        // Override the very reactive covariance-derived rate with the confirmed
        // visual trend. The angle remains the EKF result; only extrapolation is
        // made resistant to one-frame direction changes.
        _x[IDX_PHI_DOT] = _visualPredictionRate;
        _lastVisualHingeMeasurement = phiDeg;
        _lastVisualMeasurementTime = now;
        _hasVisualHingeMeasurement = true;
        return true;
    }

    /// <summary>
    /// Shared φ measurement update for BLE and visual. Observes H=[0…0,1,0]
    /// on the (φ, φ̇) constant-velocity pair — updates BOTH angle and rate.
    ///
    /// Prior bug: only φ was corrected, so φ̇ stayed 0 forever (log: φ̇=0.0°/s).
    /// Prediction never anticipated motion, and every real snap looked like an
    /// NIS outlier → avatar lagged while keypoints tracked.
    /// </summary>
    private bool ApplyHingeAngleMeasurement(float phiDeg, float sigmaHingeDeg, bool gateOutliers,
        float measurementLatencySec = 0f)
    {
        float now = Now;
        float dt = _lastVisualHingeTime > 0f ? now - _lastVisualHingeTime : 0.25f;
        dt = Mathf.Clamp(dt, 0.05f, 1.0f);

        // ── Retrodict to the capture instant ────────────────────
        // The measurement describes the arm as it was `measurementLatencySec` ago
        // (camera exposure → CPU readback → inference → estimator ≈ 179 ms on device).
        // Differencing it against the CURRENT state makes the innovation contain the
        // motion that happened during that latency — at the ~100°/s sweeps in the logs
        // that is ~18° of bias whose SIGN follows the sweep direction, which is exactly
        // the shape of a systematic error that no amount of R tuning removes.
        //
        // Under the constant-velocity φ model, retrodiction is φ(t−L) = φ − φ̇·L. The
        // correction is then applied to the current state (a full backward-smoothing
        // pass would also re-propagate P; for L ≪ the state's correlation time the
        // dominant term is this innovation shift).
        float latency = Mathf.Clamp(measurementLatencySec, 0f, MaxMeasurementLatencySec);
        float phiAtCapture = _x[IDX_PHI] - _x[IDX_PHI_DOT] * latency;

        float innov = phiDeg - phiAtCapture;

        float p66 = _P[IDX_PHI, IDX_PHI];
        float p76 = _P[IDX_PHI_DOT, IDX_PHI];
        float r = sigmaHingeDeg * sigmaHingeDeg;
        // The retrodiction is itself uncertain: its error is φ̇'s error scaled by the
        // latency. Charge that to the measurement so the NIS gate stays calibrated
        // instead of rejecting good frames whenever the rate estimate is still loose.
        r += _P[IDX_PHI_DOT, IDX_PHI_DOT] * latency * latency;
        float s = p66 + r;
        if (s < 1e-6f) s = 1e-6f;

        if (gateOutliers)
        {
            // Classical 3σ NIS, OR human snap envelope (−50→50° in 1 s ≈ 100°/s).
            // A locked filter with small P used to reject real ~25°/frame jumps;
            // the envelope lets those through while still blocking impossible leaps.
            float nisLimit = HingeNisGate * s;
            float snapLimit = MaxHingeSnapDegPerSec * dt;
            // Also credit the CV prediction: residual vs predicted motion.
            float motionResidual = innov - _x[IDX_PHI_DOT] * dt;
            float snapEnvelope = snapLimit + 3f * Mathf.Sqrt(s);
            bool nisFail = innov * innov > nisLimit
                && motionResidual * motionResidual > nisLimit
                && Mathf.Abs(innov) > snapEnvelope;

            if (nisFail && _consecHingeInnovRejects < MaxConsecHingeRejects)
            {
                _consecHingeInnovRejects++;
                return false;
            }
            _consecHingeInnovRejects = 0;
        }

        float invS = 1f / s;
        float kPhi = p66 * invS;
        float kDot = p76 * invS;

        _x[IDX_PHI]     += kPhi * innov;
        _x[IDX_PHI_DOT] += kDot * innov;

        // When cross-covariance is still tiny (cold start / after clamp), the
        // Kalman gain can't learn rate — seed φ̇ from the finite difference so
        // the next Predict() anticipates the snap.
        //
        // Only seed from a PLAUSIBLE innovation. This bypasses the Kalman gain
        // entirely, so an accepted outlier (the NIS gate force-accepts every
        // MaxConsecHingeRejects+1'th one) used to hard-set φ̇ = innov/dt, which
        // saturated at ±180°/s and then free-ran φ into the joint limit during
        // the next blind interval — the -140°/0° flapping in the 2026-08-10 log.
        if (Mathf.Abs(kDot) < 0.05f && dt > 0.05f && Mathf.Abs(innov) <= MaxSeedInnovDeg)
            _x[IDX_PHI_DOT] = innov / dt;

        // Cap rate to the snap envelope so a single bad detect can't wind φ̇ up.
        _x[IDX_PHI_DOT] = Mathf.Clamp(_x[IDX_PHI_DOT], -MaxHingeSnapDegPerSec, MaxHingeSnapDegPerSec);

        // Covariance: P ← P − K·row_φ  (H = e_φ)
        //
        // The φ row must be snapshotted first. Updating in place overwrites
        // _P[IDX_PHI, ·] when row == IDX_PHI (6), so row 7 (φ̇) — processed
        // after it — subtracted against an already-scaled row. That corrupted
        // P[φ̇,φ̇], which the constant-velocity propagation in Predict() then
        // pumped back into P[φ,φ] until the variance went negative and ran
        // away to -Infinity. Once that happened s = p66 + r flipped sign, the
        // gain inverted, and φ stuck hard at the ClampHinge boundary (-140°)
        // while the estimator was still emitting sane -51°..-84° values.
        for (int col = 0; col < STATE_DIM; col++)
            _rowPhiScratch[col] = _P[IDX_PHI, col];

        for (int row = 0; row < STATE_DIM; row++)
        {
            float kr = _P[row, IDX_PHI] * invS;
            for (int col = 0; col < STATE_DIM; col++)
                _P[row, col] -= kr * _rowPhiScratch[col];
        }

        // Re-symmetrise and floor the diagonal. A covariance update can only
        // shrink variance; numerically it can still drift slightly negative,
        // and a negative diagonal is what let the divergence above escalate.
        for (int i = 0; i < STATE_DIM; i++)
        {
            for (int j = i + 1; j < STATE_DIM; j++)
            {
                float sym = 0.5f * (_P[i, j] + _P[j, i]);
                _P[i, j] = _P[j, i] = sym;
            }
            if (!(_P[i, i] > MinVariance))
                _P[i, i] = MinVariance;
        }

        _lastVisualHingeTime = now;
        return true;
    }

    // ══════════════════════════════════════════════════════════════
    // ── Covariance clamping (anti-drift safety) ────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Clamp the position estimate relative to an anchor, and zero
    /// cross-covariances between position and other DOFs if the
    /// position hits the boundary.  Acts as a hard safety clamp
    /// when visual tracking drifts beyond a safe radius.
    /// </summary>
    /// <param name="anchorPos">Anchor position (world frame).</param>
    /// <param name="maxRadius">Maximum allowed distance from anchor (metres).</param>
    public void ClampPositionToAnchor(Vector3 anchorPos, float maxRadius)
    {
        if (maxRadius <= 0f) return;

        Vector3 drift = Position - anchorPos;
        float dist = drift.magnitude;

        if (dist > maxRadius)
        {
            Vector3 clamped = anchorPos + drift.normalized * maxRadius;
            _x[IDX_PX] = clamped.x;
            _x[IDX_PY] = clamped.y;
            _x[IDX_PZ] = clamped.z;

            // Zero cross-covariances between position and rotation/velocity
            // to prevent the clamp from artificially rotating the estimate.
            for (int i = 0; i < 3; i++)
                for (int j = 3; j < STATE_DIM; j++)
                    _P[i, j] = _P[j, i] = 0f;
        }
    }

    // ══════════════════════════════════════════════════════════════
    // ── Rotation anchor clamp (WI-2) ──────────────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Clamp the rotation estimate relative to an anchor rotation, and zero
    /// cross-covariances between δθ and other DOFs if the rotation hits the boundary.
    /// Prevents unbounded yaw/roll/pitch drift when visual lock is intermittent.
    /// </summary>
    /// <param name="anchorRot">Anchor rotation (world frame, from spatial anchor).</param>
    /// <param name="maxAngleDeg">Maximum allowed angular deviation from anchor (degrees).</param>
    public void ClampRotationToAnchor(Quaternion anchorRot, float maxAngleDeg)
    {
        if (maxAngleDeg <= 0f) return;

        Quaternion currentRot = Rotation; // q_ref * δq
        float angleDeg = Quaternion.Angle(currentRot, anchorRot);

        if (angleDeg > maxAngleDeg)
        {
            // Clamp to maxAngleDeg from anchor
            Quaternion clamped = Quaternion.Slerp(anchorRot, currentRot, maxAngleDeg / angleDeg);

            // Update q_ref and reset δθ
            _qRef = clamped;
            _x[IDX_DT1] = 0f;
            _x[IDX_DT2] = 0f;
            _x[IDX_DT3] = 0f;

            // Zero cross-covariances between δθ and position/hinge
            for (int i = IDX_DT1; i <= IDX_DT3; i++)
                for (int j = 0; j < STATE_DIM; j++)
                    if (j < IDX_DT1 || j > IDX_DT3)
                        _P[i, j] = _P[j, i] = 0f;
        }
    }

    // ══════════════════════════════════════════════════════════════
    // ── Rotation leak (low-confidence safety) ─────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Slowly slerp q_ref toward the anchor rotation without touching hinge state
    /// or covariance.  Replaces the destructive Reset()+Initialize() pattern that
    /// wiped filter memory during low-confidence periods.
    /// </summary>
    /// <param name="anchorRot">Anchor rotation to leak toward.</param>
    /// <param name="alpha">Interpolation fraction per call (e.g. 0.02).</param>
    public void LeakRotationTowardAnchor(Quaternion anchorRot, float alpha)
    {
        if (!_initialised) return;
        if (alpha <= 0f)   return;

        float clampedAlpha = Mathf.Clamp01(alpha);
        _qRef = Quaternion.Slerp(_qRef, anchorRot, clampedAlpha);

        // Reset δθ since q_ref absorbed the leak
        _x[IDX_DT1] = 0f;
        _x[IDX_DT2] = 0f;
        _x[IDX_DT3] = 0f;
    }

    // ══════════════════════════════════════════════════════════════
    // ── Hinge clamp (physical range safety) ────────────────────
    // ══════════════════════════════════════════════════════════════

    /// <summary>
    /// Clamp the hinge angle estimate to a physically plausible range.
    /// Mirrors the existing ClampPositionToAnchor pattern.
    /// </summary>
    /// <param name="minDeg">Minimum allowed hinge angle (degrees).</param>
    /// <param name="maxDeg">Maximum allowed hinge angle (degrees).</param>
    public void ClampHinge(float minDeg, float maxDeg)
    {
        if (!_initialised) return;
        if (minDeg >= maxDeg) return;

        float clamped = Mathf.Clamp(_x[IDX_PHI], minDeg, maxDeg);
        if (clamped != _x[IDX_PHI])
        {
            _x[IDX_PHI]     = clamped;
            _x[IDX_PHI_DOT] = 0f;

            // Zero cross-covariances between hinge and other DOFs
            for (int j = 0; j < STATE_DIM; j++)
            {
                if (j != IDX_PHI && j != IDX_PHI_DOT)
                    _P[IDX_PHI, j] = _P[j, IDX_PHI] = 0f;
            }
            const float resetVar = 400f; // re-inject some hinge uncertainty after clamp
            _P[IDX_PHI, IDX_PHI] = resetVar;
            _P[IDX_PHI, IDX_PHI_DOT] = _P[IDX_PHI_DOT, IDX_PHI] = 0f;
        }
    }

    // ── Helpers ──────────────────────────────────────────────────

    private static float[,] Identity8()
    {
        float[,] I = new float[STATE_DIM, STATE_DIM];
        for (int i = 0; i < STATE_DIM; i++)
            I[i, i] = 1f;
        return I;
    }

    /// <summary>
    /// Convert angle-axis representation (degrees) to a quaternion.
    /// </summary>
    private static Quaternion QuaternionFromAngleAxisDeg(Vector3 anglesDeg)
    {
        float angleDeg = anglesDeg.magnitude;
        if (angleDeg < 0.001f) return Quaternion.identity;

        Vector3 axis = anglesDeg / angleDeg;
        return Quaternion.AngleAxis(angleDeg, axis);
    }
}
