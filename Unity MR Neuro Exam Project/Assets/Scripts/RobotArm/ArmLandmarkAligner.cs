// ──────────────────────────────────────────────────────────────
// ArmLandmarkAligner.cs
// Quick two-point alignment of the robot arm. In calibration mode, touch the
// back of the elbow with the LEFT controller and the top corner of the wrist
// with the RIGHT, then hold BOTH triggers for a second:
//   • the arm scale (Scale slider) is set from the measured elbow→wrist distance,
//   • the four corner anchors move rigidly so the arm's elbow and wrist land on
//     the two touched points (position + yaw; the base is assumed level),
//   • the display offsets are cleared so the splat shows the physical arm, and
//   • everything is saved like a normal "Calibration Done".
//
// Hold the forearm near 90° (horizontal) when capturing. At full extension the
// forearm hangs almost vertically, so the two points barely constrain yaw; the
// aligner then keeps the current yaw and says so.
//
// Gestures (calibration mode only, all with both triggers held ~1 s):
//   both triggers                      → ALIGN
//   both triggers + right stick UP     → TEACH: record where the two landmarks
//                                        are on the arm, from the current
//                                        (already aligned) arm. Run once after
//                                        a careful alignment if the default
//                                        landmark positions do not match the
//                                        spots you touch.
//   both triggers + right stick LEFT   → UNDO the last ALIGN (anchors, scale and
//                                        display offsets go back to what they were)
//   both triggers + right stick DOWN   → PROBE TIP: then pivot the RIGHT
//                                        controller about its tip on a fixed
//                                        point for 5 s; solves where the
//                                        touching point is on the controller.
// ──────────────────────────────────────────────────────────────

using System.Collections.Generic;
using System.Globalization;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;

public class ArmLandmarkAligner : MonoBehaviour
{
    // ── Landmarks ───────────────────────────────────────────────
    [Header("Landmarks (geometry-base local units, forearm at 0°)")]
    [Tooltip("Back of the elbow (olecranon side) in GaussianSplatArm local units with the forearm at 0°. " +
             "The hinge axis is local X through the origin; 0.30 units ≈ 4 cm at scale 0.139. " +
             "Estimated, not measured: use TEACH once to record the real spot.")]
    public Vector3 elbowLandmarkLocal = new Vector3(0f, 0f, -0.30f);
    [Tooltip("True when the elbow landmark sits on the forearm and turns with the hinge.")]
    public bool elbowRotatesWithForearm = true;

    [Tooltip("Top corner of the wrist, same frame. Default = the forearm_tip keypoint (0.06,-1.66,0.45) " +
             "moved 0.22 units (≈3 cm) to the side that faces up at 90° flexion. Estimated: TEACH it once.")]
    public Vector3 wristLandmarkLocal = new Vector3(0.06f, -1.66f, 0.67f);
    public bool wristRotatesWithForearm = true;

    [Tooltip("Namespaces the taught landmarks and probe tip in PlayerPrefs. Change it when the arm geometry changes.")]
    [SerializeField] private string profile = "final_robot";

    // ── Controllers ─────────────────────────────────────────────
    [Header("Controllers")]
    [Tooltip("Auto-found by name (LeftControllerAnchor) when empty.")]
    public Transform leftController;
    [Tooltip("Auto-found by name (RightControllerAnchor) when empty.")]
    public Transform rightController;
    [Tooltip("Touching point in the RIGHT controller anchor's local frame (m). The left controller uses it mirrored in X. " +
             "Guess until PROBE TIP calibrates it; the yellow sphere shows where it is.")]
    public Vector3 probeTipOffset = new Vector3(0f, -0.01f, 0.05f);
    [Tooltip("LEFT controller on the elbow, RIGHT on the wrist. Off = work out which is which from the current arm position.")]
    public bool leftIsElbow = true;

    // ── Capture ─────────────────────────────────────────────────
    [Header("Capture")]
    public bool requireCalibrationMode = true;
    [Range(0.3f, 3f)] public float holdSeconds = 1.0f;
    [Tooltip("Trailing part of the hold that is averaged (s).")]
    [Range(0.1f, 2f)] public float averageWindowSeconds = 0.5f;
    [Tooltip("Max RMS jitter of either probe during the averaged window (m).")]
    public float maxJitterM = 0.006f;
    [Tooltip("Yaw is solved only when the elbow→wrist direction is at least this horizontal (fraction of its length).")]
    [Range(0.1f, 0.9f)] public float minYawObservability = 0.35f;
    [Tooltip("Reject a capture whose elbow-wrist distance mismatch (after the fit) exceeds this (m).")]
    public float maxResidualM = 0.06f;
    [Tooltip("Reject a fit that would turn the arm by more than this about vertical (deg). A near-180° yaw means the " +
             "controllers were swapped or the arm was approached from the other side.")]
    public float maxYawDeltaDeg = 75f;
    [Tooltip("Reject when the hinge the arm is drawn at (BLE/display) and the hinge implied by the touched points " +
             "differ by more than this (deg). Landmark defaults are known to be ~20° off.")]
    public float maxHingeDisagreementDeg = 35f;
    [Tooltip("Zero the RobotBase and GaussianSplatArm display offsets so the splat shows the aligned physical arm.")]
    public bool clearDisplayOffsets = true;
    public bool saveAfterAlign = true;

    [Header("Probe tip calibration")]
    [Range(2f, 10f)] public float pivotRecordSeconds = 5f;
    [Tooltip("Minimum orientation spread for a usable pivot calibration (deg).")]
    public float pivotMinSpreadDeg = 25f;

    [Header("Guides")]
    public bool showGuides = true;

    // ── Wiring (auto) ───────────────────────────────────────────
    private SpatialAnchorManager _anchors;
    private RobotBaseAnchorTracker _anchorTracker;
    private KalmanPoseFusion _fusion;
    private SparsePoseSolver _geometry;
    private SplatArmOffsetController _armOffsets;
    private TelemetrySplatAvatarController _telemetry;
    private CalibrationToggleManager _toggle;

    private InputAction _leftTrigger, _rightTrigger, _rightStick;

    private enum Gesture { None, Align, Teach, ProbeTip, Undo }
    private Gesture _armed = Gesture.None;
    private float _holdStart;
    private readonly List<(float t, Vector3 l, Vector3 r)> _samples = new List<(float, Vector3, Vector3)>();
    private bool _waitRelease;
    private float _nextResolve;

    private bool _pivotRecording;
    private float _pivotStart;
    private readonly List<(Vector3 p, Quaternion q)> _pivotSamples = new List<(Vector3, Quaternion)>();

    // Pre-ALIGN state for UNDO (in memory only).
    private struct Snapshot
    {
        public bool valid;
        public Vector3 anchorFrom, anchorTo; public Quaternion delta;
        public bool hasArm; public Vector3 armPos, armRot; public float armScale;
        public bool hasTracker; public Vector3 trackerPos, trackerRot;
    }
    private Snapshot _undo;

    private string _status = "";
    private float _statusUntil;

    private Transform _guideRoot, _probeL, _probeR, _markElbow, _markWrist;
    private TextMeshPro _label;

    // ── Bootstrap ───────────────────────────────────────────────
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void AutoCreate()
    {
        if (FindFirstObjectByType<SpatialAnchorManager>() == null) return;
        if (FindFirstObjectByType<SparsePoseSolver>() == null) return;
        if (FindFirstObjectByType<ArmLandmarkAligner>() != null) return;
        new GameObject("ArmLandmarkAligner (two-point arm alignment)").AddComponent<ArmLandmarkAligner>();
    }

    private string Key(string k) => $"MRTrainer.ArmAlign.{profile}.{k}";

    private void Awake()
    {
        _leftTrigger = new InputAction("AlignLeftTrigger", InputActionType.Value, "<XRController>{LeftHand}/{Trigger}");
        _leftTrigger.AddBinding("<XRController>{LeftHand}/trigger");
        _rightTrigger = new InputAction("AlignRightTrigger", InputActionType.Value, "<XRController>{RightHand}/{Trigger}");
        _rightTrigger.AddBinding("<XRController>{RightHand}/trigger");
        _rightStick = new InputAction("AlignRightStick", InputActionType.Value, "<XRController>{RightHand}/{Primary2DAxis}");
        _rightStick.AddBinding("<XRController>{RightHand}/thumbstick");
        LoadPersisted();
    }

    private void OnEnable()
    {
        _leftTrigger.Enable(); _rightTrigger.Enable(); _rightStick.Enable();
        LimbRigManager.LimbChanged += OnLimbChanged;
    }
    private void OnDisable()
    {
        _leftTrigger.Disable(); _rightTrigger.Disable(); _rightStick.Disable();
        LimbRigManager.LimbChanged -= OnLimbChanged;
    }

    // ── Leg mode ────────────────────────────────────────────────
    // When the leg is the tracked limb the same two-trigger gesture fits the LEG: left controller on the back
    // of the heel, right on the tip of the toe (landmarks in hinge/ankle space, from the rig). It never moves
    // the anchors or the arm; the fitted pose/scale goes through LegRigPlacement (fixed relative to the arm).
    [Header("Leg mode")]
    [Tooltip("Max fit error for the ~22 cm leg (the arm's 6 cm would be a 25% error here).")]
    public float legMaxResidualM = 0.03f;
    [Tooltip("Reject when the ankle angle the leg is drawn at and the one implied by the touched points differ by more than this (deg). " +
             "The leg moves over ~60 deg total, so the arm's 35 deg would accept anything.")]
    public float legMaxHingeDisagreementDeg = 20f;
    [Tooltip("Reject a fitted scale outside this ratio of the current leg scale.")]
    public Vector2 legScaleRatioRange = new Vector2(0.5f, 1.5f);
    [Tooltip("Hinge search range (rotation about the hinge axis, deg) when inferring the ankle angle from the points.")]
    public Vector2 legHingeSearchDeg = new Vector2(-60f, 60f);
    [Tooltip("Fallback landmarks used when the leg rig has none (hinge space, splat units; ankle at origin, +Z toes, +Y shank). Estimates: TEACH them.")]
    public Vector3 legHeelDefault = new Vector3(0f, -0.30f, -0.25f);

    private LimbRig _legRig;
    private LegRigPlacement _legPlacement;
    private bool LegMode => LimbRigManager.CurrentLimb == Limb.Leg && LimbRigManager.ActiveRigOrNull != null
                            && LimbRigManager.ActiveRigOrNull.limb == Limb.Leg;

    private struct LegSnapshot { public bool valid; public Vector3 pos; public Quaternion rot; public float scale; public bool hadPlacement; }
    private LegSnapshot _undoLeg;

    private void OnLimbChanged(Limb limb)
    {
        _telemetry = null;
        _legRig = null; _legPlacement = null;
        _armed = Gesture.None; _waitRelease = false; _samples.Clear();
        ResolveReferences();
        if (limb == Limb.Leg) LoadLegLandmarks();
        Debug.Log($"[ArmLandmarkAligner] Limb -> {limb}. telemetry={(_telemetry != null ? _telemetry.name : "NULL")} " +
                  (limb == Limb.Leg && _legRig != null ? $"heel={_legRig.proximalLandmarkLocal.ToString("F3")} toe={_legRig.distalLandmarkLocal.ToString("F3")}" : ""));
    }

    private string LegKey(string k) => $"MRTrainer.ArmAlign.{(_legRig != null && !string.IsNullOrEmpty(_legRig.calibrationProfile) ? _legRig.calibrationProfile : "leg")}.{k}";

    /// <summary>Taught leg landmarks: device prefs > pulled/baked JSON > the rig's authored values > estimates.</summary>
    private void LoadLegLandmarks()
    {
        if (_legRig == null) return;
        if (TryReadVec(LegKey("ElbowLocal"), out var h) && TryReadVec(LegKey("WristLocal"), out var t))
        { _legRig.proximalLandmarkLocal = h; _legRig.distalLandmarkLocal = t; return; }
        var d = LimbCalibrationStore.Load(Limb.Leg);
        if (d != null && d.hasLandmarks && d.proximalLandmark != d.distalLandmark)
        { _legRig.proximalLandmarkLocal = d.proximalLandmark; _legRig.distalLandmarkLocal = d.distalLandmark; return; }
        if (_legRig.proximalLandmarkLocal == _legRig.distalLandmarkLocal)
        {
            // Rig has none: estimate. Toe = the forearm_tip-style keypoint if present, heel = default estimate.
            Vector3 toe = Vector3.zero;
            foreach (var kp in _legRig.keypoints) if (kp.name == "forearm_tip" || kp.name == "forearm_end") toe = kp.localPosition;
            _legRig.proximalLandmarkLocal = legHeelDefault;
            _legRig.distalLandmarkLocal = toe;
            Debug.LogWarning($"[ArmLandmarkAligner] Leg rig has no landmarks; using ESTIMATES heel={legHeelDefault.ToString("F3")} toe={toe.ToString("F3")}. Run TEACH.");
        }
    }

    /// <summary>Hinge rotation (deg) about the rig's hinge axis, read from the hinge transform: what is actually DRAWN.</summary>
    private float LegDrawnHingeDeg(out string source)
    {
        var h = _legRig != null ? _legRig.hingeTransform : null;
        source = "display";
        if (h == null) { source = "none"; return 0f; }
        Vector3 axis = _legRig.hingeLocalAxis.sqrMagnitude > 1e-6f ? _legRig.hingeLocalAxis.normalized : Vector3.right;
        Quaternion q = h.localRotation;
        float a = 2f * Mathf.Atan2(Vector3.Dot(new Vector3(q.x, q.y, q.z), axis), q.w) * Mathf.Rad2Deg;
        if (_telemetry != null) source = _telemetry.HasFreshBleData ? "BLEtelemetry(drawn)" : "display(" + _telemetry.ActiveHingeSource + ")";
        var p = BleHingePredictor.Instance;
        if (p != null && p.IsFresh) source += "+predictor";
        return Mathf.DeltaAngle(0f, a);
    }

    private bool TryGetLegState(out Vector3 pos, out Quaternion rot, out float scale, out string why)
    {
        pos = Vector3.zero; rot = Quaternion.identity; scale = 0f;
        if (_legRig == null || _legPlacement == null) { why = "No leg rig / LegRigPlacement"; return false; }
        pos = _legRig.Base.position; rot = _legRig.Base.rotation;
        scale = _legPlacement.Scale;
        if (scale < 1e-4f) { why = "Leg scale unavailable"; return false; }
        why = null; return true;
    }

    private Landmarks LegLandmarks() =>
        new Landmarks(_legRig.proximalLandmarkLocal, true, _legRig.distalLandmarkLocal, true, _legRig.hingeLocalPivot, _legRig.hingeLocalAxis);

    private void AlignLeg(Vector3 leftPoint, Vector3 rightPoint)
    {
        ResolveReferences();
        if (!TryGetLegState(out var g, out var q, out float s0, out string why)) { SetStatus("LEG ALIGN failed: " + why, 5f); return; }
        float drawn = LegDrawnHingeDeg(out string src);
        var lm = LegLandmarks();
        string hn = _legRig.proximalLandmarkName, tn = _legRig.distalLandmarkName;

        bool okA = Solve(g, q, lm, leftPoint, rightPoint, drawn, minYawObservability, out var a, legHingeSearchDeg.x, legHingeSearchDeg.y);
        bool okB = Solve(g, q, lm, rightPoint, leftPoint, drawn, minYawObservability, out var b, legHingeSearchDeg.x, legHingeSearchDeg.y);
        bool okE = Solve(g, q, lm, leftPoint, rightPoint, null, minYawObservability, out var est, legHingeSearchDeg.x, legHingeSearchDeg.y);
        if (leftIsElbow ? !okA : (!okA && !okB)) { SetStatus("LEG ALIGN failed: " + a.error, 5f); return; }
        float costA = okA ? AssignmentCost(g, q, s0, lm, drawn, leftPoint, rightPoint) : float.PositiveInfinity;
        float costB = okB ? AssignmentCost(g, q, s0, lm, drawn, rightPoint, leftPoint) : float.PositiveInfinity;
        bool useB = !leftIsElbow && costB < costA;
        var sol = useB ? b : a;

        float ratio = sol.scale / s0;
        string summary = $"scale {sol.scale:F4} m/unit ({ratio * 100f:F0}% of {s0:F4}), ankle {drawn:F0}° ({src}), " +
                         $"yaw {(sol.yawSolved ? sol.yawDeltaDeg.ToString("+0.0;-0.0") + "°" : "kept")}, " +
                         $"move {(sol.geometryPos - g).magnitude * 100f:F1} cm, fit err {sol.residualM * 100f:F1} cm";
        Debug.Log($"[ArmLandmarkAligner] LEG ALIGN {hn}={(useB ? "RIGHT" : "LEFT")} (cost {costA:F3}/{costB:F3}) {summary} " +
                  $"estAnkle={(okE ? est.hingeDeg.ToString("F1") : "n/a")} oldPos={g.ToString("F3")} newPos={sol.geometryPos.ToString("F3")} " +
                  $"landmarks {hn}={lm.Elbow.ToString("F3")} {tn}={lm.Wrist.ToString("F3")} rawL={leftPoint.ToString("F3")} rawR={rightPoint.ToString("F3")} " +
                  $"telemetryAngle={(_telemetry != null ? _telemetry.CurrentAngle.ToString("F1") : "n/a")}");

        if (sol.residualM > legMaxResidualM) { SetStatus($"LEG ALIGN rejected: fit err {sol.residualM * 100f:F1} cm - wrong landmarks/ankle? (drawn at {drawn:F0}°)", 6f); return; }
        if (ratio < legScaleRatioRange.x || ratio > legScaleRatioRange.y) { SetStatus($"LEG ALIGN rejected: scale {ratio * 100f:F0}% of current is outside {legScaleRatioRange.x * 100f:F0}-{legScaleRatioRange.y * 100f:F0}%", 6f); return; }
        if (sol.yawSolved && Mathf.Abs(sol.yawDeltaDeg) > maxYawDeltaDeg)
        { SetStatus($"LEG ALIGN rejected: would turn the leg {sol.yawDeltaDeg:F0}° - controllers swapped (LEFT={hn}, RIGHT={tn})?", 6f); return; }
        if (okE && Mathf.Abs(est.hingeDeg - drawn) > legMaxHingeDisagreementDeg)
        { SetStatus($"LEG ALIGN rejected: leg is drawn at {drawn:F0}° ({src}) but your points look like {est.hingeDeg:F0}° - move the real foot to match, or connect BLE", 7f); return; }

        _undoLeg = new LegSnapshot { valid = true, pos = _legPlacement.RelativePosition, rot = _legPlacement.RelativeRotation, scale = _legPlacement.Scale, hadPlacement = _legPlacement.HasPlacement };
        _legPlacement.SetRelativeFromWorld(sol.geometryPos, sol.geometryRot, sol.scale);
        if (saveAfterAlign) LimbCalibrationStore.Save(Limb.Leg, "leg ALIGN");
        SetStatus("LEG ALIGNED: " + summary + "  (undo: both triggers + right stick LEFT)", 8f);
    }

    private void UndoAlignLeg()
    {
        if (!_undoLeg.valid || _legPlacement == null) { SetStatus("UNDO: nothing to undo (only the last leg ALIGN of this run can be undone)", 5f); return; }
        var u = _undoLeg;
        if (u.hadPlacement) _legPlacement.SetRelative(u.pos, u.rot, u.scale);
        if (saveAfterAlign) LimbCalibrationStore.Save(Limb.Leg, "leg UNDO");
        _undoLeg = default;
        Debug.Log($"[ArmLandmarkAligner] LEG UNDO relPos={u.pos.ToString("F3")} scale={u.scale:F4}");
        SetStatus("Leg ALIGN undone", 6f);
    }

    private void TeachLeg(Vector3 leftPoint, Vector3 rightPoint)
    {
        if (!TryGetLegState(out var g, out var q, out float s, out string why)) { SetStatus("TEACH failed: " + why, 5f); return; }
        float hinge = LegDrawnHingeDeg(out string src);
        Vector3 pivot = _legRig.hingeLocalPivot, axis = _legRig.hingeLocalAxis;
        var lm = LegLandmarks();
        bool swap = !leftIsElbow && AssignmentCost(g, q, s, lm, hinge, rightPoint, leftPoint) < AssignmentCost(g, q, s, lm, hinge, leftPoint, rightPoint);
        Vector3 hp = swap ? rightPoint : leftPoint, tp = swap ? leftPoint : rightPoint;
        Vector3 ToLocal(Vector3 world)
        {
            Vector3 local = Quaternion.Inverse(q) * (world - g) / s;
            return pivot + Quaternion.AngleAxis(-hinge, axis.normalized) * (local - pivot);
        }
        Vector3 oldH = _legRig.proximalLandmarkLocal, oldT = _legRig.distalLandmarkLocal;
        _legRig.proximalLandmarkLocal = ToLocal(hp);
        _legRig.distalLandmarkLocal = ToLocal(tp);
        SaveLegPersisted();
        LimbCalibrationStore.Save(Limb.Leg, "leg TEACH");
        Debug.Log($"[ArmLandmarkAligner] LEG TEACH ankle={hinge:F1} ({src}) scale={s:F4} {_legRig.proximalLandmarkName} {oldH.ToString("F3")} -> {_legRig.proximalLandmarkLocal.ToString("F3")} " +
                  $"{_legRig.distalLandmarkName} {oldT.ToString("F3")} -> {_legRig.distalLandmarkLocal.ToString("F3")}");
        SetStatus($"TAUGHT {_legRig.proximalLandmarkName}/{_legRig.distalLandmarkName} (ankle {hinge:F0}°). Moved {(_legRig.proximalLandmarkLocal - oldH).magnitude * s * 100f:F1} / {(_legRig.distalLandmarkLocal - oldT).magnitude * s * 100f:F1} cm", 8f);
    }

    private void SaveLegPersisted()
    {
        WriteVec(LegKey("ElbowLocal"), _legRig.proximalLandmarkLocal);
        WriteVec(LegKey("WristLocal"), _legRig.distalLandmarkLocal);
        WriteVec(Key("ProbeTip"), probeTipOffset);   // controller property: shared with the arm, arm key
        PlayerPrefs.Save();
    }

    private void Start()
    {
        ResolveReferences();
        if (LegMode) LoadLegLandmarks();
        BuildGuides();
        Debug.Log($"[ArmLandmarkAligner] Ready. elbowL={elbowLandmarkLocal.ToString("F3")} (rot={elbowRotatesWithForearm}) " +
                  $"wristL={wristLandmarkLocal.ToString("F3")} (rot={wristRotatesWithForearm}) probeTip={probeTipOffset.ToString("F3")} " +
                  $"controllers L={(leftController != null ? leftController.name : "NULL")} R={(rightController != null ? rightController.name : "NULL")}");
    }

    private void ResolveReferences()
    {
        if (_anchors == null) _anchors = SpatialAnchorManager.Instance != null ? SpatialAnchorManager.Instance : FindFirstObjectByType<SpatialAnchorManager>();
        if (_anchorTracker == null) _anchorTracker = FindFirstObjectByType<RobotBaseAnchorTracker>();
        if (_fusion == null) _fusion = FindFirstObjectByType<KalmanPoseFusion>();
        if (_geometry == null) _geometry = FindFirstObjectByType<SparsePoseSolver>();
        if (_telemetry == null) _telemetry = TelemetrySplatAvatarController.Active;
        if (_toggle == null) _toggle = FindFirstObjectByType<CalibrationToggleManager>();
        if (LegMode)
        {
            _legRig = LimbRigManager.ActiveRigOrNull;
            if (_legRig != null && _legPlacement == null) _legPlacement = _legRig.Base.GetComponent<LegRigPlacement>();
        }
        if (_armOffsets == null)
        {
            var opt = FindFirstObjectByType<SplatPoseOptimizer>();
            if (opt != null && opt.baseTransform != null) _armOffsets = opt.baseTransform.GetComponent<SplatArmOffsetController>();
        }
        if (leftController == null) leftController = FindByName("LeftControllerAnchor");
        if (rightController == null) rightController = FindByName("RightControllerAnchor");
    }

    private static Transform FindByName(string name)
    {
        var go = GameObject.Find(name);
        return go != null ? go.transform : null;
    }

    private bool Active => !requireCalibrationMode || _toggle == null || _toggle.isCalibrating;

    // ── Probe points ────────────────────────────────────────────
    private Vector3 ProbeOffset(bool left) => left ? new Vector3(-probeTipOffset.x, probeTipOffset.y, probeTipOffset.z) : probeTipOffset;

    private bool TryProbe(bool left, out Vector3 p)
    {
        Transform c = left ? leftController : rightController;
        p = c != null ? c.TransformPoint(ProbeOffset(left)) : Vector3.zero;
        return c != null && c.gameObject.activeInHierarchy;
    }

    // ── Update: gestures ────────────────────────────────────────
    private void Update()
    {
        if (leftController == null || rightController == null || _geometry == null || _telemetry == null
            || _anchorTracker == null || _fusion == null || _anchors == null || _armOffsets == null
            || (LegMode && (_legRig == null || _legPlacement == null)))
        {
            // Throttled: the telemetry controller may be created after Start (a null one silently
            // disabled the BLE hinge on device, see 12/08 log).
            if (Time.unscaledTime >= _nextResolve) { _nextResolve = Time.unscaledTime + 1f; ResolveReferences(); }
        }

        if (_pivotRecording) { UpdatePivotRecording(); UpdateGuides(); return; }

        bool active = Active;
        float lt = _leftTrigger.ReadValue<float>();
        float rt = _rightTrigger.ReadValue<float>();
        Vector2 stick = _rightStick.ReadValue<Vector2>();
        bool both = lt > 0.75f && rt > 0.75f;

        if (!both) { if (_armed != Gesture.None) SetStatus("Cancelled - keep both triggers held", 2f); _armed = Gesture.None; _waitRelease = false; }

        if (active && both && !_waitRelease)
        {
            Gesture g = stick.y > 0.7f ? Gesture.Teach : stick.y < -0.7f ? Gesture.ProbeTip : stick.x < -0.7f ? Gesture.Undo : Gesture.Align;
            if (g != _armed) { _armed = g; _holdStart = Time.unscaledTime; _samples.Clear(); }

            if (TryProbe(true, out var pl) && TryProbe(false, out var pr))
                _samples.Add((Time.unscaledTime, pl, pr));

            float held = Time.unscaledTime - _holdStart;
            SetStatus($"{GestureName(g)}: hold still {Mathf.Max(0f, holdSeconds - held):F1}s", 0.2f);
            if (held >= holdSeconds)
            {
                _waitRelease = true;   // one action per press
                _armed = Gesture.None;
                bool leg = LegMode;
                if (g == Gesture.ProbeTip) BeginPivotRecording();
                else if (g == Gesture.Undo) { if (leg) UndoAlignLeg(); else UndoAlign(); }
                else if (TryAverage(out var l, out var r, out string why))
                {
                    if (g == Gesture.Align) { if (leg) AlignLeg(l, r); else Align(l, r); }
                    else { if (leg) TeachLeg(l, r); else Teach(l, r); }
                }
                else SetStatus(why, 4f);
            }
        }

        UpdateGuides();
    }

    private string GestureName(Gesture g) => (LegMode && g != Gesture.ProbeTip ? "LEG " : "") + (g == Gesture.Teach ? "TEACH" : g == Gesture.ProbeTip ? "PROBE TIP" : g == Gesture.Undo ? "UNDO ALIGN" : "ALIGN");

    private bool TryAverage(out Vector3 left, out Vector3 right, out string why)
    {
        left = right = Vector3.zero;
        float from = Time.unscaledTime - averageWindowSeconds;
        Vector3 sl = Vector3.zero, sr = Vector3.zero; int n = 0;
        foreach (var s in _samples) if (s.t >= from) { sl += s.l; sr += s.r; n++; }
        if (n < 5) { why = "Controllers not tracked - try again"; return false; }
        left = sl / n; right = sr / n;
        float jl = 0f, jr = 0f;
        foreach (var s in _samples) if (s.t >= from) { jl += (s.l - left).sqrMagnitude; jr += (s.r - right).sqrMagnitude; }
        jl = Mathf.Sqrt(jl / n); jr = Mathf.Sqrt(jr / n);
        if (Mathf.Max(jl, jr) > maxJitterM) { why = $"Moved too much ({Mathf.Max(jl, jr) * 100f:F1} cm) - hold still"; return false; }
        why = null; return true;
    }

    // ── Current physical state ──────────────────────────────────
    private bool TryGetArmState(out Vector3 geomPos, out Quaternion geomRot, out float scale, out string why)
    {
        geomPos = Vector3.zero; geomRot = Quaternion.identity; scale = 0f;
        if (_fusion == null || _geometry == null) { why = "No KalmanPoseFusion / SparsePoseSolver"; return false; }
        if (_anchorTracker == null || !_anchorTracker.IsPoseValid) { why = "Anchors not ready"; return false; }
        if (!_fusion.TryGetPhysicalGeometryBasePose(out geomPos, out geomRot)) { why = "Geometry base pose unavailable"; return false; }
        Vector3 s = _geometry.PhysicalKeypointScale;
        scale = Mathf.Abs(s.y);
        if (scale < 1e-5f) { why = "Arm scale unavailable"; return false; }
        why = null; return true;
    }

    /// <summary>
    /// The hinge the arm is DRAWN at, in model degrees, with where it came from. Fitting with any other angle
    /// puts the base in the wrong place for the display (12/08: the elevation-inferred -62..-76 was used while the
    /// splat was drawn at -3 or -84). Order: BLE predictor, fresh BLE on the telemetry controller, the telemetry
    /// controller's current (displayed) angle.
    /// </summary>
    private bool TryGetBleHinge(out float deg) => TryGetKnownHinge(out deg, out _, out bool ble) && ble;

    private bool TryGetKnownHinge(out float deg, out string source, out bool isBle)
    {
        deg = 0f; source = "none"; isBle = false;
        var p = BleHingePredictor.Instance;
        if (p != null && p.IsFresh && p.TryPredictAt(Time.realtimeSinceStartupAsDouble, out float a, out _, out _))
        { deg = a; source = "BLEpredictor"; isBle = true; return true; }
        if (_telemetry != null)
        {
            deg = _telemetry.CurrentAngle;
            if (_telemetry.HasFreshBleData) { source = "BLEtelemetry"; isBle = true; return true; }
            source = "display(" + _telemetry.ActiveHingeSource + ")";
            return true;
        }
        return false;
    }

    // ── ALIGN ───────────────────────────────────────────────────
    private void Align(Vector3 leftPoint, Vector3 rightPoint)
    {
        ResolveReferences();
        if (!TryGetArmState(out var g, out var q, out float s0, out string why)) { SetStatus("ALIGN failed: " + why, 5f); return; }
        Vector3 pivot = _geometry.HingeLocalPivot, axis = _geometry.HingeLocalAxis;
        float? ble = TryGetKnownHinge(out float bleDeg, out string hingeSrc, out _) ? bleDeg : (float?)null;

        var lm = new Landmarks(elbowLandmarkLocal, elbowRotatesWithForearm, wristLandmarkLocal, wristRotatesWithForearm, pivot, axis);
        bool okA = Solve(g, q, lm, leftPoint, rightPoint, ble, minYawObservability, out var a);
        bool okB = Solve(g, q, lm, rightPoint, leftPoint, ble, minYawObservability, out var b);
        // Hinge implied by the touched points alone (diagnostic + consistency check).
        bool okE = Solve(g, q, lm, leftPoint, rightPoint, null, minYawObservability, out var est);
        if (leftIsElbow ? !okA : (!okA && !okB)) { SetStatus("ALIGN failed: " + a.error, 5f); return; }

        // Which controller is on the elbow: the assignment closest to where the arm is now.
        float costA = okA ? AssignmentCost(g, q, s0, lm, a.hingeDeg, leftPoint, rightPoint) : float.PositiveInfinity;
        float costB = okB ? AssignmentCost(g, q, s0, lm, b.hingeDeg, rightPoint, leftPoint) : float.PositiveInfinity;
        bool useB = !leftIsElbow && costB < costA;
        var sol = useB ? b : a;
        if (!ble.HasValue) hingeSrc = "estimated-from-points(no telemetry)";
        sol.hingeFromBle = hingeSrc.StartsWith("BLE");

        float clean = _armOffsets != null ? s0 / Mathf.Max(1e-6f, 1f + _armOffsets.scaleOffset) : s0;
        float newOffset = sol.scale / clean - 1f;
        string summary = $"scale {sol.scale:F4} ({(1f + newOffset) * 100f:F0}%), hinge {sol.hingeDeg:F0}° ({hingeSrc}), " +
                         $"yaw {(sol.yawSolved ? sol.yawDeltaDeg.ToString("+0.0;-0.0") + "°" : "kept")}, " +
                         $"move {(sol.geometryPos - g).magnitude * 100f:F1} cm, fit err {sol.residualM * 100f:F1} cm";
        Debug.Log($"[ArmLandmarkAligner] ALIGN elbow={(useB ? "RIGHT" : "LEFT")} (cost {costA:F3}/{costB:F3}) " +
                  $"E={sol.elbowWorld.ToString("F3")} W={sol.wristWorld.ToString("F3")} dist={(sol.wristWorld - sol.elbowWorld).magnitude:F3}m " +
                  $"oldScale={s0:F4} {summary} knownHinge={(ble.HasValue ? ble.Value.ToString("F1") : "none")} src={hingeSrc} " +
                  $"estHinge={(okE ? est.hingeDeg.ToString("F1") : "n/a")} oldGeom={g.ToString("F3")} newGeom={sol.geometryPos.ToString("F3")} " +
                  $"residualVec={sol.residualVec.ToString("F3")} oldRotEuler={q.eulerAngles.ToString("F1")} yawDelta={sol.yawDeltaDeg:F1} " +
                  $"yawSolved={sol.yawSolved} pivot={pivot.ToString("F3")} axis={axis.ToString("F3")} " +
                  $"landmarks E={elbowLandmarkLocal.ToString("F3")} W={wristLandmarkLocal.ToString("F3")} probeTip={probeTipOffset.ToString("F3")} " +
                  $"rawL={leftPoint.ToString("F3")} rawR={rightPoint.ToString("F3")} " +
                  $"armOffsets(pos={(_armOffsets != null ? _armOffsets.positionOffset.ToString("F3") : "n/a")} scale={(_armOffsets != null ? _armOffsets.scaleOffset.ToString("F3") : "n/a")}) " +
                  $"telemetry={(_telemetry != null ? "ok" : "NULL")} predictor={(BleHingePredictor.Instance != null ? (BleHingePredictor.Instance.IsFresh ? "fresh" : "stale") : "none")}");

        // Sanity checks: refuse an implausible fit instead of moving the patient.
        if (sol.residualM > maxResidualM) { SetStatus($"ALIGN rejected: fit err {sol.residualM * 100f:F1} cm - wrong landmarks/hinge? (arm drawn at {sol.hingeDeg:F0}°)", 6f); return; }
        if (Mathf.Abs(newOffset) > 0.5f) { SetStatus($"ALIGN rejected: scale {(1f + newOffset) * 100f:F0}% is outside 50-150%", 6f); return; }
        if (sol.yawSolved && Mathf.Abs(sol.yawDeltaDeg) > maxYawDeltaDeg)
        { SetStatus($"ALIGN rejected: would turn the arm {sol.yawDeltaDeg:F0}° - controllers swapped (LEFT=elbow, RIGHT=wrist)?", 6f); return; }
        if (ble.HasValue && okE && Mathf.Abs(est.hingeDeg - sol.hingeDeg) > maxHingeDisagreementDeg)
        { SetStatus($"ALIGN rejected: arm is drawn at {sol.hingeDeg:F0}° ({hingeSrc}) but your points look like {est.hingeDeg:F0}° - bend the real arm to match, or connect BLE", 7f); return; }

        // Snapshot for UNDO.
        var calUi = FindFirstObjectByType<CalibrationUIManager>(FindObjectsInactive.Include);
        Vector3 anchorPos = _anchorTracker.RawAnchorPosition;
        Quaternion delta = Quaternion.AngleAxis(sol.yawDeltaDeg, Vector3.up);
        Vector3 newAnchorPos = sol.geometryPos - delta * (g - anchorPos);
        var snap = new Snapshot { anchorFrom = anchorPos, anchorTo = newAnchorPos, delta = delta };
        if (_armOffsets != null) { snap.hasArm = true; snap.armPos = _armOffsets.positionOffset; snap.armRot = _armOffsets.rotationOffset; snap.armScale = _armOffsets.scaleOffset; }
        if (_anchorTracker != null) { snap.hasTracker = true; snap.trackerPos = _anchorTracker.positionOffset; snap.trackerRot = _anchorTracker.rotationOffset; }

        // 1. Scale (the Scale slider), with the display pos/rot offsets cleared.
        if (_armOffsets != null)
        {
            if (clearDisplayOffsets) { _armOffsets.positionOffset = Vector3.zero; _armOffsets.rotationOffset = Vector3.zero; }
            _armOffsets.ScaleOffset = newOffset;   // applies
            if (saveAfterAlign) _armOffsets.SaveCalibration();
        }
        foreach (var ui in FindObjectsByType<SplatOffsetCalibrationUIManager>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            ui.SyncSlidersFromController();

        // 2. RobotBase display offsets.
        if (clearDisplayOffsets)
        {
            if (calUi != null) calUi.ResetPosition();
            else if (_anchorTracker != null) { _anchorTracker.positionOffset = Vector3.zero; _anchorTracker.rotationOffset = Vector3.zero; }
        }

        // 3. Move the anchors rigidly: the geometry base goes from (g,q) to (g',δ·q).
        bool moved = _anchors != null && _anchors.TryApplyRigidCorrection(anchorPos, newAnchorPos, delta, () =>
        {
            if (!saveAfterAlign) return;
            if (calUi != null) calUi.SaveCalibration();     // base offsets + anchors
            else _anchors.SaveAllAnchors();
        });
        if (!moved) { SetStatus("ALIGN: scale set, but the anchors could not be moved", 6f); return; }

        snap.valid = true; _undo = snap;
        if (saveAfterAlign) LimbCalibrationStore.Save(Limb.Arm, "arm ALIGN");
        SetStatus("ALIGNED: " + summary + "  (undo: both triggers + right stick LEFT)", 8f);
    }

    // ── UNDO ────────────────────────────────────────────────────
    private void UndoAlign()
    {
        if (!_undo.valid) { SetStatus("UNDO: nothing to undo (only the last ALIGN of this run can be undone)", 5f); return; }
        ResolveReferences();
        var u = _undo;
        var calUi = FindFirstObjectByType<CalibrationUIManager>(FindObjectsInactive.Include);
        if (u.hasArm && _armOffsets != null)
        {
            _armOffsets.positionOffset = u.armPos; _armOffsets.rotationOffset = u.armRot;
            _armOffsets.ScaleOffset = u.armScale;
            if (saveAfterAlign) _armOffsets.SaveCalibration();
        }
        foreach (var ui in FindObjectsByType<SplatOffsetCalibrationUIManager>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            ui.SyncSlidersFromController();
        if (u.hasTracker && _anchorTracker != null) { _anchorTracker.positionOffset = u.trackerPos; _anchorTracker.rotationOffset = u.trackerRot; }

        bool moved = _anchors != null && _anchors.TryApplyRigidCorrection(u.anchorTo, u.anchorFrom, Quaternion.Inverse(u.delta), () =>
        {
            if (!saveAfterAlign) return;
            if (calUi != null) calUi.SaveCalibration();
            else _anchors.SaveAllAnchors();
        });
        Debug.Log($"[ArmLandmarkAligner] UNDO moved={moved} armScaleOffset={u.armScale:F3} armPos={u.armPos.ToString("F3")} " +
                  $"anchors {u.anchorTo.ToString("F3")} -> {u.anchorFrom.ToString("F3")} yaw {-u.delta.eulerAngles.y:F1}");
        if (!moved) { SetStatus("UNDO: offsets restored, but the anchors could not be moved", 6f); return; }
        _undo = default;
        SetStatus("ALIGN undone", 6f);
    }

    private static float AssignmentCost(Vector3 g, Quaternion q, float s, Landmarks lm, float hinge, Vector3 elbow, Vector3 wrist)
    {
        Vector3 pe = g + q * (s * lm.ElbowAt(hinge));
        Vector3 pw = g + q * (s * lm.WristAt(hinge));
        return (elbow - pe).magnitude + (wrist - pw).magnitude;
    }

    // ── TEACH ───────────────────────────────────────────────────
    private void Teach(Vector3 leftPoint, Vector3 rightPoint)
    {
        if (!TryGetArmState(out var g, out var q, out float s, out string why)) { SetStatus("TEACH failed: " + why, 5f); return; }
        float hinge;
        string hingeSrc;
        if (TryGetBleHinge(out hinge)) hingeSrc = "BLE";
        else if (_telemetry != null) { hinge = _telemetry.CurrentAngle; hingeSrc = "display"; }
        else { SetStatus("TEACH failed: no hinge angle", 5f); return; }

        Vector3 pivot = _geometry.HingeLocalPivot, axis = _geometry.HingeLocalAxis;
        var lm = new Landmarks(elbowLandmarkLocal, elbowRotatesWithForearm, wristLandmarkLocal, wristRotatesWithForearm, pivot, axis);
        bool swap = !leftIsElbow && AssignmentCost(g, q, s, lm, hinge, rightPoint, leftPoint) < AssignmentCost(g, q, s, lm, hinge, leftPoint, rightPoint);
        Vector3 e = swap ? rightPoint : leftPoint, w = swap ? leftPoint : rightPoint;

        Vector3 ToLocal(Vector3 world, bool rotates)
        {
            Vector3 local = Quaternion.Inverse(q) * (world - g) / s;
            return rotates ? pivot + Quaternion.AngleAxis(-hinge, axis.normalized) * (local - pivot) : local;
        }
        Vector3 oldE = elbowLandmarkLocal, oldW = wristLandmarkLocal;
        elbowLandmarkLocal = ToLocal(e, elbowRotatesWithForearm);
        wristLandmarkLocal = ToLocal(w, wristRotatesWithForearm);
        SavePersisted();
        Debug.Log($"[ArmLandmarkAligner] TEACH hinge={hinge:F1} ({hingeSrc}) scale={s:F4} elbowL {oldE.ToString("F3")} -> {elbowLandmarkLocal.ToString("F3")} " +
                  $"wristL {oldW.ToString("F3")} -> {wristLandmarkLocal.ToString("F3")}");
        SetStatus($"TAUGHT landmarks (hinge {hinge:F0}° {hingeSrc}). Elbow moved {(elbowLandmarkLocal - oldE).magnitude * s * 100f:F1} cm, " +
                  $"wrist {(wristLandmarkLocal - oldW).magnitude * s * 100f:F1} cm", 8f);
    }

    // ── PROBE TIP (pivot calibration) ───────────────────────────
    private void BeginPivotRecording()
    {
        _pivotSamples.Clear();
        _pivotRecording = true;
        _pivotStart = Time.unscaledTime;
    }

    private void UpdatePivotRecording()
    {
        float t = Time.unscaledTime - _pivotStart;
        if (rightController != null) _pivotSamples.Add((rightController.position, rightController.rotation));
        SetStatus($"PROBE TIP: keep the right controller's tip on one point and tilt it around ({Mathf.Max(0f, pivotRecordSeconds - t):F1}s)", 0.2f);
        if (t < pivotRecordSeconds) return;
        _pivotRecording = false;

        if (!SolvePivot(_pivotSamples, out Vector3 tip, out Vector3 fixedPoint, out float rms, out float spread))
        { SetStatus("PROBE TIP failed: not enough samples", 5f); return; }
        Debug.Log($"[ArmLandmarkAligner] PROBE TIP n={_pivotSamples.Count} tip={tip.ToString("F4")} rms={rms * 1000f:F1}mm spread={spread:F0}° (old {probeTipOffset.ToString("F4")})");
        if (spread < pivotMinSpreadDeg) { SetStatus($"PROBE TIP rejected: tilt more ({spread:F0}° < {pivotMinSpreadDeg:F0}°)", 6f); return; }
        if (rms > 0.004f || tip.magnitude > 0.2f) { SetStatus($"PROBE TIP rejected: tip slipped (rms {rms * 1000f:F1} mm)", 6f); return; }
        probeTipOffset = tip;
        SavePersisted();
        SetStatus($"PROBE TIP set: {tip.x * 100f:F1}, {tip.y * 100f:F1}, {tip.z * 100f:F1} cm (rms {rms * 1000f:F1} mm)", 8f);
    }

    /// <summary>Least-squares pivot calibration: R_i·tip + p_i = fixedPoint for every sample.</summary>
    public static bool SolvePivot(IReadOnlyList<(Vector3 p, Quaternion q)> samples, out Vector3 tip, out Vector3 fixedPoint, out float rms, out float spreadDeg)
    {
        tip = fixedPoint = Vector3.zero; rms = float.PositiveInfinity; spreadDeg = 0f;
        if (samples == null || samples.Count < 20) return false;
        // Normal equations for x = [tip; fixed]: rows [R_i | -I] x = -p_i.
        var ata = new double[6, 6]; var atb = new double[6];
        var row = new double[6];
        foreach (var (p, q) in samples)
        {
            Matrix4x4 r = Matrix4x4.Rotate(q);
            for (int k = 0; k < 3; k++)
            {
                for (int j = 0; j < 3; j++) { row[j] = r[k, j]; row[3 + j] = k == j ? -1.0 : 0.0; }
                double b = -p[k];
                for (int i = 0; i < 6; i++) { atb[i] += row[i] * b; for (int j = 0; j < 6; j++) ata[i, j] += row[i] * row[j]; }
            }
        }
        if (!SolveLinear(ata, atb, out var x)) return false;
        tip = new Vector3((float)x[0], (float)x[1], (float)x[2]);
        fixedPoint = new Vector3((float)x[3], (float)x[4], (float)x[5]);
        double se = 0; Quaternion q0 = samples[0].q;
        foreach (var (p, q) in samples)
        {
            se += (q * tip + p - fixedPoint).sqrMagnitude;
            spreadDeg = Mathf.Max(spreadDeg, Quaternion.Angle(q0, q));
        }
        rms = (float)System.Math.Sqrt(se / samples.Count);
        return true;
    }

    private static bool SolveLinear(double[,] a, double[] b, out double[] x)
    {
        int n = b.Length; x = new double[n];
        var m = (double[,])a.Clone(); var v = (double[])b.Clone();
        for (int c = 0; c < n; c++)
        {
            int piv = c;
            for (int r = c + 1; r < n; r++) if (System.Math.Abs(m[r, c]) > System.Math.Abs(m[piv, c])) piv = r;
            if (System.Math.Abs(m[piv, c]) < 1e-9) return false;
            if (piv != c) { for (int k = 0; k < n; k++) (m[c, k], m[piv, k]) = (m[piv, k], m[c, k]); (v[c], v[piv]) = (v[piv], v[c]); }
            for (int r = c + 1; r < n; r++)
            {
                double f = m[r, c] / m[c, c];
                for (int k = c; k < n; k++) m[r, k] -= f * m[c, k];
                v[r] -= f * v[c];
            }
        }
        for (int r = n - 1; r >= 0; r--)
        {
            double s = v[r];
            for (int k = r + 1; k < n; k++) s -= m[r, k] * x[k];
            x[r] = s / m[r, r];
        }
        return true;
    }

    // ── Solver (pure; Editor-testable) ──────────────────────────
    public readonly struct Landmarks
    {
        public readonly Vector3 Elbow, Wrist, Pivot, Axis;
        public readonly bool ElbowRotates, WristRotates;
        public Landmarks(Vector3 elbow, bool elbowRotates, Vector3 wrist, bool wristRotates, Vector3 pivot, Vector3 axis)
        { Elbow = elbow; ElbowRotates = elbowRotates; Wrist = wrist; WristRotates = wristRotates; Pivot = pivot; Axis = axis.normalized; }
        private Vector3 At(Vector3 l, bool rotates, float hinge) => rotates ? Pivot + Quaternion.AngleAxis(hinge, Axis) * (l - Pivot) : l;
        public Vector3 ElbowAt(float hinge) => At(Elbow, ElbowRotates, hinge);
        public Vector3 WristAt(float hinge) => At(Wrist, WristRotates, hinge);
    }

    public struct Solution
    {
        public string error;
        public float hingeDeg; public bool hingeFromBle;
        public float scale;
        public bool yawSolved; public float yawDeltaDeg;
        public Vector3 geometryPos; public Quaternion geometryRot;
        public Vector3 elbowWorld, wristWorld;
        public Vector3 residualVec; public float residualM;
    }

    public const float HingeSearchMin = -125f, HingeSearchMax = 5f;

    /// <summary>
    /// Fits scale, yaw (about world up) and position of the geometry base so the two landmarks land on
    /// the measured points. <paramref name="geomRot"/> supplies pitch/roll (kept). Without a hinge angle,
    /// the hinge is inferred from the elevation of elbow→wrist (assumes the base is level).
    /// </summary>
    public static bool Solve(Vector3 geomPos, Quaternion geomRot, Landmarks lm, Vector3 elbow, Vector3 wrist,
                             float? hingeDeg, float minYawObservability, out Solution sol,
                             float searchMin = HingeSearchMin, float searchMax = HingeSearchMax)
    {
        sol = default;
        sol.elbowWorld = elbow; sol.wristWorld = wrist;
        Vector3 m = wrist - elbow;
        if (m.magnitude < 0.05f) { sol.error = "controllers are closer than 5 cm"; return false; }

        if (hingeDeg.HasValue) { sol.hingeDeg = hingeDeg.Value; sol.hingeFromBle = true; }
        else
        {
            float target = Mathf.Asin(Mathf.Clamp(m.normalized.y, -1f, 1f));
            float best = float.PositiveInfinity;
            for (float h = searchMin; h <= searchMax; h += 0.25f)
            {
                Vector3 d = (geomRot * (lm.WristAt(h) - lm.ElbowAt(h))).normalized;
                float err = Mathf.Abs(Mathf.Asin(Mathf.Clamp(d.y, -1f, 1f)) - target);
                if (err < best) { best = err; sol.hingeDeg = h; }
            }
        }

        Vector3 ae = geomRot * lm.ElbowAt(sol.hingeDeg);
        Vector3 aw = geomRot * lm.WristAt(sol.hingeDeg);
        Vector3 dm = aw - ae;
        if (dm.magnitude < 1e-4f) { sol.error = "landmarks coincide"; return false; }
        sol.scale = m.magnitude / dm.magnitude;

        Vector3 hd = new Vector3(dm.x, 0f, dm.z), hm = new Vector3(m.x, 0f, m.z);
        float obs = Mathf.Min(hd.magnitude / dm.magnitude, hm.magnitude / m.magnitude);
        sol.yawSolved = obs >= minYawObservability;
        sol.yawDeltaDeg = sol.yawSolved ? Vector3.SignedAngle(hd, hm, Vector3.up) : 0f;

        Quaternion delta = Quaternion.AngleAxis(sol.yawDeltaDeg, Vector3.up);
        sol.geometryRot = delta * geomRot;
        Vector3 pe = sol.scale * (delta * ae), pw = sol.scale * (delta * aw);
        sol.geometryPos = 0.5f * ((elbow - pe) + (wrist - pw));
        sol.residualVec = elbow - (sol.geometryPos + pe);     // = −(wrist residual)
        sol.residualM = sol.residualVec.magnitude;
        return true;
    }

    // ── Persistence ─────────────────────────────────────────────
    private void LoadPersisted()
    {
        if (TryReadVec(Key("ElbowLocal"), out var e)) elbowLandmarkLocal = e;
        if (TryReadVec(Key("WristLocal"), out var w)) wristLandmarkLocal = w;
        if (TryReadVec(Key("ProbeTip"), out var p)) probeTipOffset = p;
        // Nothing taught on this device: pulled file / baked JSON (arm landmarks + shared probe tip).
        bool anyArm = PlayerPrefs.HasKey(Key("ElbowLocal")) || PlayerPrefs.HasKey(Key("WristLocal"));
        var d = LimbCalibrationStore.Load(Limb.Arm);
        if (d != null)
        {
            if (!anyArm && d.hasLandmarks && d.proximalLandmark != d.distalLandmark) { elbowLandmarkLocal = d.proximalLandmark; wristLandmarkLocal = d.distalLandmark; }
            if (!PlayerPrefs.HasKey(Key("ProbeTip")) && d.hasProbeTip) probeTipOffset = d.probeTip;
        }
    }

    private void SavePersisted()
    {
        WriteVec(Key("ElbowLocal"), elbowLandmarkLocal);
        WriteVec(Key("WristLocal"), wristLandmarkLocal);
        WriteVec(Key("ProbeTip"), probeTipOffset);
        PlayerPrefs.Save();
    }

    [ContextMenu("Forget taught landmarks and probe tip")]
    public void ForgetPersisted()
    {
        PlayerPrefs.DeleteKey(Key("ElbowLocal")); PlayerPrefs.DeleteKey(Key("WristLocal")); PlayerPrefs.DeleteKey(Key("ProbeTip"));
        PlayerPrefs.Save();
    }

    private static bool TryReadVec(string key, out Vector3 v)
    {
        v = Vector3.zero;
        string[] parts = PlayerPrefs.GetString(key, "").Split(',');
        if (parts.Length != 3) return false;
        for (int i = 0; i < 3; i++)
        {
            if (!float.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out float f)) return false;
            v[i] = f;
        }
        return true;
    }

    private static void WriteVec(string key, Vector3 v) =>
        PlayerPrefs.SetString(key, string.Format(CultureInfo.InvariantCulture, "{0:R},{1:R},{2:R}", v.x, v.y, v.z));

    // ── Guides ──────────────────────────────────────────────────
    private void SetStatus(string s, float seconds)
    {
        if (s != _status && seconds > 1f) Debug.Log("[ArmLandmarkAligner] " + s);
        _status = s; _statusUntil = Time.unscaledTime + seconds;
    }

    private void BuildGuides()
    {
        _guideRoot = new GameObject("ArmAlignGuides").transform;
        _guideRoot.SetParent(transform, false);
        _probeL = Sphere("ProbeL", new Color(1f, 0.85f, 0.1f), 0.012f);
        _probeR = Sphere("ProbeR", new Color(1f, 0.85f, 0.1f), 0.012f);
        _markElbow = Sphere("ElbowLandmark", new Color(0.1f, 0.9f, 1f), 0.014f);
        _markWrist = Sphere("WristLandmark", new Color(1f, 0.2f, 0.9f), 0.014f);

        var go = new GameObject("ArmAlignStatus");
        go.transform.SetParent(_guideRoot, false);
        _label = go.AddComponent<TextMeshPro>();
        _label.fontSize = 0.12f;
        _label.alignment = TextAlignmentOptions.Center;
        _label.textWrappingMode = TextWrappingModes.Normal;
        _label.rectTransform.sizeDelta = new Vector2(0.3f, 0.12f);
        _label.color = Color.white;
        _label.outlineWidth = 0.2f;
    }

    private Transform Sphere(string name, Color c, float diameter)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        go.name = name;
        Destroy(go.GetComponent<Collider>());
        go.transform.SetParent(_guideRoot, false);
        go.transform.localScale = Vector3.one * diameter;
        var r = go.GetComponent<Renderer>();
        // Resources material keeps URP/Unlit in the build (Shader.Find alone can be stripped).
        var template = Resources.Load<Material>("ArmAlignGuide");
        if (template != null) r.material = new Material(template);
        if (r.material.HasProperty("_BaseColor")) r.material.SetColor("_BaseColor", c);
        if (r.material.HasProperty("_Color")) r.material.SetColor("_Color", c);
        r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        return go.transform;
    }

    private void UpdateGuides()
    {
        if (_guideRoot == null) return;
        bool show = showGuides && (Active || _pivotRecording);
        _guideRoot.gameObject.SetActive(show);
        if (!show) return;

        bool hasL = TryProbe(true, out var pl), hasR = TryProbe(false, out var pr);
        _probeL.gameObject.SetActive(hasL); _probeR.gameObject.SetActive(hasR);
        if (hasL) _probeL.position = pl;
        if (hasR) _probeR.position = pr;

        bool legMode = LegMode;
        bool arm = legMode ? TryGetLegState(out var g, out var q, out float s, out _) : TryGetArmState(out g, out q, out s, out _);
        _markElbow.gameObject.SetActive(arm); _markWrist.gameObject.SetActive(arm);
        if (arm)
        {
            float hinge = legMode ? LegDrawnHingeDeg(out _) : TryGetBleHinge(out float b) ? b : _telemetry != null ? _telemetry.CurrentAngle : 0f;
            var lm = legMode ? LegLandmarks()
                : new Landmarks(elbowLandmarkLocal, elbowRotatesWithForearm, wristLandmarkLocal, wristRotatesWithForearm,
                                   _geometry.HingeLocalPivot, _geometry.HingeLocalAxis);
            _markElbow.position = g + q * (s * lm.ElbowAt(hinge));
            _markWrist.position = g + q * (s * lm.WristAt(hinge));
        }

        if (_label != null)
        {
            Transform anchor = leftController != null ? leftController : rightController;
            var cam = Camera.main;
            if (anchor != null)
            {
                _label.transform.position = anchor.position + Vector3.up * 0.12f;
                if (cam != null) _label.transform.rotation = Quaternion.LookRotation(_label.transform.position - cam.transform.position, Vector3.up);
            }
            _label.text = Time.unscaledTime < _statusUntil ? _status
                : legMode && _legRig != null
                    ? $"LEFT on {_legRig.proximalLandmarkName}, RIGHT on {_legRig.distalLandmarkName},\nhold both triggers (foot resting)\nundo: + right stick left"
                    : "LEFT on elbow, RIGHT on wrist,\nhold both triggers (arm near 90°)\nundo: + right stick left";
        }
    }
}
