using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Runtime A/B conditions for device test sessions (tracking plan §0.3, step 1f), so
/// conditions can alternate inside one session instead of across builds: lighting, headset
/// fit, arm placement and operator fatigue then fall equally on every condition.
///
/// LEFT Y (keyboard K in the Editor) cycles: scene settings → A → B → B+arc → B+arc+fused → A …
///   A            recovery 1 miss / 12-detection hold (what the scenes ship)
///   B            recovery 3 misses / 3-detection hold
///   B+arc        B, and angles from recovery/full-view crops are not emitted
///   B+arc+fused  B+arc with the fused angle and a 10-degree learned sigma floor
///
/// The active label is shown on the tracking debug HUD, added to every
/// [ForearmKeypointDetector], [HingeAngleEstimator] and [TrackingPerf] log line as cond=…,
/// and written into each Calibrate Vision sweep file's header. Nothing changes until the
/// button is first pressed (label "scene").
///
/// RIGHT thumbstick click (keyboard T) toggles the tracked crop on top of whichever condition
/// is active; the label then ends in "+tc" (e.g. "B+arc+tc"). Both are locked while a
/// Calibrate Vision or lag recording is running.
///
/// Buttons already taken: left X and left thumbstick click (VisionLagRecorder), right A
/// (AnchorPinController), right B (CalibrationToggleManager), left Y and right thumbstick
/// click (this). No controller buttons are left free.
/// </summary>
public class TrackingSessionConditions : MonoBehaviour
{
    public readonly struct Condition
    {
        public readonly string Label;
        public readonly int MissesBeforeFullViewScan;
        public readonly int RecoveryHoldDetections;
        public readonly bool ArcCropAnglesOnly;
        public readonly bool FusedAngle;
        public readonly float? LearnedSigmaFloorDeg;

        public Condition(string label, int misses, int hold, bool arcOnly, float? learnedSigmaFloorDeg = null)
        {
            Label = label;
            MissesBeforeFullViewScan = misses;
            RecoveryHoldDetections = hold;
            ArcCropAnglesOnly = arcOnly;
            FusedAngle = learnedSigmaFloorDeg.HasValue;
            LearnedSigmaFloorDeg = learnedSigmaFloorDeg;
        }

        public override string ToString() =>
            $"{Label} (recovery {MissesBeforeFullViewScan}/{RecoveryHoldDetections}, " +
            $"arc-only angles {(ArcCropAnglesOnly ? "on" : "off")}, " +
            (FusedAngle ? $"fused with {LearnedSigmaFloorDeg:g} deg sigma floor)" : "fused off)");
    }

    public static readonly Condition[] Conditions =
    {
        new Condition("A", 1, 12, false),
        new Condition("B", 3, 3, false),
        new Condition("B+arc", 3, 3, true),
        new Condition("B+arc+fused", 3, 3, true, 10f),
    };

    public const string SceneLabel = "scene";
    public const string TrackedCropSuffix = "+tc";

    private static string _baseLabel = "-";

    /// <summary>Label of the active condition: "scene" before the first press, "-" when no
    /// switcher exists in the scene. Ends in "+tc" while the tracked crop is on.</summary>
    public static string ActiveLabel => _baseLabel + (TrackedCropOn ? TrackedCropSuffix : "");
    public static float? ActiveLearnedSigmaFloorDeg { get; private set; }
    /// <summary>Tracked crop state set by the RIGHT thumbstick click (keyboard T); independent
    /// of the A/B cycle so it can be crossed with every condition.</summary>
    public static bool TrackedCropOn { get; private set; }

    private InputAction _cycleAction;
    private InputAction _trackedCropAction;
    private int _index = -1;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void AutoCreate()
    {
        if (FindFirstObjectByType<ForearmKeypointDetector>() == null) return;
        if (FindFirstObjectByType<TrackingSessionConditions>() != null) return;
        new GameObject("TrackingSessionConditions (A/B switch)").AddComponent<TrackingSessionConditions>();
    }

    private void Awake()
    {
        _baseLabel = SceneLabel;
        ActiveLearnedSigmaFloorDeg = null;
        TrackedCropOn = false;
        foreach (var detector in FindObjectsByType<ForearmKeypointDetector>(FindObjectsSortMode.None))
            TrackedCropOn |= detector.EnableTrackedCrop;
        _cycleAction = new InputAction("TrackingConditionCycle", InputActionType.Button,
            "<XRController>{LeftHand}/secondaryButton");
        _cycleAction.AddBinding("<Keyboard>/k");
        _cycleAction.performed += _ => Cycle();
        _trackedCropAction = new InputAction("TrackedCropToggle", InputActionType.Button,
            "<XRController>{RightHand}/thumbstickClicked");
        _trackedCropAction.AddBinding("<Keyboard>/t");
        _trackedCropAction.performed += _ => SetTrackedCrop(!TrackedCropOn);
    }

    /// <summary>Condition applied at launch (index into <see cref="Conditions"/>): B+arc+fused.</summary>
    public const int StartupConditionIndex = 3;

    private System.Collections.IEnumerator Start()
    {
        // One frame so detectors/estimators have finished Awake/Start before the policy is applied.
        yield return null;
        if (_index < 0) Apply(StartupConditionIndex);
    }

    private void OnEnable() { _cycleAction.Enable(); _trackedCropAction.Enable(); }
    private void OnDisable() { _cycleAction.Disable(); _trackedCropAction.Disable(); }

    private void OnDestroy()
    {
        _cycleAction.Dispose();
        _trackedCropAction.Dispose();
        _baseLabel = "-";
        ActiveLearnedSigmaFloorDeg = null;
        TrackedCropOn = false;
    }

    /// <summary>Advances to the next condition and applies it.</summary>
    public void Cycle() => Apply((_index + 1) % Conditions.Length);

    private static bool RecordingInProgress()
    {
        var calibrator = FindFirstObjectByType<VisionBleCalibrator>();
        var lag = FindFirstObjectByType<VisionLagRecorder>();
        if ((calibrator != null && calibrator.IsBusy) || (lag != null && lag.IsRecording))
        {
            Debug.Log("[SessionCondition] Condition locked during recording; stop the run first.");
            return true;
        }
        return false;
    }

    /// <summary>Turns the tracked crop (narrow crop around the predicted hinge window) on or off
    /// on every detector. Off drops the lock at once.</summary>
    public void SetTrackedCrop(bool on)
    {
        if (RecordingInProgress()) return;
        foreach (var detector in FindObjectsByType<ForearmKeypointDetector>(FindObjectsSortMode.None))
            detector.EnableTrackedCrop = on;
        TrackedCropOn = on;
        Tracking.HeadsetSessionLog.RecordEvent("tracked_crop", on ? "on" : "off");
        Debug.Log($"[SessionCondition] tracked crop {(on ? "ON" : "OFF")} → cond={ActiveLabel} " +
                  $"at t={Time.realtimeSinceStartup:F2}s");
    }

    public void Apply(int index)
    {
        if (RecordingInProgress()) return;
        _index = Mathf.Clamp(index, 0, Conditions.Length - 1);
        Condition c = Conditions[_index];
        foreach (var detector in FindObjectsByType<ForearmKeypointDetector>(FindObjectsSortMode.None))
            detector.SetRecoveryPolicy(c.MissesBeforeFullViewScan, c.RecoveryHoldDetections);
        foreach (var estimator in FindObjectsByType<HingeAngleEstimator>(FindObjectsSortMode.None))
        {
            estimator.RejectNonArcCropAngles = c.ArcCropAnglesOnly;
            estimator.SessionLearnedSigmaFloorDeg = c.LearnedSigmaFloorDeg;
            estimator.UseFusedAngle = c.FusedAngle;
        }
        _baseLabel = c.Label;
        ActiveLearnedSigmaFloorDeg = c.LearnedSigmaFloorDeg;
        Tracking.HeadsetSessionLog.RecordEvent("tracking_condition", c.ToString());
        Debug.Log($"[SessionCondition] → {c} at t={Time.realtimeSinceStartup:F2}s");
    }
}
