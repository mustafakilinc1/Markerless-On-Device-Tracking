using System;
using UnityEngine;

/// <summary>
/// Owns which robot (arm or leg) the single tracking pipeline is pointed at.
///
/// There is exactly one detector / solver / fusion / BLE link; SetLimb re-points them at the other
/// rig. The rig that is not active keeps its last pose (its hinge driver stops taking data). Both
/// rigs stay visible and both feed the virtual patient (arm → right arm, leg → right leg).
///
/// Subsystems subscribe to LimbChanged (raised on the main thread, after Active has changed) and
/// re-resolve what they cached. Order inside SetLimb:
///   1. LimbChanging(old, new)  — e.g. stop vision tracking / drop in-flight work
///   2. Active = new rig, TelemetrySplatAvatarController.Active = new rig's telemetry
///   3. LimbChanged(new)        — retarget geometry, swap model, switch BLE address, relabel UI
///
/// The selected limb persists in PlayerPrefs (MRTrainer.ActiveLimb).
/// </summary>
[DefaultExecutionOrder(-200)]
public class LimbRigManager : MonoBehaviour
{
    public static LimbRigManager Instance { get; private set; }

    public const string PrefKey = "MRTrainer.ActiveLimb";

    [Tooltip("Arm rig (LimbRig on GaussianSplatArm). Found by limb if empty.")]
    public LimbRig armRig;
    [Tooltip("Leg rig (LimbRig on LegSplat). Found by limb if empty.")]
    public LimbRig legRig;
    [Tooltip("Restore the last selected limb at startup.")]
    public bool restoreLastLimb = true;

    /// <summary>Raised before the switch: (from, to).</summary>
    public static event Action<Limb, Limb> LimbChanging;
    /// <summary>Raised after the switch with the new active limb.</summary>
    public static event Action<Limb> LimbChanged;

    public Limb ActiveLimb { get; private set; } = Limb.Arm;
    public LimbRig ActiveRig => RigFor(ActiveLimb);
    public bool HasLeg => legRig != null;

    public LimbRig RigFor(Limb limb) => limb == Limb.Leg ? legRig : armRig;

    /// <summary>The active rig, or null when no manager exists (single-arm scenes).</summary>
    public static LimbRig ActiveRigOrNull => Instance != null ? Instance.ActiveRig : null;
    public static Limb CurrentLimb => Instance != null ? Instance.ActiveLimb : Limb.Arm;

    private void Awake()
    {
        if (Instance != null && Instance != this) { Destroy(this); return; }
        Instance = this;
        if (armRig == null || legRig == null)
        {
            foreach (var rig in FindObjectsByType<LimbRig>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (rig.limb == Limb.Arm && armRig == null) armRig = rig;
                else if (rig.limb == Limb.Leg && legRig == null) legRig = rig;
            }
        }
        if (armRig != null) TelemetrySplatAvatarController.Active = armRig.telemetry;
    }

    private void Start()
    {
        // Arm profile is captured from the scene before anything can retarget it.
        if (armRig != null) armRig.CaptureFromScene();
        if (restoreLastLimb && HasLeg && PlayerPrefs.GetInt(PrefKey, 0) == (int)Limb.Leg)
            SetLimb(Limb.Leg);
        else
            ApplyActive(); // broadcast the arm so late subscribers start consistent
    }

    private void OnDestroy()
    {
        if (Instance == this) Instance = null;
    }

    public void Toggle() => SetLimb(ActiveLimb == Limb.Arm ? Limb.Leg : Limb.Arm);

    public bool SetLimb(Limb limb)
    {
        if (RigFor(limb) == null)
        {
            Debug.LogWarning($"[LimbRig] No {limb} rig in this scene.");
            return false;
        }
        if (limb == ActiveLimb && _broadcastOnce) return true;
        Limb from = ActiveLimb;
        try { LimbChanging?.Invoke(from, limb); }
        catch (Exception e) { Debug.LogException(e); }
        ActiveLimb = limb;
        PlayerPrefs.SetInt(PrefKey, (int)limb);
        PlayerPrefs.Save();
        ApplyActive();
        Debug.Log($"[LimbRig] Active limb: {from} -> {limb} (rig '{ActiveRig.name}', model {ActiveRig.modelName}).");
        return true;
    }

    private bool _broadcastOnce;

    private void ApplyActive()
    {
        _broadcastOnce = true;
        var rig = ActiveRig;
        if (rig == null) return;
        if (armRig != null && armRig.telemetry != null) armRig.telemetry.IsActiveRig = rig == armRig;
        if (legRig != null && legRig.telemetry != null) legRig.telemetry.IsActiveRig = rig == legRig;
        TelemetrySplatAvatarController.Active = rig.telemetry;
        try { LimbChanged?.Invoke(ActiveLimb); }
        catch (Exception e) { Debug.LogException(e); }
    }
}
