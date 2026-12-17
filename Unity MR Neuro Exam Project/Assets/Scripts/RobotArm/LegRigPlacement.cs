using UnityEngine;

/// <summary>
/// Keeps the leg rig at a FIXED pose relative to the arm rig (in reality the two robots never move
/// relative to each other). Put it on the leg rig base (sibling of the arm's GaussianSplatArm under
/// RobotBase/Level 1).
///
/// Stored: leg base position (metres, in the arm base's rotation frame), rotation relative to the arm
/// base, and the leg's own uniform scale (metres per splat unit). Every LateUpdate the leg base is placed
/// at armBase.position + armBase.rotation * relPos with rotation armBase.rotation * relRot. The arm
/// base's SCALE never enters, so changing the arm scale does not move the leg. When the arm moves (ALIGN
/// moves the anchors, hence RobotBase, hence the arm base) the leg is carried along.
///
/// Execution order 850: after RobotBaseAnchorTracker / SplatArmOffsetController (default 0, they place
/// the arm), before SplatArmAvatarFollower (900).
///
/// With nothing saved (prefs / file / baked) the scene's authored leg pose is captured as the relative
/// pose on the first LateUpdate, so the leg is still carried by the arm.
/// </summary>
[DefaultExecutionOrder(850)]
public class LegRigPlacement : MonoBehaviour
{
    public const string PrefKey = "MRTrainer.LegPlacement";
    public const float DefaultScale = 0.252f;

    [Tooltip("Arm rig base. Found from LimbRigManager / LimbRig(Arm) when empty.")]
    public Transform armBase;
    [Tooltip("Leg base scale, metres per splat unit (UNCONFIRMED 0.252 until the aligner fits it).")]
    [SerializeField] private float scale = DefaultScale;
    [SerializeField] private Vector3 relativePosition;
    [SerializeField] private Quaternion relativeRotation = Quaternion.identity;
    [SerializeField] private bool hasPlacement;

    private bool _initialised;

    public bool HasPlacement => hasPlacement;
    public float Scale => scale;
    public Vector3 RelativePosition => relativePosition;
    public Quaternion RelativeRotation => relativeRotation;

    private Transform ResolveArm()
    {
        if (armBase != null) return armBase;
        var m = LimbRigManager.Instance;
        if (m != null && m.armRig != null) armBase = m.armRig.Base;
        if (armBase == null)
            foreach (var r in FindObjectsByType<LimbRig>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (r.limb == Limb.Arm) { armBase = r.Base; break; }
        return armBase;
    }

    private void LateUpdate()
    {
        var arm = ResolveArm();
        if (arm == null) return;
        if (!_initialised) Initialise(arm);
        ApplyNow();
    }

    private void Initialise(Transform arm)
    {
        _initialised = true;
        if (TryLoadPrefs()) { Debug.Log($"[LegPlacement] Loaded from device prefs: pos={relativePosition.ToString("F3")} scale={scale:F4}"); return; }
        var d = LimbCalibrationStore.Load(Limb.Leg);
        if (d != null && d.hasLegRelative)
        {
            relativePosition = d.legRelPos; relativeRotation = d.legRelRot; scale = d.legRelScale > 0f ? d.legRelScale : scale;
            hasPlacement = true;
            Debug.Log($"[LegPlacement] Loaded from {d.source}: pos={relativePosition.ToString("F3")} scale={scale:F4}");
            return;
        }
        // Nothing saved: adopt the authored scene pose as the fixed relative pose.
        SetRelativeFromWorld(transform.position, transform.rotation, ScaleOf(transform), false);
        Debug.Log($"[LegPlacement] No saved placement; captured authored pose: pos={relativePosition.ToString("F3")} scale={scale:F4}");
    }

    private static float ScaleOf(Transform t) => Mathf.Abs(t.lossyScale.y) > 1e-5f ? Mathf.Abs(t.lossyScale.y) : DefaultScale;

    /// <summary>Applies the stored relative pose now (also called every LateUpdate).</summary>
    public void ApplyNow()
    {
        var arm = ResolveArm();
        if (arm == null || !hasPlacement) return;
        transform.SetPositionAndRotation(arm.position + arm.rotation * relativePosition, arm.rotation * relativeRotation);
        Vector3 ps = transform.parent != null ? transform.parent.lossyScale : Vector3.one;
        transform.localScale = new Vector3(
            scale / Mathf.Max(1e-5f, Mathf.Abs(ps.x)),
            scale / Mathf.Max(1e-5f, Mathf.Abs(ps.y)),
            scale / Mathf.Max(1e-5f, Mathf.Abs(ps.z)));
    }

    /// <summary>
    /// Stores the given WORLD pose (and metres-per-unit scale) of the leg base as its fixed pose relative
    /// to the arm base, applies it, and (by default) persists it to PlayerPrefs.
    /// </summary>
    public void SetRelativeFromWorld(Vector3 worldPos, Quaternion worldRot, float newScale, bool persist = true)
    {
        var arm = ResolveArm();
        if (arm == null) { Debug.LogWarning("[LegPlacement] No arm base; cannot store a relative pose."); return; }
        Quaternion inv = Quaternion.Inverse(arm.rotation);
        relativePosition = inv * (worldPos - arm.position);
        relativeRotation = inv * worldRot;
        scale = newScale > 1e-4f ? newScale : scale;
        hasPlacement = true;
        _initialised = true;
        ApplyNow();
        if (persist) SavePrefs();
    }

    /// <summary>Direct set (used by Load / UNDO).</summary>
    public void SetRelative(Vector3 pos, Quaternion rot, float newScale, bool persist = true)
    {
        relativePosition = pos; relativeRotation = rot; if (newScale > 1e-4f) scale = newScale;
        hasPlacement = true; _initialised = true;
        ApplyNow();
        if (persist) SavePrefs();
    }

    // ── Persistence (device PlayerPrefs; priority 1) ────────────
    public void SavePrefs()
    {
        PlayerPrefs.SetString(PrefKey, JsonUtility.ToJson(new Pref { p = relativePosition, r = relativeRotation, s = scale }));
        PlayerPrefs.Save();
    }

    private bool TryLoadPrefs()
    {
        string json = PlayerPrefs.GetString(PrefKey, "");
        if (string.IsNullOrEmpty(json)) return false;
        try
        {
            var p = JsonUtility.FromJson<Pref>(json);
            if (p == null || p.s <= 1e-4f) return false;
            relativePosition = p.p; relativeRotation = p.r; scale = p.s; hasPlacement = true;
            return true;
        }
        catch { return false; }
    }

    [ContextMenu("Forget saved leg placement")]
    public void ForgetPrefs() { PlayerPrefs.DeleteKey(PrefKey); PlayerPrefs.Save(); }

    [System.Serializable] private class Pref { public Vector3 p; public Quaternion r = Quaternion.identity; public float s; }
}
