using System;
using System.Collections.Generic;
using Tracking;
using UnityEngine;

/// <summary>
/// Switches the virtual patient between appearance variants (different-looking people on the
/// same CC4 model): materials only, no mesh change. Variants come from the
/// <see cref="PatientAppearanceSet"/> asset in Resources (Tools > Virtual Patient > Build
/// Appearance Variants) and the component self-configures, so it works when added with
/// AddComponent at runtime to the avatar root.
///
/// By default the look follows the patient's condition (Healthy 0, Spasticity 1, Rigidity 2);
/// a manual SetVariant/NextVariant holds until the next condition change. Renderers get
/// sharedMaterials arrays this component owns (no renderer.materials instances), and
/// <see cref="AvatarVisibilityToggle"/> asks <see cref="TryGetFade"/> for the variant's fade
/// materials, so the look survives the opacity slider.
/// </summary>
[DisallowMultipleComponent]
public class PatientAppearance : MonoBehaviour
{
    /// <summary>Raised with the new variant index after it is applied.</summary>
    public event Action<int> VariantChanged;

    /// <summary>Raised (with the component) after any instance applied a variant; lets the
    /// opacity toggle rebuild its material arrays without a hard reference.</summary>
    public static event Action<PatientAppearance> Applied;

    [Tooltip("Pick the variant from the patient's condition (Healthy 0, Spasticity 1, Rigidity 2).")]
    public bool followCondition = true;

    [NonSerialized] private PatientAppearanceSet _set;
    [NonSerialized] private Renderer[] _renderers = Array.Empty<Renderer>();
    [NonSerialized] private Material[][] _originals = Array.Empty<Material[]>();
    [NonSerialized] private VirtualPatientBehaviour _patient;
    [NonSerialized] private int _variant;
    [NonSerialized] private bool _initialized;

    public int VariantCount
    {
        get
        {
            EnsureInitialized();
            return _set != null ? Mathf.Max(1, _set.variants.Count) : 1;
        }
    }

    public int Variant => _variant;

    public string VariantName(int index)
    {
        EnsureInitialized();
        if (_set == null || index < 0 || index >= _set.variants.Count) return "Default";
        return _set.variants[index].name;
    }

    public void SetVariant(int index)
    {
        EnsureInitialized();
        int count = VariantCount;
        _variant = ((index % count) + count) % count;
        Apply();
        VariantChanged?.Invoke(_variant);
        Applied?.Invoke(this);
    }

    /// <summary>Advances to the next variant, wrapping around.</summary>
    public void NextVariant() => SetVariant((Variant + 1) % Mathf.Max(1, VariantCount));

    /// <summary>Puts the avatar's own authored materials back (no variant); the next
    /// SetVariant re-applies one. Mainly for editor tooling.</summary>
    public void RestoreAvatarMaterials()
    {
        EnsureInitialized();
        for (int i = 0; i < _renderers.Length; i++)
            if (_renderers[i] != null) _renderers[i].sharedMaterials = _originals[i];
    }

    /// <summary>Material array (current variant, opaque) for a renderer under this avatar,
    /// or null when this component does not manage it.</summary>
    public Material[] CurrentMaterials(Renderer renderer)
    {
        EnsureInitialized();
        int i = Array.IndexOf(_renderers, renderer);
        return i < 0 ? null : Map(_originals[i]);
    }

    /// <summary>Fade replacement for a material the avatar currently shows; false when it is
    /// not one of this variant's materials (use the shared fade set then).</summary>
    public bool TryGetFade(Material shown, out SurfaceFadeMaterialSet.FadeMode mode, out Material fade)
    {
        mode = SurfaceFadeMaterialSet.FadeMode.Coverage;
        fade = null;
        PatientAppearanceSet.Variant v = CurrentVariantData();
        if (v == null) return false;
        foreach (PatientAppearanceSet.Slot slot in v.slots)
        {
            if (slot.material != shown) continue;
            mode = slot.fadeMode;
            fade = slot.fade;
            return true;
        }
        return false;
    }

    private void Start()
    {
        EnsureInitialized();
        BindPatient();
        if (followCondition && _patient != null) SetVariant(VariantForCondition(_patient.Condition));
    }

    private void OnDestroy()
    {
        if (_patient != null) _patient.ConditionChanged -= OnConditionChanged;
    }

    private void BindPatient()
    {
        if (_patient != null) return;
        _patient = GetComponent<VirtualPatientBehaviour>();
        if (_patient == null) _patient = GetComponentInParent<VirtualPatientBehaviour>();
        if (_patient == null) _patient = FindFirstObjectByType<VirtualPatientBehaviour>();
        if (_patient != null) _patient.ConditionChanged += OnConditionChanged;
    }

    private void OnConditionChanged(PatientCondition condition)
    {
        if (followCondition) SetVariant(VariantForCondition(condition));
    }

    /// <summary>The condition's look (Healthy 0, Spasticity 1, Rigidity 2), keeping the face
    /// alternative currently shown when that look has it.</summary>
    private int VariantForCondition(PatientCondition c)
    {
        int look = c == PatientCondition.Spasticity ? 1 : c == PatientCondition.Rigidity ? 2 : 0;
        EnsureInitialized();
        if (_set == null) return look;
        PatientAppearanceSet.Variant current = CurrentVariantData();
        int face = current != null ? current.face : 0;
        int fallback = -1;
        for (int i = 0; i < _set.variants.Count; i++)
        {
            PatientAppearanceSet.Variant v = _set.variants[i];
            if (v.look != look) continue;
            if (v.face == face) return i;
            if (fallback < 0) fallback = i;
        }
        return fallback >= 0 ? fallback : Mathf.Clamp(look, 0, _set.variants.Count - 1);
    }

    private void EnsureInitialized()
    {
        if (_initialized) return;
        _initialized = true;
        _set = Resources.Load<PatientAppearanceSet>(PatientAppearanceSet.ResourceName);
        if (_set == null)
            Debug.LogWarning("[PatientAppearance] No PatientAppearanceSet in Resources; run Tools > Virtual Patient > Build Appearance Variants.");
        _renderers = GetComponentsInChildren<Renderer>(true);
        _originals = Array.ConvertAll(_renderers, r => r.sharedMaterials);
        // If a variant (or its fade copy) is already shown, translate back to the avatar's own materials.
        for (int i = 0; i < _originals.Length; i++)
            for (int m = 0; m < _originals[i].Length; m++)
            {
                DetectShownVariant(_originals[i][m]);
                _originals[i][m] = ToOriginal(_originals[i][m]);
            }
    }

    /// <summary>After a domain reload the component starts at variant 0 while the renderers may
    /// still show another variant: adopt the one whose materials are on screen.</summary>
    private void DetectShownVariant(Material shown)
    {
        if (shown == null || _set == null) return;
        for (int v = 0; v < _set.variants.Count; v++)
            foreach (PatientAppearanceSet.Slot s in _set.variants[v].slots)
                if (s.material == shown || (s.fade != null && s.fade == shown)) { _variant = v; return; }
    }

    private Material ToOriginal(Material shown)
    {
        if (shown == null || _set == null) return shown;
        foreach (PatientAppearanceSet.Variant v in _set.variants)
            foreach (PatientAppearanceSet.Slot s in v.slots)
                if (s.material == shown || (s.fade != null && s.fade == shown)) return s.original;
        // The opacity toggle may have swapped in the shared fade set at the time we were added.
        var fades = Resources.Load<SurfaceFadeMaterialSet>(SurfaceFadeMaterialSet.ResourceName);
        if (fades != null)
            foreach (SurfaceFadeMaterialSet.Entry e in fades.entries)
                if (e.fade != null && e.fade == shown) return e.original;
        return shown;
    }

    private PatientAppearanceSet.Variant CurrentVariantData() =>
        _set != null && _variant >= 0 && _variant < _set.variants.Count ? _set.variants[_variant] : null;

    private Material[] Map(Material[] originals)
    {
        PatientAppearanceSet.Variant v = CurrentVariantData();
        var result = new Material[originals.Length];
        for (int m = 0; m < originals.Length; m++)
        {
            result[m] = originals[m];
            if (v == null || originals[m] == null) continue;
            foreach (PatientAppearanceSet.Slot slot in v.slots)
            {
                if (slot.original == originals[m] && slot.material != null)
                {
                    result[m] = slot.material;
                    break;
                }
            }
        }
        return result;
    }

    private void Apply()
    {
        if (_set == null) return;
        for (int i = 0; i < _renderers.Length; i++)
            if (_renderers[i] != null) _renderers[i].sharedMaterials = Map(_originals[i]);
    }
}
