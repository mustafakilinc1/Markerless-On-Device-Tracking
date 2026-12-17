using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>
    /// Presentation-only opacity slider (0–100 %) for the virtual patient avatar, so trainees
    /// can see the physical trainer through the patient and the splat arm (or the real arm in
    /// passthrough) can be aligned without the avatar's body in the way. Only the avatar's
    /// renderers and materials change; SplatArmAvatarFollower keeps running, so the avatar is
    /// still posed correctly whatever the opacity.
    ///
    /// 100 % draws the avatar's own materials, untouched. In between, opaque materials are
    /// swapped for pre-built MRNeuro/ImmersiveClip copies (<see cref="SurfaceFadeMaterialSet"/>)
    /// that fade through an MSAA sample mask: order-independent, depth-writing, and drawn before
    /// the Gaussian-splat composite exactly like the opaque avatar. Already-transparent lashes
    /// and brows scale their alpha. 0 % disables the renderers.
    /// </summary>
    public sealed class AvatarVisibilityToggle : MonoBehaviour
    {
        private static readonly int SurfaceFadeId = Shader.PropertyToID("_MRNeuroSurfaceFade");
        private static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");

        private Renderer[] _renderers = System.Array.Empty<Renderer>();
        private Material[][] _originalMaterials = System.Array.Empty<Material[]>();
        private Material[][] _fadeMaterials;
        private readonly List<(Material material, float alpha)> _alphaScaled = new List<(Material, float)>();
        private Transform _avatarRoot;
        private PatientAppearance _appearance;
        private Slider _slider;
        private TMP_Text _valueLabel;
        private float _opacity = 1f;
        private bool _showingFadeMaterials;

        public bool AvatarVisible => _opacity > 0f && _renderers.Length > 0;
        public float Opacity => _opacity;

        public void Configure(Transform avatarRoot, Slider slider, TMP_Text valueLabel)
        {
            if (_slider != null) _slider.onValueChanged.RemoveListener(SetOpacity);
            _slider = slider;
            _valueLabel = valueLabel;

            // Only renderers that are on now; anything the scene keeps off stays off.
            _renderers = avatarRoot != null
                ? System.Array.FindAll(avatarRoot.GetComponentsInChildren<Renderer>(true), r => r != null && r.enabled)
                : System.Array.Empty<Renderer>();
            _originalMaterials = System.Array.ConvertAll(_renderers, r => r.sharedMaterials);
            _avatarRoot = avatarRoot;
            _appearance = avatarRoot != null ? avatarRoot.GetComponentInChildren<PatientAppearance>(true) : null;
            PatientAppearance.Applied -= OnAppearanceApplied;
            PatientAppearance.Applied += OnAppearanceApplied;
            DestroyAlphaInstances();
            _fadeMaterials = BuildFadeMaterials();
            _showingFadeMaterials = false;
            _opacity = _renderers.Length > 0 ? 1f : 0f;

            if (_slider != null)
            {
                _slider.minValue = 0f;
                _slider.maxValue = 1f;
                _slider.wholeNumbers = false;
                _slider.interactable = _renderers.Length > 0;
                _slider.SetValueWithoutNotify(_opacity);
                if (_renderers.Length > 0) _slider.onValueChanged.AddListener(SetOpacity);
            }
            RefreshLabel();
            Debug.Log($"[AvatarVisibility] Bound {_renderers.Length} avatar renderer(s); " +
                (_fadeMaterials != null ? "partial opacity available." : "fade materials missing, slider is on/off only."));
        }

        public void SetVisible(bool visible) => SetOpacity(visible ? 1f : 0f);

        public void SetOpacity(float opacity)
        {
            _opacity = _renderers.Length > 0 ? Mathf.Clamp01(opacity) : 0f;
            // Without fade materials there is nothing between shown and hidden.
            if (_fadeMaterials == null) _opacity = _opacity >= 0.5f ? 1f : 0f;

            bool visible = _opacity > 0.005f;
            bool fade = visible && _opacity < 0.995f && _fadeMaterials != null;
            if (fade)
            {
                Shader.SetGlobalFloat(SurfaceFadeId, _opacity);
                foreach ((Material material, float alpha) in _alphaScaled)
                {
                    Color c = material.GetColor(BaseColorId);
                    c.a = alpha * _opacity;
                    material.SetColor(BaseColorId, c);
                }
            }

            for (int i = 0; i < _renderers.Length; i++)
            {
                Renderer r = _renderers[i];
                if (r == null) continue;
                r.enabled = visible;
                if (fade != _showingFadeMaterials)
                    r.sharedMaterials = fade ? _fadeMaterials[i] : _originalMaterials[i];
            }
            _showingFadeMaterials = fade;

            if (_slider != null) _slider.SetValueWithoutNotify(_opacity);
            RefreshLabel();
        }

        /// <summary>Per-renderer material arrays for partial opacity, or null when the
        /// pre-built set is missing (run Tools > Virtual Patient > Build Fade Materials).</summary>
        private Material[][] BuildFadeMaterials()
        {
            var set = Resources.Load<SurfaceFadeMaterialSet>(SurfaceFadeMaterialSet.ResourceName);
            if (set == null || _renderers.Length == 0)
            {
                if (_renderers.Length > 0)
                    Debug.LogWarning("[AvatarVisibility] No SurfaceFadeMaterialSet in Resources.");
                return null;
            }

            var instances = new Dictionary<Material, Material>();
            var missing = new HashSet<string>();
            var result = new Material[_renderers.Length][];
            for (int i = 0; i < _renderers.Length; i++)
            {
                Material[] originals = _originalMaterials[i];
                var faded = new Material[originals.Length];
                for (int m = 0; m < originals.Length; m++)
                {
                    Material original = originals[m];
                    faded[m] = original;
                    if (original == null) continue;
                    // The patient's current appearance variant brings its own fade materials.
                    SurfaceFadeMaterialSet.Entry entry;
                    if (_appearance != null && _appearance.TryGetFade(original, out var variantMode, out Material variantFade))
                        entry = new SurfaceFadeMaterialSet.Entry { original = original, mode = variantMode, fade = variantFade };
                    else if (!set.TryGet(original, out entry))
                    {
                        missing.Add(original.name);
                        continue;
                    }
                    switch (entry.mode)
                    {
                        case SurfaceFadeMaterialSet.FadeMode.Coverage:
                            if (entry.fade != null) faded[m] = entry.fade;
                            break;
                        case SurfaceFadeMaterialSet.FadeMode.Hide:
                            if (set.hiddenMaterial != null) faded[m] = set.hiddenMaterial;
                            break;
                        case SurfaceFadeMaterialSet.FadeMode.ScaleAlpha:
                            // Instanced so the shared asset's colour is never written.
                            if (!instances.TryGetValue(original, out Material instance))
                            {
                                instance = new Material(original) { name = original.name + " (fade)" };
                                instances[original] = instance;
                                _alphaScaled.Add((instance, original.GetColor(BaseColorId).a));
                            }
                            faded[m] = instance;
                            break;
                    }
                }
                result[i] = faded;
            }
            if (missing.Count > 0)
                Debug.LogWarning("[AvatarVisibility] No fade material for " + string.Join(", ", missing) +
                    "; they stay opaque while faded. Re-run Tools > Virtual Patient > Build Fade Materials.");
            return result;
        }

        /// <summary>A PatientAppearance variant changed: take its materials as the opaque set,
        /// rebuild the fade set around them and re-apply the current opacity.</summary>
        private void OnAppearanceApplied(PatientAppearance appearance)
        {
            if (appearance == null || _avatarRoot == null || _renderers.Length == 0) return;
            if (appearance.transform != _avatarRoot && !appearance.transform.IsChildOf(_avatarRoot) &&
                !_avatarRoot.IsChildOf(appearance.transform)) return;
            _appearance = appearance;
            for (int i = 0; i < _renderers.Length; i++)
            {
                Material[] current = _renderers[i] != null ? appearance.CurrentMaterials(_renderers[i]) : null;
                if (current != null) _originalMaterials[i] = current;
            }
            DestroyAlphaInstances();
            _fadeMaterials = BuildFadeMaterials();
            // The appearance just wrote opaque materials over whatever was showing.
            _showingFadeMaterials = false;
            SetOpacity(_opacity);
        }

        private void DestroyAlphaInstances()
        {
            foreach ((Material material, float _) in _alphaScaled)
                if (material != null) Destroy(material);
            _alphaScaled.Clear();
        }

        private void OnDestroy()
        {
            PatientAppearance.Applied -= OnAppearanceApplied;
            if (_slider != null) _slider.onValueChanged.RemoveListener(SetOpacity);
            DestroyAlphaInstances();
        }

        private void RefreshLabel()
        {
            if (_valueLabel == null) return;
            _valueLabel.text = _renderers.Length == 0 ? "n/a" : $"{Mathf.RoundToInt(_opacity * 100f)}%";
        }
    }
}
