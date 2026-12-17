using GaussianSplatting.Runtime;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>
    /// Presentation-only opacity slider (0–100 %) for the robot arm Gaussian splats, driving
    /// <see cref="GaussianSplatRenderer.m_OpacityScale"/>.
    ///
    /// At 0 % every renderer is disabled, because opacity 0 is not "off": an enabled renderer
    /// still sorts and draws every splat. Disabling frees the renderer's GPU buffers, which only
    /// the DenseGPU tracking backend reads. The SparseAnalytic backend and
    /// SplatArmAvatarFollower use asset bounds and splat positions, which stay available.
    /// </summary>
    public sealed class GaussianSplatVisibilityToggle : MonoBehaviour
    {
        private GaussianSplatRenderer[] _renderers = System.Array.Empty<GaussianSplatRenderer>();
        private float[] _authoredOpacity = System.Array.Empty<float>();
        private Slider _slider;
        private TMP_Text _valueLabel;
        private float _opacity;
        private float _lastVisibleOpacity = 1f;

        /// <summary>Opacity the 3DGS slider starts at (0-1).</summary>
        public const float StartupOpacity = 0f;

        /// <summary>Instance id ("" = the arm slider, "leg" = the leg slider). Several instances can live on one GameObject.</summary>
        public string Id { get; private set; } = "";

        // Renderer -> owning instance, so two instances never drive the same renderer.
        private static readonly System.Collections.Generic.Dictionary<GaussianSplatRenderer, GaussianSplatVisibilityToggle> Owners =
            new System.Collections.Generic.Dictionary<GaussianSplatRenderer, GaussianSplatVisibilityToggle>();

        /// <summary>
        /// Returns the toggle with this id on <paramref name="host"/>, adding one if needed. Use this (not
        /// GetComponent) for the arm ("") and the leg ("leg") so the two slider instances stay independent.
        /// </summary>
        public static GaussianSplatVisibilityToggle GetOrAdd(GameObject host, string id)
        {
            id = id ?? "";
            foreach (var t in host.GetComponents<GaussianSplatVisibilityToggle>())
                if (t.Id == id) return t;
            var n = host.AddComponent<GaussianSplatVisibilityToggle>();
            n.Id = id;
            return n;
        }

        public bool ModelVisible => _opacity > 0f && _renderers.Length > 0;
        public float Opacity => _opacity;
        public int RendererCount => _renderers.Length;

        public void Configure(Transform splatRoot, Slider slider, TMP_Text valueLabel)
        {
            if (_slider != null) _slider.onValueChanged.RemoveListener(SetOpacity);
            _slider = slider;
            _valueLabel = valueLabel;

            foreach (var r in _renderers)
                if (r != null && Owners.TryGetValue(r, out var o) && o == this) Owners.Remove(r);
            _renderers = splatRoot != null
                ? System.Array.FindAll(splatRoot.GetComponentsInChildren<GaussianSplatRenderer>(true),
                    r => r != null && (!Owners.TryGetValue(r, out var o) || o == null || o == this))
                : System.Array.Empty<GaussianSplatRenderer>();
            foreach (var r in _renderers) Owners[r] = this;
            _authoredOpacity = new float[_renderers.Length];

            bool anyDrawn = false;
            for (int i = 0; i < _renderers.Length; i++)
            {
                GaussianSplatRenderer renderer = _renderers[i];
                // 100 % on the slider is the authored opacity (an authored 0 means "hidden",
                // so it maps to fully opaque instead).
                _authoredOpacity[i] = renderer.m_OpacityScale > 0f ? renderer.m_OpacityScale : 1f;
                anyDrawn |= renderer.enabled && renderer.m_OpacityScale > 0f;
            }
            _opacity = anyDrawn ? 1f : 0f;

            if (_slider != null)
            {
                _slider.minValue = 0f;
                _slider.maxValue = 1f;
                _slider.wholeNumbers = false;
                _slider.interactable = _renderers.Length > 0;
                _slider.SetValueWithoutNotify(_opacity);
                if (_renderers.Length > 0) _slider.onValueChanged.AddListener(SetOpacity);
            }

            if (_renderers.Length == 0)
                Debug.Log("[3DGSVisibility] No Gaussian splat renderers under the robot arm root; " +
                    "the 3DGS model is not drawn in this scene.");
            RefreshLabel();
            Debug.Log($"[3DGSVisibility{(Id.Length > 0 ? ":" + Id : "")}] Bound {_renderers.Length} robot arm splat renderer(s). Opacity={_opacity:P0}");
            // Startup state: opacity scale = StartupOpacity (0 %), but the renderers stay ENABLED
            // (never deactivate the arm splats). Only moving the slider uses the enabled=false path.
            if (_renderers.Length > 0)
            {
                _opacity = Mathf.Clamp01(StartupOpacity);
                for (int i = 0; i < _renderers.Length; i++)
                    if (_renderers[i] != null) _renderers[i].m_OpacityScale = _authoredOpacity[i] * _opacity;
                if (_slider != null) _slider.SetValueWithoutNotify(_opacity);
                RefreshLabel();
                Debug.Log($"[3DGSVisibility] Startup opacity={_opacity:P0} (renderers left enabled).");
            }
            else SetOpacity(_opacity);
        }

        public void SetVisible(bool visible) => SetOpacity(visible ? _lastVisibleOpacity : 0f);

        public void SetOpacity(float opacity)
        {
            _opacity = _renderers.Length > 0 ? Mathf.Clamp01(opacity) : 0f;
            if (_opacity > 0f) _lastVisibleOpacity = _opacity;

            for (int i = 0; i < _renderers.Length; i++)
            {
                GaussianSplatRenderer renderer = _renderers[i];
                if (renderer == null) continue;
                renderer.m_OpacityScale = _authoredOpacity[i] * _opacity;
                renderer.enabled = _opacity > 0f;
            }

            if (_slider != null) _slider.SetValueWithoutNotify(_opacity);
            RefreshLabel();
        }

        private void OnDestroy()
        {
            foreach (var r in _renderers)
                if (r != null && Owners.TryGetValue(r, out var o) && o == this) Owners.Remove(r);
            if (_slider != null) _slider.onValueChanged.RemoveListener(SetOpacity);
        }

        private void RefreshLabel()
        {
            if (_valueLabel == null) return;
            _valueLabel.text = _renderers.Length == 0 ? "n/a" : $"{Mathf.RoundToInt(_opacity * 100f)}%";
        }
    }
}
