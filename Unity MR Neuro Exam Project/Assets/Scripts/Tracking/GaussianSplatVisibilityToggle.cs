using GaussianSplatting.Runtime;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>
    /// Presentation-only visibility switch for the robot arm Gaussian splats.
    /// Renderers remain enabled so their GPU geometry buffers stay available to
    /// keypoint tracking, FK geometry, and capture code.
    /// </summary>
    public sealed class GaussianSplatVisibilityToggle : MonoBehaviour
    {
        private GaussianSplatRenderer[] _renderers = System.Array.Empty<GaussianSplatRenderer>();
        private float[] _visibleOpacity = System.Array.Empty<float>();
        private Button _button;
        private TMP_Text _label;
        private bool _modelVisible = true;

        public bool ModelVisible => _modelVisible;
        public int RendererCount => _renderers.Length;

        public void Configure(Transform splatRoot, Button button, TMP_Text label)
        {
            if (_button != null)
                _button.onClick.RemoveListener(ToggleVisibility);

            _button = button;
            _label = label;
            _renderers = splatRoot != null
                ? splatRoot.GetComponentsInChildren<GaussianSplatRenderer>(true)
                : System.Array.Empty<GaussianSplatRenderer>();
            _visibleOpacity = new float[_renderers.Length];

            _modelVisible = false;
            for (int i = 0; i < _renderers.Length; i++)
            {
                GaussianSplatRenderer renderer = _renderers[i];
                if (renderer == null) continue;

                _visibleOpacity[i] = Mathf.Max(renderer.m_OpacityScale, 0.05f);
                if (renderer.m_OpacityScale > 0f)
                    _modelVisible = true;
            }

            // An absent target is not treated as a visible model. Disable the
            // control so the operator gets an honest state instead of a no-op.
            if (_renderers.Length == 0)
            {
                _modelVisible = false;
                if (_button != null) _button.interactable = false;
                Debug.LogWarning("[3DGSVisibility] No Gaussian splat renderers found under the robot arm root.");
            }
            else if (_button != null)
            {
                _button.interactable = true;
                _button.onClick.AddListener(ToggleVisibility);
            }

            RefreshLabel();
            Debug.Log($"[3DGSVisibility] Bound {_renderers.Length} robot arm splat renderer(s). " +
                $"Visible={_modelVisible}");
        }

        public void ToggleVisibility()
        {
            SetVisible(!_modelVisible);
        }

        public void SetVisible(bool visible)
        {
            _modelVisible = visible && _renderers.Length > 0;

            for (int i = 0; i < _renderers.Length; i++)
            {
                GaussianSplatRenderer renderer = _renderers[i];
                if (renderer == null) continue;
                renderer.m_OpacityScale = _modelVisible ? _visibleOpacity[i] : 0f;
            }

            RefreshLabel();
            Debug.Log($"[3DGSVisibility] Robot arm model visible → {_modelVisible}");
        }

        private void OnDestroy()
        {
            if (_button != null)
                _button.onClick.RemoveListener(ToggleVisibility);
        }

        private void RefreshLabel()
        {
            if (_label == null) return;
            _label.text = _renderers.Length == 0
                ? "3DGS Model (not found)"
                : _modelVisible ? "Hide 3DGS Model" : "Show 3DGS Model";
        }
    }
}
