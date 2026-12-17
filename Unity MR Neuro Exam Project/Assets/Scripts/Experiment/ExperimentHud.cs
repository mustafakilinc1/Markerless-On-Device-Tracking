using UnityEngine;

namespace Experiment
{
    /// <summary>Tiny status text: bridge connected, last command, condition, session id tail. World-space
    /// TextMesh parented to the main camera (headset) plus OnGUI in the Editor.</summary>
    public sealed class ExperimentHud : MonoBehaviour
    {
        private ExperimentBridge _bridge;
        private TextMesh _text;
        private double _next;

        private void Update()
        {
            double now = Time.realtimeSinceStartupAsDouble;
            if (now < _next) return;
            _next = now + 0.5;
            if (_bridge == null) _bridge = GetComponent<ExperimentBridge>();
            if (_bridge == null) return;
            if (_text == null)
            {
                Camera cam = Camera.main;
                if (cam == null) return;
                var go = new GameObject("ExperimentHudText");
                go.transform.SetParent(cam.transform, false);
                go.transform.localPosition = new Vector3(-0.25f, -0.18f, 1.2f);
                _text = go.AddComponent<TextMesh>();
                _text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
                go.GetComponent<MeshRenderer>().sharedMaterial = _text.font.material;
                _text.characterSize = 0.012f;
                _text.fontSize = 48;
                _text.color = new Color(0.4f, 1f, 0.4f);
                _text.anchor = TextAnchor.UpperLeft;
            }
            _text.text = _bridge.HudText();
        }

#if UNITY_EDITOR
        private void OnGUI()
        {
            if (_bridge != null) GUI.Label(new Rect(8, 8, 520, 90), _bridge.HudText());
        }
#endif
    }
}
