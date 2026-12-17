using UnityEngine;
using UnityEngine.UI;
using TMPro;

namespace Tracking
{
    /// <summary>
    /// Segmented selector for the virtual patient's condition (one button per
    /// <see cref="PatientCondition"/>, the active one highlighted) plus the ankle reflex and
    /// clonus test buttons. Buttons are created by <see cref="CaptureToggleUI"/> from the panel's
    /// styles; this only wires them to <see cref="VirtualPatientBehaviour"/>.
    /// </summary>
    public sealed class PatientConditionUI : MonoBehaviour
    {
        private static readonly Color SelectedColor = new Color(0.2f, 0.5f, 1f);

        private VirtualPatientBehaviour _patient;
        private Button[] _conditionButtons = System.Array.Empty<Button>();
        private Color[] _normalColors = System.Array.Empty<Color>();
        private Slider _severitySlider;
        private TMP_Text _severityValue;
        private bool _updatingSeverity;
        private PatientAppearance _appearance;
        private Button _lookButton;
        private TMP_Text _lookLabel;
        private SoundDirector _sound;
        private Button _soundButton;
        private TMP_Text _soundLabel;

        /// <param name="conditionButtons">Indexed by <see cref="PatientCondition"/>.</param>
        public void Configure(VirtualPatientBehaviour patient, Button[] conditionButtons,
            Button reflexLeft, Button reflexRight, Button clonusLeft, Button clonusRight)
        {
            if (_patient != null) _patient.ConditionChanged -= Refresh;
            _patient = patient;
            _conditionButtons = conditionButtons ?? System.Array.Empty<Button>();
            _normalColors = System.Array.ConvertAll(_conditionButtons,
                b => b != null && b.image != null ? b.image.color : Color.white);

            for (int i = 0; i < _conditionButtons.Length; i++)
            {
                if (_conditionButtons[i] == null) continue;
                var condition = (PatientCondition)i;
                _conditionButtons[i].onClick.AddListener(() => _patient.SetCondition(condition));
            }
            Bind(reflexLeft, () => _patient.TriggerAnkleReflex(SplatArmAvatarFollower.ArmSide.Left));
            Bind(reflexRight, () => _patient.TriggerAnkleReflex(SplatArmAvatarFollower.ArmSide.Right));
            Bind(clonusLeft, () => _patient.TriggerAnkleClonus(SplatArmAvatarFollower.ArmSide.Left));
            Bind(clonusRight, () => _patient.TriggerAnkleClonus(SplatArmAvatarFollower.ArmSide.Right));

            if (_patient != null) _patient.ConditionChanged += Refresh;
            Refresh(_patient != null ? _patient.Condition : PatientCondition.Healthy);
        }

        /// <summary>Whole-number severity slider over the current condition's scale; re-ranges when
        /// the condition changes and is greyed out (value "-") for healthy.</summary>
        public void ConfigureSeverity(Slider slider, TMP_Text valueText)
        {
            if (_patient != null) _patient.SeverityChanged -= RefreshSeverity;
            if (_severitySlider != null) _severitySlider.onValueChanged.RemoveListener(OnSeveritySlider);
            _severitySlider = slider;
            _severityValue = valueText;
            if (_severitySlider == null || _patient == null) return;
            _severitySlider.wholeNumbers = true;
            _severitySlider.onValueChanged.AddListener(OnSeveritySlider);
            _patient.SeverityChanged += RefreshSeverity;
            RefreshSeverity(_patient.Severity);
        }

        /// <summary>"Look: name" button that cycles the avatar's appearance variants.</summary>
        public void ConfigureAppearance(PatientAppearance appearance, Button button)
        {
            if (_appearance != null) _appearance.VariantChanged -= RefreshLook;
            if (_lookButton != null) _lookButton.onClick.RemoveListener(OnLookClicked);
            _appearance = appearance;
            _lookButton = button;
            if (_appearance == null || _lookButton == null) return;
            _lookLabel = _lookButton.GetComponentInChildren<TMP_Text>(true);
            _lookButton.onClick.AddListener(OnLookClicked);
            _appearance.VariantChanged += RefreshLook;
            RefreshLook(_appearance.Variant);
        }

        private void OnLookClicked() => _appearance.NextVariant();

        /// <summary>"Sound: …" button cycling SoundDirector.Condition (Off → Ambient → Ambient +
        /// Masking). The director bootstraps itself after scene load, so it is resolved lazily.</summary>
        public void ConfigureSound(Button button)
        {
            if (_soundButton != null) _soundButton.onClick.RemoveListener(OnSoundClicked);
            _soundButton = button;
            if (_soundButton == null) return;
            _soundLabel = _soundButton.GetComponentInChildren<TMP_Text>(true);
            _soundButton.onClick.AddListener(OnSoundClicked);
            BindSound();
        }

        private void BindSound()
        {
            if (_sound != null || SoundDirector.Instance == null) { RefreshSound(); return; }
            _sound = SoundDirector.Instance;
            _sound.ConditionChanged += OnSoundChanged;
            RefreshSound();
        }

        private void Update()
        {
            if (_soundButton != null && _sound == null && SoundDirector.Instance != null) BindSound();
        }

        private void OnSoundClicked()
        {
            BindSound();
            if (_sound == null) return;
            int count = System.Enum.GetValues(typeof(SoundCondition)).Length;
            _sound.Condition = (SoundCondition)(((int)_sound.Condition + 1) % count);
        }

        private void OnSoundChanged(SoundCondition _) => RefreshSound();

        private void RefreshSound()
        {
            if (_soundLabel == null) return;
            if (_sound == null) { _soundLabel.text = "Sound: -"; return; }
            switch (_sound.Condition)
            {
                case SoundCondition.Off: _soundLabel.text = "Sound: Off"; break;
                case SoundCondition.Ambient: _soundLabel.text = "Sound: Ambient"; break;
                default: _soundLabel.text = "Sound: Ambient + Mask"; break;
            }
        }

        private void RefreshLook(int variant)
        {
            if (_lookLabel != null && _appearance != null)
                _lookLabel.text = "Look: " + _appearance.VariantName(_appearance.Variant);
        }

        private void OnSeveritySlider(float value)
        {
            if (_updatingSeverity || _patient == null) return;
            _patient.SetSeverity(Mathf.RoundToInt(value));
        }

        private void RefreshSeverity(int level)
        {
            if (_severitySlider == null || _patient == null) return;
            PatientCondition condition = _patient.Condition;
            int min = PatientSeverity.Min(condition), max = PatientSeverity.Max(condition);
            _updatingSeverity = true;
            if (max > min)
            {
                _severitySlider.minValue = min;
                _severitySlider.maxValue = max;
                _severitySlider.SetValueWithoutNotify(PatientSeverity.Clamp(condition, level));
                _severitySlider.interactable = true;
            }
            else
            {
                _severitySlider.minValue = 0f;
                _severitySlider.maxValue = 1f;
                _severitySlider.SetValueWithoutNotify(0f);
                _severitySlider.interactable = false;
            }
            _updatingSeverity = false;
            if (_severityValue != null)
                _severityValue.text = PatientSeverity.Label(condition, PatientSeverity.Clamp(condition, level));
        }

        private void OnDestroy()
        {
            if (_patient != null)
            {
                _patient.ConditionChanged -= Refresh;
                _patient.SeverityChanged -= RefreshSeverity;
            }
            if (_appearance != null) _appearance.VariantChanged -= RefreshLook;
            if (_sound != null) _sound.ConditionChanged -= OnSoundChanged;
        }

        private void Bind(Button button, UnityEngine.Events.UnityAction action)
        {
            if (button != null && _patient != null) button.onClick.AddListener(action);
        }

        private void Refresh(PatientCondition active)
        {
            for (int i = 0; i < _conditionButtons.Length; i++)
            {
                Button button = _conditionButtons[i];
                if (button == null || button.image == null) continue;
                button.image.color = i == (int)active ? SelectedColor : _normalColors[i];
            }
        }
    }
}
