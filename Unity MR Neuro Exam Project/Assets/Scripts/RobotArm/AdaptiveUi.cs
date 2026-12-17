using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Runtime layout fixes shared by the world-space panels.
///
/// The scene canvases were authored with fixed 200x50 button labels, top-aligned 14 pt
/// slider captions and fixed-height panels, so any text that changes at runtime (capture
/// counters, calibration monitors, BLE state) wrapped out of its button or ran off the
/// panel. These helpers make labels shrink to fit their button and panels follow their
/// content. They run at startup instead of rewriting the scene assets, the same approach
/// as <see cref="BLEConnectionUI"/>'s log viewport recovery, so both runtime scenes get
/// identical behaviour from one place.
/// </summary>
public static class AdaptiveUi
{
    public const float ButtonFontMax = 26f;
    public const float ButtonFontMin = 12f;
    public const float SliderRowFontMax = 18f;
    private const float CaptionMinWidth = 48f;

    private static readonly Vector2 ButtonLabelPadding = new Vector2(8f, 2f);

    /// <summary>Stretches every button label under <paramref name="root"/> over its button
    /// and lets TMP shrink it, so dynamic labels never spill outside the button.</summary>
    public static void FitButtonLabels(Transform root, float maxFontSize = ButtonFontMax)
    {
        if (root == null) return;
        foreach (Button button in root.GetComponentsInChildren<Button>(true))
        {
            TMP_Text label = button.GetComponentInChildren<TMP_Text>(true);
            if (label == null) continue;
            StretchToParent(label.rectTransform, ButtonLabelPadding);
            // The scene's Capture label (the template every tool button is cloned from)
            // carries -70 px side margins, which let text run past the button edges.
            label.margin = Vector4.zero;
            SetAutoSize(label, ButtonFontMin, maxFontSize, wrap: true);
        }
    }

    /// <summary>Slider rows are "Label | Slider | Value": centres the text vertically and lets
    /// long captions ("Angle", "Scale") and values ("-0.123 m") shrink instead of wrapping.</summary>
    public static void FitSliderRows(Transform root, float maxFontSize = SliderRowFontMax)
    {
        if (root == null) return;
        foreach (Slider slider in root.GetComponentsInChildren<Slider>(true))
        {
            Transform row = slider.transform.parent;
            if (row == null || row.GetComponent<HorizontalLayoutGroup>() == null) continue;

            int sliderIndex = slider.transform.GetSiblingIndex();
            for (int i = 0; i < row.childCount; i++)
            {
                TMP_Text text = row.GetChild(i).GetComponent<TMP_Text>();
                if (text == null) continue;
                SetAutoSize(text, 10f, maxFontSize, wrap: false);
                bool isValue = i > sliderIndex;
                text.alignment = isValue
                    ? TextAlignmentOptions.MidlineRight
                    : TextAlignmentOptions.MidlineLeft;

                // Captions were 30 px wide, which shrank "Angle"/"Scale" to unreadable sizes.
                LayoutElement layout = text.GetComponent<LayoutElement>();
                if (!isValue && layout != null && layout.preferredWidth < CaptionMinWidth)
                    layout.preferredWidth = CaptionMinWidth;
            }
        }
    }

    /// <summary>Makes a vertical-layout panel exactly as tall as its content while keeping
    /// its top edge where it was authored, so added or hidden rows grow and shrink the panel
    /// downward instead of overflowing it. Safe to call more than once.</summary>
    public static void FitPanelHeight(RectTransform panel)
    {
        if (panel == null) return;

        float height = panel.rect.height;
        Vector3 local = panel.localPosition;
        float top = local.y + (1f - panel.pivot.y) * height;

        panel.anchorMin = new Vector2(panel.anchorMin.x, 1f);
        panel.anchorMax = new Vector2(panel.anchorMax.x, 1f);
        panel.pivot = new Vector2(panel.pivot.x, 1f);
        panel.sizeDelta = new Vector2(panel.sizeDelta.x, height);
        panel.localPosition = new Vector3(local.x, top, local.z);

        ContentSizeFitter fitter = GetOrAdd<ContentSizeFitter>(panel.gameObject);
        fitter.horizontalFit = ContentSizeFitter.FitMode.Unconstrained;
        fitter.verticalFit = ContentSizeFitter.FitMode.PreferredSize;
    }

    /// <summary>Read-only text panel whose height follows its text (calibration and
    /// coverage monitors). Styled from an existing button so it matches the panel.</summary>
    public static TMP_Text CreateTextBlock(Transform parent, string name, Image styleSource,
        TMP_Text fontSource, float fontSize)
    {
        var block = new GameObject(name, typeof(RectTransform), typeof(Image), typeof(VerticalLayoutGroup));
        block.transform.SetParent(parent, false);

        Image background = block.GetComponent<Image>();
        CopyImageStyle(styleSource, background);
        background.raycastTarget = false;

        var layout = block.GetComponent<VerticalLayoutGroup>();
        layout.padding = new RectOffset(12, 12, 8, 8);
        layout.childControlWidth = true;
        layout.childControlHeight = true;
        layout.childForceExpandWidth = true;
        layout.childForceExpandHeight = false;

        var textObject = new GameObject("Text", typeof(RectTransform), typeof(TextMeshProUGUI));
        textObject.transform.SetParent(block.transform, false);
        var text = textObject.GetComponent<TextMeshProUGUI>();
        if (fontSource != null)
        {
            text.font = fontSource.font;
            text.color = fontSource.color;
        }
        text.fontSize = fontSize;
        text.enableAutoSizing = false;
        text.alignment = TextAlignmentOptions.TopLeft;
        text.textWrappingMode = TextWrappingModes.Normal;
        text.overflowMode = TextOverflowModes.Overflow;
        text.richText = true;
        text.raycastTarget = false;
        return text;
    }

    /// <summary>Horizontal row whose children share the width equally (button pairs,
    /// nudge buttons).</summary>
    public static RectTransform CreateRow(Transform parent, string name, float height, float spacing)
    {
        var row = new GameObject(name, typeof(RectTransform), typeof(HorizontalLayoutGroup), typeof(LayoutElement));
        row.transform.SetParent(parent, false);

        var layout = row.GetComponent<HorizontalLayoutGroup>();
        layout.spacing = spacing;
        layout.childControlWidth = true;
        layout.childControlHeight = true;
        layout.childForceExpandWidth = true;
        layout.childForceExpandHeight = true;

        var element = row.GetComponent<LayoutElement>();
        element.minHeight = height;
        element.preferredHeight = height;
        return (RectTransform)row.transform;
    }

    public static void StretchToParent(RectTransform rect, Vector2 padding)
    {
        rect.anchorMin = Vector2.zero;
        rect.anchorMax = Vector2.one;
        rect.pivot = new Vector2(0.5f, 0.5f);
        rect.offsetMin = padding;
        rect.offsetMax = -padding;
    }

    public static void SetAutoSize(TMP_Text text, float minSize, float maxSize, bool wrap)
    {
        text.enableAutoSizing = true;
        text.fontSizeMin = Mathf.Min(minSize, maxSize);
        text.fontSizeMax = maxSize;
        text.textWrappingMode = wrap ? TextWrappingModes.Normal : TextWrappingModes.NoWrap;
        text.overflowMode = TextOverflowModes.Ellipsis;
    }

    public static void CopyImageStyle(Image source, Image target)
    {
        if (source == null || target == null) return;
        target.sprite = source.sprite;
        target.type = source.type;
        target.pixelsPerUnitMultiplier = source.pixelsPerUnitMultiplier;
        target.color = source.color;
    }

    public static T GetOrAdd<T>(GameObject target) where T : Component
    {
        T component = target.GetComponent<T>();
        return component != null ? component : target.AddComponent<T>();
    }
}
