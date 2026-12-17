using TMPro;
using Tracking;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>Authors the Session B panel through Editor APIs, including the existing XR ray surface.</summary>
public static class MeasurementSessionSceneSetup
{
    [MenuItem("Tools/Tracking/Create Session B Panel")]
    public static void Build()
    {
        if (EditorApplication.isPlaying) throw new System.InvalidOperationException("Exit Play mode first.");
        var source = Object.FindFirstObjectByType<CaptureToggleUI>(FindObjectsInactive.Include);
        if (source == null) throw new System.InvalidOperationException("This scene has no CaptureToggleUI.");
        if (Object.FindFirstObjectByType<MeasurementSessionUI>(FindObjectsInactive.Include) != null)
            throw new System.InvalidOperationException("Session B panel already exists.");
        var serialized = new SerializedObject(source);
        var template = (UnityEngine.UI.Button)serialized.FindProperty("toggleButton").objectReferenceValue;
        var mainPanel = (RectTransform)template.transform.parent;
        var originalCanvas = mainPanel.GetComponentInParent<Canvas>();

        // Cloning the canvas preserves the headset's PlaneSurface/RayInteractable wiring,
        // including references within the clone. Remove its calibration owner and content.
        var canvasObject = Object.Instantiate(originalCanvas.gameObject);
        canvasObject.name = "MeasurementSessionCanvas";
        Undo.RegisterCreatedObjectUndo(canvasObject, "Create Session B panel");
        var oldOwner = canvasObject.GetComponent<CalibrationUIManager>();
        if (oldOwner != null) Object.DestroyImmediate(oldOwner);
        for (int i = canvasObject.transform.childCount - 1; i >= 0; i--)
            Object.DestroyImmediate(canvasObject.transform.GetChild(i).gameObject);
        canvasObject.SetActive(true);
        // Place beside BLE (whose right edge is x=1.346), clear of its ray targets.
        // This separate canvas stays visible when right B hides calibration tools.
        canvasObject.transform.position = new Vector3(1.60f, 1.30f, 1f);
        var canvasRect = (RectTransform)canvasObject.transform;
        canvasRect.sizeDelta = new Vector2(400f, 860f);

        var panelObject = new GameObject("Session B Panel", typeof(RectTransform),
            typeof(UnityEngine.UI.Image), typeof(UnityEngine.UI.VerticalLayoutGroup),
            typeof(UnityEngine.UI.ContentSizeFitter));
        panelObject.transform.SetParent(canvasObject.transform, false);
        var panel = (RectTransform)panelObject.transform;
        panel.anchorMin = panel.anchorMax = new Vector2(0.5f, 1f);
        panel.pivot = new Vector2(0.5f, 1f);
        panel.sizeDelta = new Vector2(400f, 860f);
        AdaptiveUi.CopyImageStyle(mainPanel.GetComponent<UnityEngine.UI.Image>(), panelObject.GetComponent<UnityEngine.UI.Image>());
        var layout = panelObject.GetComponent<UnityEngine.UI.VerticalLayoutGroup>();
        layout.padding = new RectOffset(12, 12, 12, 12);
        layout.spacing = 7f;
        layout.childControlWidth = layout.childControlHeight = true;
        layout.childForceExpandWidth = true;
        layout.childForceExpandHeight = false;
        panelObject.GetComponent<UnityEngine.UI.ContentSizeFitter>().verticalFit = UnityEngine.UI.ContentSizeFitter.FitMode.PreferredSize;
        var font = template.GetComponentInChildren<TMP_Text>(true);
        var header = Object.Instantiate(mainPanel.Find("Header").gameObject, panel);
        header.name = "Header";
        header.GetComponent<TMP_Text>().text = "Real-arm Session B";

        TMP_Text Text(string name, string value, float size)
        {
            var text = AdaptiveUi.CreateTextBlock(panel, name, template.GetComponent<UnityEngine.UI.Image>(), font, size);
            text.text = value;
            return text;
        }
        UnityEngine.UI.Button Button(Transform parent, string name, string value, float height = 40f)
        {
            var button = Object.Instantiate(template, parent);
            button.name = name;
            button.onClick = new UnityEngine.UI.Button.ButtonClickedEvent();
            button.GetComponentInChildren<TMP_Text>(true).text = value;
            var element = AdaptiveUi.GetOrAdd<UnityEngine.UI.LayoutElement>(button.gameObject);
            element.minHeight = element.preferredHeight = height;
            element.flexibleWidth = 1f;
            element.flexibleHeight = 0f;
            return button;
        }
        var status = Text("Session Status", "<b>0/6 sweeps saved | Condition scene</b>\nX: lag stopped | Capture OFF", 18f);
        var runs = new UnityEngine.UI.Button[6];
        for (int i = 0; i < runs.Length; i++)
            runs[i] = Button(panel, $"Measurement Run {i + 1}",
                $"{i + 1}   {TrackingSessionConditions.Conditions[MeasurementSessionUI.ConditionIndices[i]].Label}   |   {MeasurementSessionUI.Distances[i]}   |   Pending");
        var actionRow = AdaptiveUi.CreateRow(panel, "Measurement Actions", 44f, 6f);
        var start = Button(actionRow, "Start Measurement", "Start selected run");
        var cancel = Button(actionRow, "Cancel Measurement", "Cancel run");
        var condition = Button(panel, "Next Tracking Condition", "Y - Next condition");
        var lagRow = AdaptiveUi.CreateRow(panel, "Lag Actions", 44f, 6f);
        var lag = Button(lagRow, "Toggle Lag Recorder", "X - Start / stop lag");
        var lagFix = Button(lagRow, "Toggle Lag Fix", "Stick click - Lag fix");
        var guidance = Text("Run Guidance", "Select run 1, stand close (0.35-0.45 m), then start.\n" +
            "Slow + fast sweep; hold 0, -30, -60, -90, -110 deg.\n" +
            "Move both ways through the final 30s. Never Apply.", 17f);
        Text("Session Reminders", "<b>Between runs: B</b>\n" +
            "5x look away 5s; hand on arm 30s; top-down 30s.\n" +
            "Lag: X, sweep 60s, stick click, sweep 60s, X.\n" +
            "FPS: Capture OFF for 2 min; then back ON.\n" +
            "Right A: pin anchors | Right B: calibration panels", 16f);
        AdaptiveUi.FitButtonLabels(panel, 21f);
        var controller = Undo.AddComponent<MeasurementSessionUI>(source.gameObject);
        controller.Configure(status, guidance, runs, start, cancel, condition, lag, lagFix);
        EditorUtility.SetDirty(controller);
        Canvas.ForceUpdateCanvases();
        UnityEngine.UI.LayoutRebuilder.ForceRebuildLayoutImmediate(panel);
        EditorSceneManager.MarkSceneDirty(canvasObject.scene);
        Selection.activeGameObject = canvasObject;
    }
}
