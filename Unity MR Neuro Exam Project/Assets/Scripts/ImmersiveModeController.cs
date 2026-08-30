using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
#if UNITY_EDITOR
using UnityEditor;
#endif


/// <summary>
/// Controls variable immersion levels via a UI slider.
/// Maps slider value (0..1) to 3 discrete immersion levels:
///   Level 0 (0.00–0.33): Full MR – only the virtual patient visible
///   Level 1 (0.33–0.66): Mixed – patient + floor + furniture
///   Level 2 (0.66–1.00): Fully virtual environment
///
/// Within each level zone, the clip sphere radius interpolates smoothly
/// so the visual transition is continuous. Assigned GameObject groups
/// are enabled/disabled when crossing a level boundary.
/// </summary>
public class ImmersiveModeController : MonoBehaviour
{
    [Header("Origin / Patient Root")]
    [Tooltip("The virtual patient's root Transform. The clip sphere is centered at this position.")]
    [SerializeField] private Transform patientRoot;

    [Header("Environment Object Groups")]
    [Tooltip("Objects always visible (patient). Enabled at Level 0+.")]
    [SerializeField] private List<GameObject> level0Objects = new List<GameObject>();

    [Tooltip("Objects visible in mixed reality (floor, furniture). Enabled at Level 1+.")]
    [SerializeField] private List<GameObject> level1Objects = new List<GameObject>();

    [Tooltip("Objects visible only in full virtual environment. Enabled at Level 2+.")]
    [SerializeField] private List<GameObject> level2Objects = new List<GameObject>();

    [Header("Materials")]
    [Tooltip("All environment materials using the ImmersiveClip shader.")]
    [SerializeField] private List<Material> immersiveMaterials = new List<Material>();

    [Header("Slider")]
    [Tooltip("UI Slider (0..1) controlling immersion level.")]
    [SerializeField] private Slider immersionSlider;

    [Tooltip("3D Slider (0..1) controlling immersion level.")]
    [SerializeField] private XR3DSlider immersion3DSlider;

    [Header("Clip Sphere")]
    [Tooltip("The visible sphere GameObject whose material uses URP_ImmersiveClip shader. Its scale is driven by the clip radius.")]
    [SerializeField] private Transform sphereTransform;

    [Header("Sphere Radii")]
    [Tooltip("Clip sphere radius at Level 0 (Full MR - patient only).")]
    [SerializeField] private float level0Radius = 0.5f;

    [Tooltip("Clip sphere radius at Level 1 (Mixed - patient + floor/furniture).")]
    [SerializeField] private float level1Radius = 3.0f;

    [Tooltip("Clip sphere radius at Level 2 (Full virtual environment).")]
    [SerializeField] private float level2Radius = 10.0f;

    [Header("Transition")]
    [Tooltip("Width of the gradient transparency band at the sphere's edge.")]
    [SerializeField] private float fadeWidth = 0.3f;

    // Level threshold constants (slider value 0..1)
    private const float LEVEL1_THRESHOLD = 0.33f;
    private const float LEVEL2_THRESHOLD = 0.66f;

    // Cached shader property IDs (avoids per-frame string hash)
    private static readonly int ClipCenter = Shader.PropertyToID("_ClipCenter");
    private static readonly int ClipRadius = Shader.PropertyToID("_ClipRadius");
    private static readonly int ClipFadeWidth = Shader.PropertyToID("_ClipFadeWidth");

    private int currentLevel = -1;
    private float currentRadius;

    private void Awake()
    {
        // This sphere is only a visual representation of the shader clip boundary.
        // A solid collider here blocks XRI far rays before they can reach objects on
        // the opposite side (notably the four spatial-anchor markers).
        if (sphereTransform != null
            && sphereTransform.TryGetComponent<Collider>(out var sphereCollider))
        {
            sphereCollider.enabled = false;
        }
    }

    private void Start()
    {
        if (immersion3DSlider != null)
        {
            Debug.Log($"[ImmersiveModeController] Initializing 3D Slider. Current Value: {immersion3DSlider.value}", this);
            OnSliderChanged(immersion3DSlider.value);
        }
    }

    // ── Unity Events ──────────────────────────────────────────────

    private void OnEnable()
    {
        if (immersionSlider != null)
        {
            immersionSlider.onValueChanged.AddListener(OnSliderChanged);
            // Apply initial value
            OnSliderChanged(immersionSlider.value);
        }
        if (immersion3DSlider != null)
        {
            immersion3DSlider.onValueChanged.AddListener(OnSliderChanged);
            // Apply initial value
            OnSliderChanged(immersion3DSlider.Value);
        }
    }

    private void OnDisable()
    {
        if (immersionSlider != null)
        {
            immersionSlider.onValueChanged.RemoveListener(OnSliderChanged);
        }
        if (immersion3DSlider != null)
        {
            immersion3DSlider.onValueChanged.RemoveListener(OnSliderChanged);
        }
    }

    private void Update()
    {
        // If the patient moves (e.g., animated), update clip center each frame
        if (patientRoot != null && patientRoot.hasChanged)
        {
            ApplyClipValues(currentRadius);
            patientRoot.hasChanged = false;
        }
    }

    /// <summary>
    /// Force an immediate update of all clip values and visibility.
    /// Useful when the script is first enabled or when external changes occur.
    /// </summary>
    public void Refresh()
    {
        if (immersionSlider != null)
        {
            OnSliderChanged(immersionSlider.value);
        }
    }

    // ── Slider Handling ───────────────────────────────────────────

    private void OnSliderChanged(float sliderValue)
    {
        // Debug.Log($"[ImmersiveModeController] OnSliderChanged: {sliderValue:F2}", this);
        float t = Mathf.Clamp01(sliderValue);

        // Determine level and compute interpolated radius
        int newLevel;
        float radius;

        if (t < LEVEL1_THRESHOLD)
        {
            newLevel = 0;
            // Map 0.00–0.33 → level0Radius → level1Radius
            float localT = t / LEVEL1_THRESHOLD;                      // 0..1 within Level 0 zone
            radius = Mathf.Lerp(level0Radius, level1Radius, localT);
        }
        else if (t < LEVEL2_THRESHOLD)
        {
            newLevel = 1;
            // Map 0.33–0.66 → level1Radius → level2Radius
            float localT = (t - LEVEL1_THRESHOLD) / (LEVEL2_THRESHOLD - LEVEL1_THRESHOLD);
            radius = Mathf.Lerp(level1Radius, level2Radius, localT);
        }
        else
        {
            newLevel = 2;
            // Map 0.66–1.00 → level2Radius → slightly beyond for overshoot room
            float localT = (t - LEVEL2_THRESHOLD) / (1.0f - LEVEL2_THRESHOLD);
            radius = Mathf.Lerp(level2Radius, level2Radius * 1.25f, localT);
        }

        currentRadius = radius;
        currentLevel = newLevel;

        // Update visibility based on transition thresholds
        // We enable the "next" level's objects early so they can be smoothly clipped in
        UpdateObjectVisibility(t);

        // Always update shader properties for smooth visual transition
        ApplyClipValues(radius);
    }

    // ── Object Group Visibility ───────────────────────────────────

    private void UpdateObjectVisibility(float t)
    {
        // Level 0 objects (Patient) are always on
        SetActiveGroup(level0Objects, true);

        // Level 1 objects (Floor/Furniture) should be active as soon as they start to reveal
        // This allows them to be smoothly clipped in/out by the shader
        SetActiveGroup(level1Objects, t > 0.001f);

        // Level 2 objects (Environment) should be active when the sphere grows towards them
        SetActiveGroup(level2Objects, t > LEVEL1_THRESHOLD);

        // Log only on significant changes or for debugging
        // Debug.Log($"[ImmersiveModeController] Radius: {currentRadius:F2} - Level: {currentLevel}");
    }

    private static void SetActiveGroup(List<GameObject> objects, bool active)
    {
        if (objects == null) return;
        foreach (GameObject obj in objects)
        {
            if (obj != null) obj.SetActive(active);
        }
    }

    private static int CountActive(List<GameObject> objects)
    {
        if (objects == null) return 0;
        int count = 0;
        foreach (GameObject obj in objects)
        {
            if (obj != null && obj.activeSelf) count++;
        }
        return count;
    }

    // ── Shader Property Updates ───────────────────────────────────

    private void ApplyClipValues(float radius)
    {
        if (patientRoot == null)
        {
            Debug.LogWarning("[ImmersiveModeController] patientRoot is not assigned.", this);
            return;
        }

        Vector3 center = patientRoot.position;

        // Update shader properties
        foreach (Material material in immersiveMaterials)
        {
            if (material == null) continue;

            material.SetVector(ClipCenter, center);
            material.SetFloat(ClipRadius, radius);
            material.SetFloat(ClipFadeWidth, fadeWidth);
        }

        // Move and scale the visual clip sphere mesh to match the clip boundary
        if (sphereTransform != null)
        {
            sphereTransform.position = center;
            float sphereDiameter = radius * 2f;
            sphereTransform.localScale = new Vector3(sphereDiameter, sphereDiameter, sphereDiameter);
        }
    }

    // ── Public API ────────────────────────────────────────────────

    /// <summary>
    /// Register an additional material at runtime (e.g., after creating new objects).
    /// </summary>
    public void AddMaterial(Material material)
    {
        if (material != null && !immersiveMaterials.Contains(material))
        {
            immersiveMaterials.Add(material);
        }
    }

    /// <summary>
    /// Returns the current immersion level (0, 1, or 2).
    /// </summary>
    public int GetCurrentLevel()
    {
        return currentLevel;
    }

    [ContextMenu("Assign Clipped Materials")]
    public void AssignClippedMaterials()
    {
#if UNITY_EDITOR
        Shader clipShader = Shader.Find("MRNeuro/ImmersiveClip");
        if (clipShader == null)
        {
            Debug.LogError("Could not find shader MRNeuro/ImmersiveClip", this);
            return;
        }

        Dictionary<Material, Material> convertedMaterials = new Dictionary<Material, Material>();
        List<Material> allUsedImmersiveMaterials = new List<Material>();

        string saveFolder = "Assets/Materials/GeneratedImmersive";
        if (!AssetDatabase.IsValidFolder(saveFolder))
        {
            string[] folders = saveFolder.Split('/');
            string parent = "Assets";
            for (int i = 1; i < folders.Length; i++)
            {
                if (!AssetDatabase.IsValidFolder(parent + "/" + folders[i]))
                {
                    AssetDatabase.CreateFolder(parent, folders[i]);
                }
                parent += "/" + folders[i];
            }
        }

        void ProcessGroup(List<GameObject> group)
        {
            foreach (var obj in group)
            {
                if (obj == null) continue;
                foreach (var renderer in obj.GetComponentsInChildren<Renderer>(true))
                {
                    Material[] mats = renderer.sharedMaterials;
                    bool changed = false;

                    for (int i = 0; i < mats.Length; i++)
                    {
                        Material originalMat = mats[i];
                        if (originalMat == null) continue;

                        if (originalMat.shader == clipShader)
                        {
                            if (!allUsedImmersiveMaterials.Contains(originalMat))
                                allUsedImmersiveMaterials.Add(originalMat);
                            continue;
                        }

                        if (convertedMaterials.TryGetValue(originalMat, out Material existingConverted))
                        {
                            mats[i] = existingConverted;
                            changed = true;
                        }
                        else
                        {
                            Material newMat = new Material(originalMat);
                            newMat.shader = clipShader;
                            
                            string assetPath = $"{saveFolder}/{originalMat.name}_Immersive.mat";
                            assetPath = AssetDatabase.GenerateUniqueAssetPath(assetPath);
                            AssetDatabase.CreateAsset(newMat, assetPath);
                            
                            convertedMaterials[originalMat] = newMat;
                            allUsedImmersiveMaterials.Add(newMat);
                            
                            mats[i] = newMat;
                            changed = true;
                        }
                    }

                    if (changed)
                    {
                        renderer.sharedMaterials = mats;
                        EditorUtility.SetDirty(renderer);
                    }
                }
            }
        }

        ProcessGroup(level1Objects);
        ProcessGroup(level2Objects);

        if (sphereTransform != null)
        {
            Renderer sphereRenderer = sphereTransform.GetComponent<Renderer>();
            if (sphereRenderer != null && sphereRenderer.sharedMaterial != null)
            {
                if (!allUsedImmersiveMaterials.Contains(sphereRenderer.sharedMaterial))
                    allUsedImmersiveMaterials.Add(sphereRenderer.sharedMaterial);
            }
        }

        immersiveMaterials = allUsedImmersiveMaterials;

        AssetDatabase.SaveAssets();
        Debug.Log($"Assigned clipping materials. Generated {convertedMaterials.Count} new immersive materials and updated {immersiveMaterials.Count} materials total.", this);
#else
        Debug.LogWarning("AssignClippedMaterials must be run in the Unity Editor.", this);
#endif
    }
}
