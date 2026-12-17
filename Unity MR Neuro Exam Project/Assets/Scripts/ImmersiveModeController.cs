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
    [Tooltip("Environment materials using the ImmersiveClip shader. Maintained by 'Assign Clipped Materials'; the clip sphere itself is a global shader value, so materials not listed here are clipped too.")]
    [SerializeField] private List<Material> immersiveMaterials = new List<Material>();

    [Header("Slider")]
    [Tooltip("UI Slider (0..1) controlling immersion level.")]
    [SerializeField] private Slider immersionSlider;

    /// <summary>The UI immersion slider (its panel hosts the runtime-built patient controls).</summary>
    public Slider ImmersionUiSlider => immersionSlider;

    [Tooltip("3D Slider (0..1) controlling immersion level.")]
    [SerializeField] private XR3DSlider immersion3DSlider;

    [Header("Clip Sphere")]
    [Tooltip("Proxy sphere that is moved and scaled to match the clip boundary. Its renderer is disabled at runtime: a surface lying exactly on the boundary is always fully faded, so drawing it only cost two full-screen layers of overdraw.")]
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

    [Tooltip("Reveal the next group's objects while the slider approaches its level boundary.")]
    [SerializeField] private bool revealNextLevelEarly = true;

    [Tooltip("Radius at the end of the mixed level when the room starts revealing at the full level.")]
    [SerializeField] private float mixedEndRadius = 1.6f;

    [Tooltip("Slider value (0..1) at which the third group (level 2 objects: the full room) starts appearing, when 'Reveal Next Level Early' is on. The sphere radius curve is unchanged, so it fades in as the sphere grows over it.")]
    [Range(0f, 1f)]
    [SerializeField] private float fullGroupRevealSlider = 0.20f;

    // Level threshold constants (slider value 0..1)
    private const float LEVEL1_THRESHOLD = 0.33f;
    private const float LEVEL2_THRESHOLD = 0.66f;

    // Global shader values read by MRNeuro/ImmersiveClip (see Assets/Shaders/ImmersiveClip.hlsl).
    // Globals rather than per-material values: setting material properties at runtime writes
    // them into the .mat assets in the Editor (dirtying every immersive material on each play),
    // and it only reached materials that happened to be in the list.
    private static readonly int ClipSphere = Shader.PropertyToID("_ImmersiveClipSphere");
    private static readonly int ClipFadeWidth = Shader.PropertyToID("_ImmersiveClipFadeWidth");

    private int currentLevel = -1;
    private float currentRadius;
    private float lastSliderValue = float.NaN;
    private Vector3 lastCenter = new Vector3(float.NaN, float.NaN, float.NaN);
    private bool? level1Active;
    private bool? level2Active;

    // Environment renderers, collected once. Only those whose bounds reach into the fade band
    // carry ImmersiveFadeRendererFeature.BandRenderingLayer, so the band's depth and colour
    // passes skip the rest of the room (fully inside or outside) instead of re-transforming
    // every mesh twice a frame: the GPU stays free for the vision model.
    private Renderer[] bandCandidates;

    // The proxy sphere, when assigned, is the clip centre: place it wherever the boundary should
    // sit (it is only scaled here, never moved). Without it the patient root is the centre.
    private Transform ClipCenterSource => sphereTransform != null ? sphereTransform : patientRoot;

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
        if (sphereTransform != null
            && sphereTransform.TryGetComponent<Renderer>(out var sphereRenderer))
        {
            sphereRenderer.enabled = false;
        }
    }

    private void OnDestroy()
    {
        // Globals outlive the scene: stop clipping so another scene's immersive materials are
        // not cut by this scene's sphere.
        Shader.SetGlobalVector(ClipSphere, Vector4.zero);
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
        // The patient root follows the tracked robot, so keep the clip centre on it. Compared
        // against the last applied centre instead of Transform.hasChanged, which is shared
        // state other scripts may rely on and must not be reset here.
        if (ClipCenterSource != null && ClipCenterSource.position != lastCenter)
        {
            ApplyClipValues(currentRadius);
        }
    }

    // After all movement (grabbed equipment, the room following the patient) so the band
    // tags match this frame's bounds.
    private void LateUpdate()
    {
        if (ClipCenterSource != null)
            UpdateBandRenderers(lastCenter, currentRadius);
    }

    private void UpdateBandRenderers(Vector3 center, float radius)
    {
        if (bandCandidates == null)
        {
            var found = new List<Renderer>();
            CollectRenderers(level1Objects, found);
            CollectRenderers(level2Objects, found);
            bandCandidates = found.ToArray();
        }

        float inner = Mathf.Max(radius - Mathf.Max(fadeWidth, 0.001f), 0f);
        float innerSq = inner * inner;
        float outerSq = radius * radius;
        const uint bandBit = ImmersiveFadeRendererFeature.BandRenderingLayer;
        foreach (var r in bandCandidates)
        {
            if (r == null || !r.enabled || !r.gameObject.activeInHierarchy)
                continue;
            Bounds b = r.bounds;
            // Band shell = distances [inner, radius]. The box overlaps it when its nearest
            // point is inside the sphere and its farthest corner is past the inner radius.
            Vector3 far = Vector3.Max(b.max - center, center - b.min);
            bool inBand = b.SqrDistance(center) <= outerSq && far.sqrMagnitude >= innerSq;
            uint mask = r.renderingLayerMask;
            uint wanted = inBand ? mask | bandBit : mask & ~bandBit;
            if (wanted != mask)
                r.renderingLayerMask = wanted;
        }
    }

    private static void CollectRenderers(List<GameObject> group, List<Renderer> into)
    {
        if (group == null) return;
        foreach (var obj in group)
        {
            if (obj != null)
                into.AddRange(obj.GetComponentsInChildren<Renderer>(true));
        }
    }

    /// <summary>
    /// Force an immediate update of all clip values and visibility.
    /// Useful when the script is first enabled or when external changes occur.
    /// </summary>
    public void Refresh()
    {
        lastSliderValue = float.NaN;
        level1Active = level2Active = null;
        if (immersionSlider != null)
        {
            OnSliderChanged(immersionSlider.value);
        }
    }

    // ── Slider Handling ───────────────────────────────────────────

    private void OnSliderChanged(float sliderValue)
    {
        float t = Mathf.Clamp01(sliderValue);
        // Both sliders are linked and both notify us, so each drag step arrives twice.
        if (t == lastSliderValue)
            return;
        lastSliderValue = t;

        // Determine level and compute interpolated radius
        int newLevel;
        float radius;
        float transitionRadius = revealNextLevelEarly ? level2Radius : Mathf.Max(level1Radius, mixedEndRadius);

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
            radius = Mathf.Lerp(level1Radius, transitionRadius, localT);
        }
        else
        {
            newLevel = 2;
            // Map 0.66–1.00 → level2Radius → slightly beyond for overshoot room
            float localT = (t - LEVEL2_THRESHOLD) / (1.0f - LEVEL2_THRESHOLD);
            radius = Mathf.Lerp(transitionRadius, level2Radius * 1.25f, localT);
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

        bool showMixedGroup = revealNextLevelEarly ? t > 0.001f : t >= LEVEL1_THRESHOLD;
        bool showFullGroup = revealNextLevelEarly ? t >= fullGroupRevealSlider : t >= LEVEL2_THRESHOLD;
        SetGroupIfChanged(level1Objects, ref level1Active, showMixedGroup);
        SetGroupIfChanged(level2Objects, ref level2Active, showFullGroup);
    }

    // Slider drags call this every frame; only touch the hierarchy when a group actually flips.
    private static void SetGroupIfChanged(List<GameObject> objects, ref bool? current, bool active)
    {
        if (current == active) return;
        current = active;
        SetActiveGroup(objects, active);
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
        if (ClipCenterSource == null)
        {
            Debug.LogWarning("[ImmersiveModeController] patientRoot is not assigned.", this);
            return;
        }

        Vector3 center = ClipCenterSource.position;
        lastCenter = center;

        // A zero radius would read as "clipping disabled" in the shader; keep it just above.
        Shader.SetGlobalVector(ClipSphere, new Vector4(center.x, center.y, center.z, Mathf.Max(radius, 1e-4f)));
        Shader.SetGlobalFloat(ClipFadeWidth, fadeWidth);

        // Move and scale the visual clip sphere mesh to match the clip boundary
        if (sphereTransform != null)
        {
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
                            UseShaderRenderQueue(originalMat);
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
                            UseShaderRenderQueue(newMat);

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
        EditorUtility.SetDirty(this);

        AssetDatabase.SaveAssets();
        Debug.Log($"Assigned clipping materials. Generated {convertedMaterials.Count} new immersive materials and updated {immersiveMaterials.Count} materials total.", this);
#else
        Debug.LogWarning("AssignClippedMaterials must be run in the Unity Editor.", this);
#endif
    }

#if UNITY_EDITOR
    // Materials copied from transparent originals keep a custom queue (e.g. 3000), which would
    // override the shader's AlphaTest queue and draw the environment after the splat composite.
    private static void UseShaderRenderQueue(Material material)
    {
        if (material.renderQueue == material.shader.renderQueue) return;
        material.renderQueue = -1;
        EditorUtility.SetDirty(material);
    }
#endif
}
