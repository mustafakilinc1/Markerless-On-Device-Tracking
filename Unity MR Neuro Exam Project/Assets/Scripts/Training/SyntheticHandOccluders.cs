using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Puts examiner hands on the synthetic forearm for SyntheticKeypointDataGenerator.
///
/// In a neuro exam the examiner holds the patient's forearm — at the wrist, along the
/// shaft, or supporting the elbow — so on device a hand routinely covers part of the arm.
/// The old generator's only occluders were flat colour rectangles (disabled). This renders
/// real hand meshes (the rigged XR Hands sample models) that wrap around the forearm,
/// depth-tested against the splats, so a hand in front hides the arm and one behind it is
/// hidden by the arm.
///
/// Per frame: with <see cref="handProbability"/> one hand, sometimes a second, each either
/// GRIPPING (palm on the forearm surface, fingers wrapped around the shaft) or HOVERING
/// (open hand near the arm, about to take it). Hand size follows the rendered forearm,
/// skin tones and exam-glove colours vary, and a key light varies so the Lit hands are not
/// uniformly shaded.
///
/// Labels: a keypoint covered by a hand stays visible (its position is still defined by
/// the rest of the forearm, and that is exactly what the network must learn to infer);
/// <see cref="Occludes"/> lets the generator flag it as hand_occluded for analysis.
///
/// Model conventions (both XR Hands sample models, checked 2026-10-14): fingers along
/// local +Z, palm facing local -Y, wrist-to-fingertip ~0.174 m at scale 1, finger bones
/// curl toward the palm under a positive rotation about their local X axis. The right
/// hand's thumb is on -X, the left hand's on +X.
/// </summary>
public class SyntheticHandOccluders : MonoBehaviour
{
    [Tooltip("XR Hands sample RightHand.fbx (Assets/Samples/XR Hands/.../Models).")]
    public GameObject rightHandModel;
    [Tooltip("XR Hands sample LeftHand.fbx.")]
    public GameObject leftHandModel;

    [Header("How often")]
    [Range(0f, 1f)] public float handProbability = 0.45f;
    [Range(0f, 1f)] public float secondHandProbability = 0.25f;
    [Tooltip("Share of hands that hover near the arm instead of gripping it.")]
    [Range(0f, 1f)] public float hoverProbability = 0.25f;

    [Header("Placement (fractions of the rendered elbow→tip length)")]
    [Tooltip("Where along the forearm the palm sits: 0 = elbow, 1 = tip.")]
    public Vector2 gripAlongForearm = new Vector2(0.05f, 1.05f);
    [Tooltip("Hand length (wrist to middle fingertip) relative to the forearm. A ~0.19 m " +
             "hand on the 0.46 m physical forearm is ~0.41.")]
    public Vector2 handLengthFraction = new Vector2(0.34f, 0.48f);
    [Tooltip("Forearm shaft radius: how far from the elbow→tip line the palm rests. " +
             "Measured on the cleaned final_robot forearm: the opaque surface sits 0.13-0.16 " +
             "of the elbow→tip length from the axis (a padded robot arm, thicker than a " +
             "human forearm). Too small and the hand disappears inside the splat.")]
    public Vector2 forearmRadiusFraction = new Vector2(0.14f, 0.17f);
    [Tooltip("Hover distance of an open hand beyond the shaft surface.")]
    public Vector2 hoverDistanceFraction = new Vector2(0.15f, 0.6f);
    [Tooltip("Fingers tilt off perpendicular-to-the-shaft by up to this (degrees).")]
    public float fingerTiltDeg = 30f;

    [Header("Pose")]
    public Vector2 gripCurlDeg = new Vector2(35f, 80f);
    public Vector2 hoverCurlDeg = new Vector2(0f, 30f);

    [Header("Look")]
    [Range(0f, 1f)] public float gloveProbability = 0.35f;
    public Color[] skinTones =
    {
        new Color(0.98f, 0.84f, 0.75f), new Color(0.94f, 0.75f, 0.62f),
        new Color(0.82f, 0.62f, 0.48f), new Color(0.66f, 0.46f, 0.33f),
        new Color(0.45f, 0.30f, 0.20f), new Color(0.30f, 0.20f, 0.14f),
    };
    public Color[] gloveColors =
    {
        new Color(0.30f, 0.45f, 0.85f), new Color(0.45f, 0.35f, 0.75f),
        new Color(0.08f, 0.08f, 0.09f), new Color(0.92f, 0.90f, 0.85f),
    };
    [Tooltip("Create and randomise a key light for the hands (splats are unlit; this only " +
             "shades the hand meshes). Off = use the scene's lighting as is.")]
    public bool ownKeyLight = true;
    public Vector2 keyLightIntensity = new Vector2(0.4f, 1.6f);
    [Tooltip("Ambient fill as emission (fraction of the hand colour). The generation scene " +
             "has almost no light, so a hand lit from behind rendered pure black; a real " +
             "room lights hands from every side.")]
    public Vector2 ambientFill = new Vector2(0.15f, 0.4f);

    const float ModelHandLength = 0.174f;       // wrist → middle tip at scale 1
    static readonly string[] Fingers = { "Index", "Middle", "Ring", "Little" };
    static readonly string[] Segments = { "Proximal", "Intermediate", "Distal" };

    class Hand
    {
        public GameObject Root;
        public Transform Palm;
        public SkinnedMeshRenderer Renderer;
        public Material Material;
        public MeshCollider Collider;
        public Mesh Baked;
        public readonly List<(Transform bone, Quaternion bind, float weight)> Curl = new();
        public readonly List<(Transform bone, Quaternion bind)> Thumb = new();
    }

    readonly List<Hand> _hands = new();
    Light _light;
    System.Random _rng;
    bool _ready;

    /// <summary>Number of hands placed in the current frame.</summary>
    public int ActiveCount { get; private set; }

    /// <summary>Description of the current frame's hands, for the label.</summary>
    public string LastSummary { get; private set; } = "";

    public bool Prepare(int seed)
    {
        _rng = new System.Random(seed ^ 0x5EED_4A2D);
        if (_ready) return true;
        if (rightHandModel == null || leftHandModel == null)
        {
            Debug.LogError("[DataGen/Hands] Assign the XR Hands sample LeftHand/RightHand models.");
            return false;
        }
        _hands.Add(Build(rightHandModel, "R_"));
        _hands.Add(Build(leftHandModel, "L_"));
        if (ownKeyLight)
        {
            var go = new GameObject("DataGen Hand Key Light");
            go.transform.SetParent(transform, false);
            _light = go.AddComponent<Light>();
            _light.type = LightType.Directional;
            _light.shadows = LightShadows.None;
        }
        HideAll();
        _ready = true;
        return true;
    }

    Hand Build(GameObject model, string prefix)
    {
        var h = new Hand { Root = Instantiate(model, transform) };
        h.Root.name = "DataGen " + model.name;
        h.Renderer = h.Root.GetComponentInChildren<SkinnedMeshRenderer>(true);
        h.Material = new Material(h.Renderer.sharedMaterial);
        h.Renderer.sharedMaterial = h.Material;
        h.Renderer.updateWhenOffscreen = true;
        h.Baked = new Mesh { name = "DataGen hand bake" };
        h.Collider = h.Renderer.gameObject.AddComponent<MeshCollider>();
        h.Collider.enabled = false;   // only queried directly via Collider.Raycast

        var bones = new Dictionary<string, Transform>();
        foreach (var t in h.Root.GetComponentsInChildren<Transform>(true)) bones[t.name] = t;
        h.Palm = bones.TryGetValue(prefix + "Palm", out var palm) ? palm : h.Root.transform;
        foreach (var f in Fingers)
            for (int s = 0; s < Segments.Length; s++)
                if (bones.TryGetValue(prefix + f + Segments[s], out var b))
                    h.Curl.Add((b, b.localRotation, s == 0 ? 1f : (s == 1 ? 1.1f : 0.8f)));
        foreach (var s in new[] { "ThumbProximal", "ThumbDistal" })
            if (bones.TryGetValue(prefix + s, out var b))
                h.Thumb.Add((b, b.localRotation));
        return h;
    }

    public void HideAll()
    {
        foreach (var h in _hands) h.Root.SetActive(false);
        if (_light != null) _light.enabled = false;
        ActiveCount = 0;
        LastSummary = "";
    }

    float U(Vector2 r) => Mathf.Lerp(r.x, r.y, (float)_rng.NextDouble());
    float U(float a, float b) => Mathf.Lerp(a, b, (float)_rng.NextDouble());
    bool Chance(float p) => _rng.NextDouble() < p;

    /// <summary>Randomise hands for this frame around the elbow→tip segment (world).</summary>
    public void Randomize(Vector3 elbowWorld, Vector3 tipWorld, Vector3 cameraPosition)
    {
        HideAll();
        if (!_ready || !Chance(handProbability)) return;

        Vector3 axis = tipWorld - elbowWorld;
        float len = axis.magnitude;
        if (len < 1e-4f) return;
        axis /= len;

        int count = Chance(secondHandProbability) ? 2 : 1;
        // Which physical hand: random, but two hands are always one left + one right.
        int first = Chance(0.5f) ? 0 : 1;
        var summary = new System.Text.StringBuilder();
        for (int i = 0; i < count; i++)
        {
            var h = _hands[(first + i) % 2];
            bool hover = Chance(hoverProbability);
            float t = U(gripAlongForearm);
            float radius = U(forearmRadiusFraction) * len;
            float handLen = U(handLengthFraction) * len;

            // Contact direction around the shaft. Bias half the grips toward the camera
            // side, where they actually occlude; the rest anywhere around the shaft.
            Vector3 perpRef = Vector3.ProjectOnPlane(cameraPosition - elbowWorld, axis).normalized;
            if (perpRef.sqrMagnitude < 0.5f) perpRef = Vector3.ProjectOnPlane(Vector3.up, axis).normalized;
            float phi = Chance(0.5f) ? U(-70f, 70f) : U(0f, 360f);
            Vector3 n = Quaternion.AngleAxis(phi, axis) * perpRef;

            // Fingers wrap around the shaft (perpendicular to it), tilted a little.
            Vector3 fingers = Vector3.Cross(axis, n) * (Chance(0.5f) ? 1f : -1f);
            fingers = Quaternion.AngleAxis(U(-fingerTiltDeg, fingerTiltDeg), n) * fingers;
            Quaternion rot = Quaternion.LookRotation(fingers, n);   // +Z fingers, +Y = back of hand
            if (hover)
                rot = rot * Quaternion.Euler(U(-40f, 40f), U(-60f, 60f), U(-40f, 40f));

            float dist = radius + (hover ? U(hoverDistanceFraction) * len : 0.12f * handLen);
            Vector3 palmTarget = elbowWorld + axis * (t * len) + n * dist;

            float scale = handLen / ModelHandLength;
            h.Root.transform.localScale = Vector3.one * scale;
            h.Root.transform.rotation = rot;
            // Put the palm bone (not the model origin) on the target.
            h.Root.transform.position = Vector3.zero;
            Vector3 palmOffset = h.Palm.position - h.Root.transform.position;
            h.Root.transform.position = palmTarget - palmOffset;

            float curl = hover ? U(hoverCurlDeg) : U(gripCurlDeg);
            foreach (var (bone, bind, w) in h.Curl)
                bone.localRotation = bind * Quaternion.AngleAxis(curl * w * U(0.85f, 1.15f), Vector3.right);
            foreach (var (bone, bind) in h.Thumb)
                bone.localRotation = bind * Quaternion.AngleAxis(U(-15f, 25f), Vector3.right);

            bool glove = Chance(gloveProbability);
            Color c = glove ? gloveColors[_rng.Next(gloveColors.Length)] : skinTones[_rng.Next(skinTones.Length)];
            c *= U(0.85f, 1.1f);
            c.a = 1f;
            SetColor(h.Material, c, glove ? U(0.35f, 0.7f) : U(0.15f, 0.45f), U(ambientFill));

            h.Root.SetActive(true);
            summary.Append(i > 0 ? ";" : "")
                .Append(h == _hands[0] ? "right" : "left").Append(hover ? ":hover" : ":grip")
                .Append(glove ? ":glove" : ":skin").Append(":t=").Append(t.ToString("F2"));
        }
        ActiveCount = count;
        LastSummary = summary.ToString();

        if (_light != null)
        {
            _light.enabled = true;
            _light.intensity = U(keyLightIntensity);
            _light.color = Color.Lerp(new Color(1f, 0.9f, 0.8f), new Color(0.85f, 0.92f, 1f), (float)_rng.NextDouble());
            _light.transform.rotation = Quaternion.Euler(U(20f, 80f), U(0f, 360f), 0f);
        }
    }

    static void SetColor(Material m, Color c, float smoothness, float fill)
    {
        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", c);
        if (m.HasProperty("_Color")) m.SetColor("_Color", c);
        if (m.HasProperty("_Smoothness")) m.SetFloat("_Smoothness", smoothness);
        if (m.HasProperty("_EmissionColor"))
        {
            m.EnableKeyword("_EMISSION");
            m.globalIlluminationFlags = MaterialGlobalIlluminationFlags.None;
            m.SetColor("_EmissionColor", c * fill);
        }
    }

    /// <summary>Bake the current skinned poses so <see cref="Occludes"/> sees them.
    /// Call once per frame after <see cref="Randomize"/>.</summary>
    public void BakeForQueries()
    {
        foreach (var h in _hands)
        {
            if (!h.Root.activeSelf) continue;
            h.Renderer.BakeMesh(h.Baked, false);   // vertices in the renderer's local space
            h.Collider.sharedMesh = null;
            h.Collider.sharedMesh = h.Baked;
            h.Collider.enabled = true;
        }
        Physics.SyncTransforms();
    }

    /// <summary>True when an active hand lies between the camera and <paramref name="point"/>.</summary>
    public bool Occludes(Vector3 cameraPosition, Vector3 point)
    {
        Vector3 d = point - cameraPosition;
        float dist = d.magnitude;
        if (dist < 1e-5f) return false;
        var ray = new Ray(cameraPosition, d / dist);
        foreach (var h in _hands)
        {
            if (!h.Root.activeSelf || !h.Collider.enabled) continue;
            if (h.Collider.Raycast(ray, out RaycastHit hit, dist * 0.995f))
                return true;
        }
        return false;
    }

    void OnDestroy()
    {
        foreach (var h in _hands)
        {
            if (h.Material != null) Destroy(h.Material);
            if (h.Baked != null) Destroy(h.Baked);
        }
    }
}
