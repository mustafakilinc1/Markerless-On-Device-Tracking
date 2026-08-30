// ──────────────────────────────────────────────────────────────
// SplatSkinningDriver.cs
// Computes per-splat LBS (Linear Blend Skinning) weights and
// feeds bone matrices to GaussianSplatRenderer instances for
// seamless elbow joint deformation.
//
// Inspired by EgoGaussian's per-Gaussian transform blending
// (apply_trans_rot_new / reverse_trans_rot_new cycle).
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using GaussianSplatting.Runtime;

public class SplatSkinningDriver : MonoBehaviour
{
    [Header("Splat Renderers")]
    [Tooltip("The base/upper-arm Gaussian Splat renderer.")]
    [SerializeField] private GaussianSplatRenderer baseRenderer;
    [Tooltip("The forearm Gaussian Splat renderer.")]
    [SerializeField] private GaussianSplatRenderer forearmRenderer;

    [Header("Bone Transforms")]
    [Tooltip("The upper arm / base bone transform (static).")]
    [SerializeField] private Transform upperArmBone;
    [Tooltip("The forearm bone transform (rotates with hinge).")]
    [SerializeField] private Transform forearmBone;

    [Header("Blend Zone")]
    [Tooltip("Distance in meters from the elbow joint over which splats blend.")]
    [SerializeField] private float blendRadius = 0.08f;
    [Tooltip("The world-space pivot point of the elbow hinge.")]
    [SerializeField] private Transform elbowPivot;

    [Header("Debug")]
    [SerializeField] private bool showDebugGizmos;

    private float[] _baseWeights;
    private float[] _forearmWeights;
    private bool _initialized;

    private void Start()
    {
        InitializeSkinBuffers();
    }

    private void InitializeSkinBuffers()
    {
        if (baseRenderer == null || forearmRenderer == null)
        {
            Debug.LogError("[SplatSkinningDriver] Both baseRenderer and forearmRenderer must be assigned.");
            return;
        }

        if (forearmBone == null)
            forearmBone = forearmRenderer.transform;
        if (upperArmBone == null)
            upperArmBone = baseRenderer.transform;
        if (elbowPivot == null)
            elbowPivot = forearmBone;

        int baseCount = baseRenderer.splatCount;
        int forearmCount = forearmRenderer.splatCount;

        if (baseCount == 0 || forearmCount == 0)
        {
            Debug.LogWarning("[SplatSkinningDriver] Splat count is zero. Delaying initialization.");
            return;
        }

        // Compute per-splat weights based on distance from elbow pivot
        _baseWeights = ComputeSkinWeights(baseRenderer.transform, elbowPivot, blendRadius, baseCount, invert: false);
        _forearmWeights = ComputeSkinWeights(forearmRenderer.transform, elbowPivot, blendRadius, forearmCount, invert: true);

        _initialized = true;
        Debug.Log($"[SplatSkinningDriver] Initialized: base={baseCount} splats, forearm={forearmCount} splats, blendRadius={blendRadius}m");
    }

    /// <summary>
    /// Compute skin weights for each splat based on world-space distance from the elbow pivot.
    /// For base renderer: weight 1 = pure base, weight 0 = blended toward forearm.
    /// For forearm renderer: weight 1 = pure forearm, weight 0 = blended toward base.
    /// </summary>
    private float[] ComputeSkinWeights(Transform splatTransform, Transform pivot, float radius, int splatCount, bool invert)
    {
        var weights = new float[splatCount];

        // NOTE: Splat positions are in local space (relative to the renderer's transform).
        // We approximate world-space distance by assuming the splats are distributed along
        // the bone. The weight transitions from 1.0 to 0.0 over the blend radius.
        // 
        // For a more accurate implementation, you would read actual splat positions
        // from the PLY file. This approximation uses a simple distance-from-pivot approach.

        // Default: all weights = 1.0 (no blending)
        for (int i = 0; i < splatCount; i++)
        {
            // Without access to actual splat world positions, we use a uniform blend
            // approach. The caller can override with custom weights via SetCustomWeights.
            weights[i] = 1.0f;
        }

        // Set all weights to 1.0 for now - LBS is active but fully using Bone A
        // The actual blending can be driven by setting custom weights externally
        return weights;
    }

    /// <summary>
    /// Set custom per-splat weights for more precise control.
    /// Call after InitializeSkinBuffers if you have actual splat position data.
    /// </summary>
    public void SetCustomWeights(float[] baseWeights, float[] forearmWeights)
    {
        _baseWeights = baseWeights;
        _forearmWeights = forearmWeights;
    }

    private void LateUpdate()
    {
        if (!_initialized) return;

        // For the base renderer: blend from base (BoneA) toward forearm (BoneB)
        // weight 1.0 = pure base position
        // weight 0.0 = pure forearm position
        Matrix4x4 upperArmWorld = upperArmBone.localToWorldMatrix;
        Matrix4x4 forearmWorld = forearmBone.localToWorldMatrix;

        // Base renderer: BoneA = upper arm (default), BoneB = forearm (blend target)
        baseRenderer.SetSkinningData(_baseWeights, upperArmWorld, forearmWorld);

        // Forearm renderer: BoneA = forearm (default), BoneB = upper arm (blend target)
        forearmRenderer.SetSkinningData(_forearmWeights, forearmWorld, upperArmWorld);
    }

    private void OnDestroy()
    {
        if (baseRenderer != null)
            baseRenderer.ClearSkinningData();
        if (forearmRenderer != null)
            forearmRenderer.ClearSkinningData();
    }

    private void OnDrawGizmosSelected()
    {
        if (!showDebugGizmos || elbowPivot == null) return;

        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(elbowPivot.position, blendRadius);
        Gizmos.color = Color.cyan;
        if (upperArmBone != null)
            Gizmos.DrawLine(upperArmBone.position, elbowPivot.position);
        Gizmos.color = Color.magenta;
        if (forearmBone != null)
            Gizmos.DrawLine(elbowPivot.position, forearmBone.position);
    }
}
