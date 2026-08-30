// ──────────────────────────────────────────────────────────────
// TrackingRig.cs
// ScriptableObject that defines the set of 3D keypoints on the
// robot arm for markerless keypoint detection training.
//
// Keypoints are stored as local positions relative to their
// parent transform (base or forearm). At generation time,
// world-space positions are computed from the arm transforms.
// ──────────────────────────────────────────────────────────────

using System;
using System.Collections.Generic;
using UnityEngine;

#if UNITY_EDITOR
using UnityEditor;
#endif

[CreateAssetMenu(fileName = "TrackingRig", menuName = "MR Trainer/Tracking Rig", order = 1)]
public class TrackingRig : ScriptableObject
{
    [Serializable]
    public enum KeypointCategory
    {
        Base,       // On the stationary base of the robot arm
        ElbowPivot, // The hinge/pivot point of the elbow joint
        Forearm,    // On the moving forearm (distal to the elbow)
        TCP         // Tool Center Point (tip of the forearm)
    }

    [Serializable]
    public struct KeypointDefinition
    {
        [Tooltip("Human-readable name for this keypoint.")]
        public string name;

        [Tooltip("Category: Base, ElbowPivot, Forearm, or TCP.")]
        public KeypointCategory category;

        [Tooltip("3D position in the local space of the parent transform (e.g. GaussianSplatArm for base keypoints, Forearm for forearm keypoints).")]
        public Vector3 localPosition;
    }

    [Header("Keypoint Definitions")]
    [Tooltip("The list of keypoints on the robot arm. Aim for ~7-8 total:\n  Base: 4-5 points, ElbowPivot: 1, Forearm: 1-2, TCP: 1")]
    public List<KeypointDefinition> keypoints = new List<KeypointDefinition>();

    [Header("Scene References (Editor-only)")]
    [Tooltip("The base arm transform (GaussianSplatArm). Base, ElbowPivot keypoints use this.")]
    public Transform baseTransform;

    [Tooltip("The forearm transform (child of GaussianSplatArm). Forearm, TCP keypoints use this.")]
    public Transform forearmTransform;

    [Tooltip("Elbow pivot transform reference (usually the Forearm, or a dedicated hinge pivot). ElbowPivot keypoint is placed at this position.")]
    public Transform elbowPivotTransform;

    /// <summary>
    /// Computes the world-space position of a keypoint at generation time.
    /// </summary>
    public Vector3 GetKeypointWorldPosition(int index)
    {
        if (index < 0 || index >= keypoints.Count)
            return Vector3.zero;

        var kp = keypoints[index];
        Transform parent = GetKeypointParent(kp.category);
        if (parent == null)
            return Vector3.zero;

        return parent.TransformPoint(kp.localPosition);
    }

    /// <summary>
    /// Returns the parent transform for a given keypoint category.
    /// </summary>
    public Transform GetKeypointParent(KeypointCategory category)
    {
        switch (category)
        {
            case KeypointCategory.Base:
                return baseTransform;
            case KeypointCategory.ElbowPivot:
                return elbowPivotTransform != null ? elbowPivotTransform : forearmTransform;
            case KeypointCategory.Forearm:
            case KeypointCategory.TCP:
                return forearmTransform;
            default:
                return null;
        }
    }

    /// <summary>
    /// Populates a default set of 8 keypoints. Call this once to get started,
    /// then adjust positions in the Inspector.
    /// </summary>
    public void PopulateDefaults()
    {
        keypoints.Clear();

        // Base keypoints (5 points spread around the base body)
        // These are in local space of GaussianSplatArm
        keypoints.Add(new KeypointDefinition { name = "Base_TopLeft",     category = KeypointCategory.Base,       localPosition = new Vector3(-0.05f,  0.10f, -0.02f) });
        keypoints.Add(new KeypointDefinition { name = "Base_TopRight",    category = KeypointCategory.Base,       localPosition = new Vector3( 0.05f,  0.10f, -0.02f) });
        keypoints.Add(new KeypointDefinition { name = "Base_BottomLeft",  category = KeypointCategory.Base,       localPosition = new Vector3(-0.05f, -0.05f, -0.02f) });
        keypoints.Add(new KeypointDefinition { name = "Base_BottomRight", category = KeypointCategory.Base,       localPosition = new Vector3( 0.05f, -0.05f, -0.02f) });
        keypoints.Add(new KeypointDefinition { name = "Base_CenterRear",  category = KeypointCategory.Base,       localPosition = new Vector3( 0.00f,  0.02f,  0.02f) });

        // Elbow pivot (1 point at the hinge axis)
        keypoints.Add(new KeypointDefinition { name = "Elbow_Pivot", category = KeypointCategory.ElbowPivot, localPosition = Vector3.zero });

        // Forearm tip / TCP (2 points)
        keypoints.Add(new KeypointDefinition { name = "Forearm_Mid", category = KeypointCategory.Forearm, localPosition = new Vector3(0f, 0.02f, 0.05f) });
        keypoints.Add(new KeypointDefinition { name = "Forearm_TCP", category = KeypointCategory.TCP,     localPosition = new Vector3(0f, 0.00f, 0.12f) });

        Debug.Log($"[TrackingRig] Populated {keypoints.Count} default keypoints.");
    }

#if UNITY_EDITOR
    [ContextMenu("Populate Default Keypoints")]
    private void PopulateDefaultsMenu()
    {
        Undo.RecordObject(this, "Populate Default Keypoints");
        PopulateDefaults();
        EditorUtility.SetDirty(this);
    }
#endif
}
