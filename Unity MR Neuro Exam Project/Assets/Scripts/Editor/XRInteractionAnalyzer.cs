using UnityEngine;
using UnityEditor;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactables;
using UnityEngine.XR.Interaction.Toolkit.Interactors;
using System.IO;
using System.Text;

public static class XRInteractionAnalyzer
{
    [MenuItem("Tools/Analyze XR Interaction")]
    public static void Analyze()
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine("=== XR Interaction Analysis ===");

        // 1. Interaction Manager
        var manager = Object.FindFirstObjectByType<XRInteractionManager>();
        if (manager != null)
        {
            sb.AppendLine($"[InteractionManager] Found: {manager.gameObject.name}");
        }
        else
        {
            sb.AppendLine("[InteractionManager] ERROR: Not found in scene!");
        }

        // 2. Interactors
        sb.AppendLine("\n--- Interactors ---");
        var interactors = Object.FindObjectsByType<XRBaseInteractor>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        foreach (var interactor in interactors)
        {
            sb.AppendLine($"\nInteractor: {interactor.gameObject.name} ({interactor.GetType().Name})");
            sb.AppendLine($"  Active: {interactor.gameObject.activeInHierarchy}");
            sb.AppendLine($"  InteractionManager: {(interactor.interactionManager != null ? interactor.interactionManager.name : "NULL")}");
            sb.AppendLine($"  InteractionLayers: {interactor.interactionLayers.value}");
            
            if (interactor is XRRayInteractor rayInteractor)
            {
                sb.AppendLine($"  RaycastMask: {rayInteractor.raycastMask.value}");
                sb.AppendLine($"  HitDetectionType: {rayInteractor.hitDetectionType}");
            }
            if (interactor is NearFarInteractor nearFar)
            {
                sb.AppendLine($"  EnableFarCasting: {nearFar.enableFarCasting}");
                var curve = nearFar.GetComponentInChildren<UnityEngine.XR.Interaction.Toolkit.Interactors.Casters.CurveInteractionCaster>(true);
                if (curve != null)
                {
                    sb.AppendLine($"  CurveCaster RaycastMask: {curve.raycastMask.value}");
                    sb.AppendLine($"  CurveCaster TriggerInteraction: {curve.raycastTriggerInteraction}");
                }
            }
        }

        // 3. AnchorMarkers / Interactables
        sb.AppendLine("\n--- AnchorMarkers ---");
        var markers = Object.FindObjectsByType<AnchorMarker>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        if (markers.Length == 0)
        {
            sb.AppendLine("No AnchorMarker components found in scene (maybe they aren't spawned yet).");
        }

        foreach (var marker in markers)
        {
            sb.AppendLine($"\nMarker: {marker.gameObject.name}");
            sb.AppendLine($"  Active: {marker.gameObject.activeInHierarchy}");
            sb.AppendLine($"  Layer: {marker.gameObject.layer}");
            
            var interactable = marker.GetComponent<XRGrabInteractable>();
            if (interactable != null)
            {
                sb.AppendLine($"  XRGrabInteractable present.");
                sb.AppendLine($"  InteractionManager: {(interactable.interactionManager != null ? interactable.interactionManager.name : "NULL")}");
                sb.AppendLine($"  InteractionLayers: {interactable.interactionLayers.value}");
                sb.AppendLine($"  MovementType: {interactable.movementType}");
                sb.AppendLine($"  Colliders count: {interactable.colliders.Count}");
                foreach(var col in interactable.colliders)
                {
                    sb.AppendLine($"    - Collider: {col.GetType().Name}, isTrigger: {col.isTrigger}, enabled: {col.enabled}");
                }
            }
            else
            {
                sb.AppendLine($"  ERROR: XRGrabInteractable missing!");
            }
        }

        File.WriteAllText("XRAnalysis.txt", sb.ToString());
        Debug.Log("XR Analysis complete. Output written to XRAnalysis.txt");
    }
}
