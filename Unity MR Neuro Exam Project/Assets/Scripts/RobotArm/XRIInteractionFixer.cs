using UnityEngine;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactors;
using UnityEngine.XR.Interaction.Toolkit.Interactables;

/// <summary>
/// Ensures all XRI interactors and groups find the Interaction Manager
/// in the scene, resolving issues where automatic assignment fails.
/// </summary>
[DefaultExecutionOrder(-100)]
public class XRIInteractionFixer : MonoBehaviour
{
    void Awake()
    {
        var manager = FindAnyObjectByType<XRInteractionManager>();
        if (manager == null)
        {
            Debug.LogWarning("[XRIInteractionFixer] No XRInteractionManager found in scene!");
            return;
        }

        // Fix Interactor Groups
        foreach (var group in FindObjectsByType<XRInteractionGroup>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            if (group.interactionManager == null)
            {
                group.interactionManager = manager;
                Debug.Log($"[XRIInteractionFixer] Assigned manager to group: {group.name}");
            }
        }

        // Fix Interactors
        foreach (var interactor in FindObjectsByType<XRBaseInteractor>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            if (interactor.interactionManager == null)
            {
                interactor.interactionManager = manager;
                Debug.Log($"[XRIInteractionFixer] Assigned manager to interactor: {interactor.name}");
            }
        }

        // Fix Interactables
        foreach (var interactable in FindObjectsByType<XRBaseInteractable>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            if (interactable.interactionManager == null)
            {
                interactable.interactionManager = manager;
                Debug.Log($"[XRIInteractionFixer] Assigned manager to interactable: {interactable.name}");
            }
        }
    }

    void Start()
    {
        Invoke(nameof(DumpAnalysis), 2.0f);
    }

    void DumpAnalysis()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("=== XR Interaction Analysis ===");

        var manager = FindAnyObjectByType<XRInteractionManager>();
        sb.AppendLine($"[InteractionManager] Found: {(manager ? manager.name : "NULL")}");

        sb.AppendLine("\n--- Interactors ---");
        foreach (var interactor in FindObjectsByType<XRBaseInteractor>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            sb.AppendLine($"\nInteractor: {interactor.name} ({interactor.GetType().Name})");
            sb.AppendLine($"  Active: {interactor.gameObject.activeInHierarchy}");
            sb.AppendLine($"  Manager: {(interactor.interactionManager ? interactor.interactionManager.name : "NULL")}");
            sb.AppendLine($"  InteractionLayers: {interactor.interactionLayers.value}");
            
            if (interactor is UnityEngine.XR.Interaction.Toolkit.Interactors.NearFarInteractor nearFar)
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

        sb.AppendLine("\n--- AnchorMarkers ---");
        var markers = FindObjectsByType<AnchorMarker>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        if (markers.Length == 0) sb.AppendLine("No AnchorMarkers found.");

        foreach (var marker in markers)
        {
            sb.AppendLine($"\nMarker: {marker.name}");
            sb.AppendLine($"  Active: {marker.gameObject.activeInHierarchy}");
            sb.AppendLine($"  Layer: {marker.gameObject.layer}");
            
            var interactable = marker.GetComponent<XRGrabInteractable>();
            if (interactable != null)
            {
                sb.AppendLine($"  XRGrabInteractable present.");
                sb.AppendLine($"  Manager: {(interactable.interactionManager ? interactable.interactionManager.name : "NULL")}");
                sb.AppendLine($"  InteractionLayers: {interactable.interactionLayers.value}");
                sb.AppendLine($"  MovementType: {interactable.movementType}");
                sb.AppendLine($"  Colliders count: {interactable.colliders.Count}");
                foreach(var col in interactable.colliders)
                {
                    sb.AppendLine($"    - Collider: {col.GetType().Name}, isTrigger: {col.isTrigger}, enabled: {col.enabled}");
                }
            }
        }

        string path = System.IO.Path.Combine(Application.persistentDataPath, "XRAnalysis.txt");
        System.IO.File.WriteAllText(path, sb.ToString());
        Debug.Log($"Dumped XRAnalysis.txt to {path}");
    }

    private UnityEngine.XR.Interaction.Toolkit.Interactors.NearFarInteractor _rightNearFar;
    private float _lastSearchTime;
    private const float SearchInterval = 2f; // seconds between expensive searches

    void Update()
    {
        if (_rightNearFar == null && Time.time - _lastSearchTime > SearchInterval)
        {
            _lastSearchTime = Time.time;
            try
            {
                var interactors = FindObjectsByType<UnityEngine.XR.Interaction.Toolkit.Interactors.NearFarInteractor>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
                foreach (var i in interactors)
                {
                    if (i != null && i.name.Contains("Right")) _rightNearFar = i;
                }
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[XRIInteractionFixer] Error finding interactors: {ex.Message}");
            }
        }

        if (_rightNearFar != null && _rightNearFar.isActiveAndEnabled)
        {
            try
            {
                if (Physics.Raycast(_rightNearFar.transform.position, _rightNearFar.transform.forward, out RaycastHit hit, 10f))
                {
                    if (hit.collider != null && hit.collider.gameObject.name.Contains("AnchorMarker"))
                    {
                        Debug.Log($"[Raycast Debug] Right Controller is pointing AT AnchorMarker: {hit.collider.name}");
                    }
                }
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[XRIInteractionFixer] Raycast error: {ex.Message}");
                _rightNearFar = null; // force re-find on next interval
            }
        }
    }
}
