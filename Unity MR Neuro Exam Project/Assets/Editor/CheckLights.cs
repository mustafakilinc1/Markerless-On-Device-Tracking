using UnityEditor;
using UnityEngine;

public static class CheckLights
{
    [MenuItem("Tools/Check Lights")]
    public static void Execute()
    {
        Light[] lights = Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        Debug.Log($"[CheckLights] Found {lights.Length} light(s) in the scene.");
        foreach (var light in lights)
        {
            Debug.Log($"[CheckLights] Light: '{light.gameObject.name}', Type: {light.type}, Intensity: {light.intensity}, Active: {light.gameObject.activeInHierarchy}, Enabled: {light.enabled}");
        }
    }

    [MenuItem("Tools/Check Level 3 Materials")]
    public static void CheckLevel3()
    {
        GameObject lvl3 = GameObject.Find("Immersion Levels/Level 1/RobotBase/Level 3");
        if (lvl3 == null)
        {
            Debug.LogError("[CheckLights] Level 3 GameObject not found.");
            return;
        }

        Renderer[] renderers = lvl3.GetComponentsInChildren<Renderer>(true);
        Debug.Log($"[CheckLights] Found {renderers.Length} renderer(s) in Level 3.");
        foreach (var renderer in renderers)
        {
            string matsStr = "";
            foreach (var mat in renderer.sharedMaterials)
            {
                if (mat != null)
                {
                    matsStr += $"{mat.name} ({mat.shader.name}), ";
                }
                else
                {
                    matsStr += "null, ";
                }
            }
            Debug.Log($"[CheckLights] Renderer: '{renderer.gameObject.name}', Layer: {renderer.gameObject.layer} ({LayerMask.LayerToName(renderer.gameObject.layer)}), Mats: {matsStr} Active: {renderer.gameObject.activeInHierarchy}, Enabled: {renderer.enabled}");
        }
    }
}
