using System.Collections.Generic;
using System.IO;
using Tracking;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Builds the virtual patient's fade materials (see <see cref="SurfaceFadeMaterialSet"/>).
/// Re-run after changing the avatar's materials; it overwrites its own output in place, so
/// GUIDs (and the Resources set's references) stay stable.
///
/// Per avatar material:
///   URP Lit, opaque          -> MRNeuro/ImmersiveClip copy with _MRNEURO_SURFACE_FADE
///   URP Lit, transparent     -> ScaleAlpha (no asset; faded through a runtime instance)
///   other shader + _BaseMap  -> alpha-tested ImmersiveClip from that map (Reallusion hair/brows)
///   anything else            -> Hide (the Reallusion eye "dummy" under the opaque cornea)
/// </summary>
internal static class VirtualPatientFadeMaterialsBuilder
{
    private const string AvatarPrefab = "Assets/Avatars/Prefabs/CC_Avatar2_Baked.prefab";
    private const string OutputFolder = "Assets/Avatars/Materials/CC_Avatar2/Fade";
    private const string SetPath = "Assets/Resources/" + SurfaceFadeMaterialSet.ResourceName + ".asset";
    private const string FadeKeyword = "_MRNEURO_SURFACE_FADE";
    private const string FadeShader = "MRNeuro/ImmersiveClip";
    private const string UrpLitShader = "Universal Render Pipeline/Lit";
    private const float TexturedCutoff = 0.5f;

    [MenuItem("Tools/Virtual Patient/Build Fade Materials")]
    public static void Build()
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AvatarPrefab);
        Shader fadeShader = Shader.Find(FadeShader);
        if (prefab == null || fadeShader == null)
        {
            Debug.LogError($"[VPFade] Missing {(prefab == null ? AvatarPrefab : FadeShader)}.");
            return;
        }
        Directory.CreateDirectory(OutputFolder);
        Directory.CreateDirectory(Path.GetDirectoryName(SetPath));

        var set = AssetDatabase.LoadAssetAtPath<SurfaceFadeMaterialSet>(SetPath);
        if (set == null)
        {
            set = ScriptableObject.CreateInstance<SurfaceFadeMaterialSet>();
            AssetDatabase.CreateAsset(set, SetPath);
        }
        set.entries.Clear();

        var hidden = new Material(fadeShader) { name = "VP_Fade_Hidden" };
        hidden.SetColor("_BaseColor", new Color(1f, 1f, 1f, 0f));
        EnableAlphaClip(hidden, TexturedCutoff);
        set.hiddenMaterial = Save(hidden, "VP_Fade_Hidden");

        var seen = new HashSet<Material>();
        int coverage = 0, scaleAlpha = 0, hide = 0;
        foreach (Renderer renderer in prefab.GetComponentsInChildren<Renderer>(true))
        {
            foreach (Material original in renderer.sharedMaterials)
            {
                if (original == null || !seen.Add(original)) continue;

                var entry = new SurfaceFadeMaterialSet.Entry { original = original };
                bool isLit = original.shader != null && original.shader.name == UrpLitShader;
                if (isLit && original.HasFloat("_Surface") && original.GetFloat("_Surface") > 0.5f)
                {
                    entry.mode = SurfaceFadeMaterialSet.FadeMode.ScaleAlpha;
                    scaleAlpha++;
                }
                else if (isLit)
                {
                    // Same property names as URP Lit, so the copy keeps every map and keyword.
                    var fade = new Material(original) { shader = fadeShader };
                    fade.renderQueue = Mathf.Min(original.renderQueue, (int)RenderQueue.GeometryLast);
                    entry.mode = SurfaceFadeMaterialSet.FadeMode.Coverage;
                    entry.fade = SaveFade(fade, original);
                    coverage++;
                }
                else if (original.HasTexture("_BaseMap") && original.GetTexture("_BaseMap") != null)
                {
                    var fade = new Material(fadeShader);
                    fade.SetTexture("_BaseMap", original.GetTexture("_BaseMap"));
                    fade.SetColor("_BaseColor", Color.white);
                    fade.SetFloat("_Smoothness", 0.3f);
                    EnableAlphaClip(fade, TexturedCutoff);
                    entry.mode = SurfaceFadeMaterialSet.FadeMode.Coverage;
                    entry.fade = SaveFade(fade, original);
                    coverage++;
                }
                else
                {
                    entry.mode = SurfaceFadeMaterialSet.FadeMode.Hide;
                    hide++;
                }
                set.entries.Add(entry);
            }
        }

        EditorUtility.SetDirty(set);
        AssetDatabase.SaveAssets();
        Debug.Log($"[VPFade] {set.entries.Count} avatar materials: {coverage} coverage fade, " +
                  $"{scaleAlpha} alpha-scaled, {hide} hidden while faded. Set: {SetPath}");
    }

    private static void EnableAlphaClip(Material material, float cutoff)
    {
        material.SetFloat("_AlphaClip", 1f);
        material.SetFloat("_Cutoff", cutoff);
        material.EnableKeyword("_ALPHATEST_ON");
        material.renderQueue = (int)RenderQueue.AlphaTest;
    }

    private static Material SaveFade(Material fade, Material original) =>
        Save(fade, original.name + "_Fade");

    /// <summary>Writes over an existing asset in place so its GUID survives a rebuild.
    /// Every output is a fade material, so this is also where the keyword goes on.</summary>
    private static Material Save(Material material, string name)
    {
        material.EnableKeyword(FadeKeyword);
        material.name = name;
        string path = $"{OutputFolder}/{name}.mat";
        var existing = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (existing == null)
        {
            AssetDatabase.CreateAsset(material, path);
            return material;
        }
        existing.shader = material.shader;
        existing.CopyPropertiesFromMaterial(material);
        existing.shaderKeywords = material.shaderKeywords;
        existing.renderQueue = material.renderQueue;
        EditorUtility.SetDirty(existing);
        return existing;
    }
}
