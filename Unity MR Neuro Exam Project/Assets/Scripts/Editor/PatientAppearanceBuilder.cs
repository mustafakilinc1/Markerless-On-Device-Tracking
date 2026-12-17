using System;
using System.Collections.Generic;
using System.IO;
using Tracking;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Builds the virtual patient's appearance variants (see <see cref="PatientAppearanceSet"/>):
/// per variant a copy of the avatar's shirt, jeans, shoes, scalp, hair, brow and head-skin
/// materials with a different tint, plus the matching coverage-fade copies for the opacity
/// slider. Re-runnable: materials are updated in place (GUIDs stay stable) and an existing
/// Variants/&lt;Name&gt;/Face_BaseColor.png is never overwritten, so user-made faces survive.
/// Output: Assets/Avatars/Variants/&lt;Name&gt;/ and Assets/Resources/PatientAppearanceVariants.asset.
/// </summary>
internal static class PatientAppearanceBuilder
{
    private const string AvatarPrefab = "Assets/Avatars/Prefabs/CC_Avatar2_Baked.prefab";
    private const string VariantsRoot = "Assets/Avatars/Variants";
    private const string SharedFolder = VariantsRoot + "/Shared";
    private const string SetPath = "Assets/Resources/" + PatientAppearanceSet.ResourceName + ".asset";
    private const string FadeKeyword = "_MRNEURO_SURFACE_FADE";
    private const string FadeShader = "MRNeuro/ImmersiveClip";
    private const string UrpLitShader = "Universal Render Pipeline/Lit";
    private const string HeadMaterial = "Std_Skin_Head";

    private sealed class Spec
    {
        public string name;
        /// <summary>Average hair colour; null keeps the original hair texture untouched.</summary>
        public Color? hair;
        public Color? brow;
        public Color? scalp;
        public Color shirt = Color.white;
        /// <summary>Average jeans colour; null keeps the original denim texture.</summary>
        public Color? jeans;
        public Color shoes = Color.white;
    }

    // Healthy (0), Spasticity (1), Rigidity (2) follow the patient's condition; Casual (3) is manual.
    private static readonly Spec[] Specs =
    {
        new Spec { name = "Healthy" },
        new Spec
        {
            name = "Spasticity",
            hair = new Color(0.50f, 0.38f, 0.20f), brow = new Color(0.42f, 0.31f, 0.17f), scalp = new Color(0.42f, 0.31f, 0.17f),
            shirt = new Color(0.52f, 0.70f, 0.86f),
            jeans = new Color(0.58f, 0.50f, 0.36f), shoes = new Color(0.30f, 0.30f, 0.32f),
        },
        new Spec
        {
            name = "Rigidity",
            hair = new Color(0.62f, 0.62f, 0.63f), brow = new Color(0.52f, 0.52f, 0.53f), scalp = new Color(0.50f, 0.50f, 0.51f),
            shirt = new Color(0.62f, 0.66f, 0.60f),
            jeans = new Color(0.14f, 0.14f, 0.15f), shoes = new Color(0.20f, 0.18f, 0.16f),
        },
        new Spec
        {
            name = "Casual",
            hair = new Color(0.07f, 0.06f, 0.06f), brow = new Color(0.06f, 0.05f, 0.05f), scalp = new Color(0.06f, 0.05f, 0.05f),
            shirt = new Color(0.62f, 0.20f, 0.20f),
            jeans = new Color(0.34f, 0.44f, 0.60f), shoes = new Color(0.85f, 0.85f, 0.80f),
        },
    };

    [MenuItem("Tools/Virtual Patient/Build Appearance Variants")]
    public static void Build()
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AvatarPrefab);
        Shader fadeShader = Shader.Find(FadeShader);
        if (prefab == null || fadeShader == null)
        {
            Debug.LogError($"[VPAppearance] Missing {(prefab == null ? AvatarPrefab : FadeShader)}.");
            return;
        }
        Directory.CreateDirectory(SharedFolder);
        Directory.CreateDirectory(Path.GetDirectoryName(SetPath));

        // The materials the avatar draws, by name (the baked prefab is what the scene instances).
        var avatarMaterials = new Dictionary<string, Material>();
        foreach (Renderer r in prefab.GetComponentsInChildren<Renderer>(true))
            foreach (Material m in r.sharedMaterials)
                if (m != null) avatarMaterials[m.name] = m;

        var set = AssetDatabase.LoadAssetAtPath<PatientAppearanceSet>(SetPath);
        if (set == null)
        {
            set = ScriptableObject.CreateInstance<PatientAppearanceSet>();
            AssetDatabase.CreateAsset(set, SetPath);
        }
        set.variants.Clear();

        var greyCache = new Dictionary<Texture, Texture>();
        for (int look = 0; look < Specs.Length; look++)
        {
            Spec spec = Specs[look];
            string folder = $"{VariantsRoot}/{spec.name}";
            Directory.CreateDirectory(folder + "/Fade");
            avatarMaterials.TryGetValue(HeadMaterial, out Material headOriginal);
            List<Texture> faces = FaceTextures(headOriginal != null ? headOriginal.GetTexture("_BaseMap") : null, folder);
            for (int faceIndex = 0; faceIndex < faces.Count; faceIndex++)
                set.variants.Add(BuildVariant(spec, look, faceIndex, faces.Count, faces[faceIndex], folder,
                    avatarMaterials, greyCache, fadeShader));
        }

        EditorUtility.SetDirty(set);
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
        Debug.Log($"[VPAppearance] Built {set.variants.Count} variants into {VariantsRoot} ({SetPath}).");
    }

    private static PatientAppearanceSet.Variant BuildVariant(Spec spec, int look, int faceIndex, int faceCount,
        Texture faceTexture, string folder, Dictionary<string, Material> avatarMaterials,
        Dictionary<Texture, Texture> greyCache, Shader fadeShader)
    {
        {
            var variant = new PatientAppearanceSet.Variant
            {
                name = faceCount > 1 ? $"{spec.name} {faceIndex + 1}" : spec.name,
                look = look,
                face = faceIndex,
            };

            void Add(string avatarMaterial, Color tint, Texture mapOverride, bool isHairLike)
            {
                if (!avatarMaterials.TryGetValue(avatarMaterial, out Material original))
                {
                    Debug.LogWarning($"[VPAppearance] Avatar has no material {avatarMaterial}.");
                    return;
                }
                variant.slots.Add(MakeSlot(original, folder, tint, mapOverride, isHairLike, fadeShader));
            }

            Texture Grey(Material original) => GreyCopy(original.GetTexture("_BaseMap"), greyCache);

            // Face: its own material per face texture (Face_BaseColor_<n>.png, user-made).
            if (avatarMaterials.TryGetValue(HeadMaterial, out Material head))
                variant.slots.Add(MakeSlot(head, folder, Color.white, faceTexture, false, fadeShader,
                    faceCount > 1 ? $"_F{faceIndex + 1}" : ""));

            // Optional body skin per look (user-made, same UV as the original): Arm/Body/Leg_BaseColor.png.
            foreach ((string material, string file) in new[]
                     {
                         ("Std_Skin_Arm", "Arm_BaseColor.png"), ("Std_Skin_Body", "Body_BaseColor.png"),
                         ("Std_Skin_Leg", "Leg_BaseColor.png"),
                     })
            {
                string path = $"{folder}/{file}";
                if (!File.Exists(path) || !avatarMaterials.TryGetValue(material, out Material skin)) continue;
                Texture skinSource = skin.GetTexture("_BaseMap");
                MatchImportSettings(skinSource != null ? AssetDatabase.GetAssetPath(skinSource) : null, path);
                Add(material, Color.white, AssetDatabase.LoadAssetAtPath<Texture>(path), false);
            }

            Add("Basic_T_shirts", spec.shirt, null, false);
            Add("Sport_sneakers", spec.shoes, null, false);

            if (spec.jeans.HasValue && avatarMaterials.TryGetValue("Slim_Jeans", out Material jeans))
                Add("Slim_Jeans", spec.jeans.Value / GreyMean, Grey(jeans), false);
            else
                Add("Slim_Jeans", Color.white, null, false);

            if (spec.scalp.HasValue && avatarMaterials.TryGetValue("Scalp", out Material scalp))
                Add("Scalp", spec.scalp.Value / GreyMean, Grey(scalp), false);
            else
                Add("Scalp", Color.white, null, false);

            foreach (string hair in new[] { "Hair_1st_Pass", "Hair_2nd_Pass" })
                AddHair(hair, spec.hair, Add, avatarMaterials, greyCache);
            foreach (string brow in new[] { "Male_Brow_1st_Pass", "Male_Brow_2nd_Pass" })
                AddHair(brow, spec.brow, Add, avatarMaterials, greyCache);

            return variant;
        }
    }

    /// <summary>The look's face textures: Variants/&lt;Name&gt;/Face_BaseColor_&lt;n&gt;.png in n order,
    /// given the head diffuse's import settings; without any, a single Face_BaseColor.png copy of
    /// the original head diffuse (created once, never overwritten).</summary>
    private static List<Texture> FaceTextures(Texture headDiffuse, string folder)
    {
        var result = new List<Texture>();
        var files = new List<string>(Directory.GetFiles(folder, "Face_BaseColor_*.png"));
        files.Sort(StringComparer.OrdinalIgnoreCase);
        string sourcePath = headDiffuse != null ? AssetDatabase.GetAssetPath(headDiffuse) : null;
        foreach (string file in files)
        {
            string path = file.Replace('\\', '/');
            MatchImportSettings(sourcePath, path);
            var tex = AssetDatabase.LoadAssetAtPath<Texture>(path);
            if (tex != null) result.Add(tex);
        }
        if (result.Count == 0 && headDiffuse != null) result.Add(EnsureFaceTexture(headDiffuse, folder));
        return result;
    }

    /// <summary>Gives a user-made face PNG the original head diffuse's import settings (sRGB,
    /// mips, max size, per-platform compression) so it renders like the original.</summary>
    private static void MatchImportSettings(string sourcePath, string path)
    {
        if (!File.Exists(path + ".meta") && sourcePath != null) CopyMetaOnly(sourcePath, path);
        AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
        var source = sourcePath != null ? AssetImporter.GetAtPath(sourcePath) as TextureImporter : null;
        var target = AssetImporter.GetAtPath(path) as TextureImporter;
        if (source == null || target == null) return;
        var settings = new TextureImporterSettings();
        source.ReadTextureSettings(settings);
        target.SetTextureSettings(settings);
        target.maxTextureSize = source.maxTextureSize;
        target.textureCompression = source.textureCompression;
        foreach (string platform in new[] { "Android", "Standalone" })
        {
            TextureImporterPlatformSettings p = source.GetPlatformTextureSettings(platform);
            p.name = platform;
            target.SetPlatformTextureSettings(p);
        }
        target.SaveAndReimport();
    }

    // Mean of the greyscale maps (see GreyCopy); tints are given as the wanted average colour.
    private const float GreyMean = 0.75f;

    private static void AddHair(string material, Color? average, Action<string, Color, Texture, bool> add,
        Dictionary<string, Material> avatarMaterials, Dictionary<Texture, Texture> greyCache)
    {
        if (average.HasValue && avatarMaterials.TryGetValue(material, out Material original))
            add(material, average.Value / GreyMean, GreyCopy(original.GetTexture("_BaseMap"), greyCache), true);
        else
            add(material, Color.white, null, true);
    }

    private static PatientAppearanceSet.Slot MakeSlot(Material original, string folder, Color tint,
        Texture mapOverride, bool hairLike, Shader fadeShader, string suffix = "")
    {
        var material = new Material(original) { name = original.name + suffix };
        Color baseColor = material.HasProperty("_BaseColor") ? material.GetColor("_BaseColor") : Color.white;
        material.SetColor("_BaseColor", new Color(tint.r, tint.g, tint.b, baseColor.a));
        if (mapOverride != null)
        {
            material.SetTexture("_BaseMap", mapOverride);
            if (material.HasProperty("_MainTex")) material.SetTexture("_MainTex", mapOverride);
        }
        Material savedMaterial = SaveInPlace(material, $"{folder}/{original.name}{suffix}.mat", false);

        bool isLit = original.shader != null && original.shader.name == UrpLitShader;
        bool transparent = isLit && original.HasFloat("_Surface") && original.GetFloat("_Surface") > 0.5f;
        var slot = new PatientAppearanceSet.Slot { original = original, material = savedMaterial };
        if (transparent)
        {
            slot.fadeMode = SurfaceFadeMaterialSet.FadeMode.ScaleAlpha;
            return slot;
        }

        Material fade;
        if (isLit)
        {
            fade = new Material(savedMaterial) { shader = fadeShader };
            fade.renderQueue = Mathf.Min(original.renderQueue, (int)RenderQueue.GeometryLast);
        }
        else
        {
            // Reallusion hair/brows: alpha-tested ImmersiveClip from the same (tinted) base map.
            fade = new Material(fadeShader);
            fade.SetTexture("_BaseMap", savedMaterial.GetTexture("_BaseMap"));
            fade.SetColor("_BaseColor", new Color(tint.r, tint.g, tint.b, 1f));
            fade.SetFloat("_Smoothness", 0.3f);
            fade.SetFloat("_AlphaClip", 1f);
            fade.SetFloat("_Cutoff", 0.5f);
            fade.EnableKeyword("_ALPHATEST_ON");
            fade.renderQueue = (int)RenderQueue.AlphaTest;
        }
        slot.fadeMode = SurfaceFadeMaterialSet.FadeMode.Coverage;
        slot.fade = SaveInPlace(fade, $"{folder}/Fade/{original.name}{suffix}_Fade.mat", true);
        return slot;
    }

    /// <summary>Writes over an existing asset in place so its GUID (and the set's references)
    /// survive a rebuild.</summary>
    private static Material SaveInPlace(Material material, string path, bool fadeKeyword)
    {
        if (fadeKeyword) material.EnableKeyword(FadeKeyword);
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
        UnityEngine.Object.DestroyImmediate(material);
        return existing;
    }

    /// <summary>Variants/&lt;Name&gt;/Face_BaseColor.png: a copy of the head diffuse, created
    /// once and never overwritten afterwards.</summary>
    private static Texture EnsureFaceTexture(Texture source, string folder)
    {
        string path = $"{folder}/Face_BaseColor.png";
        if (!File.Exists(path))
        {
            string sourcePath = AssetDatabase.GetAssetPath(source);
            CopyWithMeta(sourcePath, path);
            AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
        }
        return AssetDatabase.LoadAssetAtPath<Texture>(path);
    }

    /// <summary>Greyscale copy (RGB = luma, normalized to a mean of <see cref="GreyMean"/>, alpha
    /// kept) so one tint can make any hair or denim colour, including grey. Cached per source.</summary>
    private static Texture GreyCopy(Texture source, Dictionary<Texture, Texture> cache)
    {
        if (source == null) return null;
        if (cache.TryGetValue(source, out Texture cached)) return cached;

        string sourcePath = AssetDatabase.GetAssetPath(source);
        string path = $"{SharedFolder}/{Path.GetFileNameWithoutExtension(sourcePath)}_Grey.png";
        if (!File.Exists(path))
        {
            var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false, false);
            if (!ImageConversion.LoadImage(tex, File.ReadAllBytes(sourcePath), false))
            {
                Debug.LogError($"[VPAppearance] Cannot read {sourcePath}.");
                return null;
            }
            Color32[] px = tex.GetPixels32();
            double sum = 0, weight = 0;
            for (int i = 0; i < px.Length; i++)
            {
                double l = (0.2126 * px[i].r + 0.7152 * px[i].g + 0.0722 * px[i].b) / 255.0;
                double w = px[i].a / 255.0;
                sum += l * w;
                weight += w;
            }
            double mean = weight > 0 ? sum / weight : 0.5;
            double scale = mean > 1e-4 ? GreyMean / mean : 1.0;
            for (int i = 0; i < px.Length; i++)
            {
                double l = (0.2126 * px[i].r + 0.7152 * px[i].g + 0.0722 * px[i].b) / 255.0;
                byte v = (byte)Mathf.Clamp(Mathf.RoundToInt((float)(l * scale * 255.0)), 0, 255);
                px[i] = new Color32(v, v, v, px[i].a);
            }
            tex.SetPixels32(px);
            tex.Apply(false);
            File.WriteAllBytes(path, tex.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(tex);
            CopyMetaOnly(sourcePath, path);
            AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
        }
        var result = AssetDatabase.LoadAssetAtPath<Texture>(path);
        cache[source] = result;
        return result;
    }

    private static void CopyWithMeta(string sourcePath, string targetPath)
    {
        File.Copy(sourcePath, targetPath, false);
        CopyMetaOnly(sourcePath, targetPath);
    }

    /// <summary>Gives the new texture the source's import settings under a fresh GUID.</summary>
    private static void CopyMetaOnly(string sourcePath, string targetPath)
    {
        string meta = File.ReadAllText(sourcePath + ".meta");
        string guid = Guid.NewGuid().ToString("N");
        meta = System.Text.RegularExpressions.Regex.Replace(meta, "(?m)^guid: [0-9a-f]+", "guid: " + guid);
        File.WriteAllText(targetPath + ".meta", meta);
    }
}
