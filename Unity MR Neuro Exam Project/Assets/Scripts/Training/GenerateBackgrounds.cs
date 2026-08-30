// ──────────────────────────────────────────────────────────────
// GenerateBackgrounds.cs
// Editor utility to create a set of placeholder background images
// for domain randomization. Run once to populate the
// data/backgrounds/ folder with test backgrounds.
//
// Menu: Window > MR Trainer > Generate Placeholder Backgrounds
// ──────────────────────────────────────────────────────────────

#if UNITY_EDITOR

using System.IO;
using UnityEditor;
using UnityEngine;

public class GenerateBackgrounds
{
    [MenuItem("Window/MR Trainer/Generate Placeholder Backgrounds")]
    public static void Generate()
    {
        string outputDir = @"D:\Unity\RobotKeypointTraining\data\backgrounds";

        if (!Directory.Exists(outputDir))
            Directory.CreateDirectory(outputDir);

        // Generate 20 simple backgrounds with different colors and patterns
        int size = 256;
        
        for (int i = 0; i < 20; i++)
        {
            Texture2D tex = CreateRandomBackground(size);
            byte[] png = tex.EncodeToPNG();
            string path = Path.Combine(outputDir, $"background_{i:D3}.png");
            File.WriteAllBytes(path, png);
            Object.DestroyImmediate(tex);
        }

        Debug.Log($"[BackgroundGen] Created 20 placeholder backgrounds in {outputDir}");
        AssetDatabase.Refresh();
    }

    private static Texture2D CreateRandomBackground(int size)
    {
        var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
        var pixels = new Color32[size * size];

        // Random gradient direction
        float angle = Random.Range(0f, 360f) * Mathf.Deg2Rad;
        Vector2 gradientDir = new Vector2(Mathf.Cos(angle), Mathf.Sin(angle));

        // Random colors
        ColorHSL c1 = RandomHSL();
        ColorHSL c2 = RandomHSL();

        // Random noise scale (creates varying "room" textures)
        float noiseScale = Random.Range(4f, 20f);
        float noiseAmp = Random.Range(0.05f, 0.25f);

        // Random bias toward top/bottom gradient
        float verticalBias = Random.Range(-0.5f, 0.5f);

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                // Normalized coordinates
                float nx = (float)x / size;
                float ny = (float)y / size;

                // Perlin-like noise (simple sine-based)
                float noise = Mathf.Sin(nx * noiseScale) * Mathf.Sin(ny * noiseScale) * noiseAmp;
                noise += Mathf.Sin(nx * noiseScale * 2.3f + 1.7f) * Mathf.Sin(ny * noiseScale * 1.7f + 2.3f) * noiseAmp * 0.5f;

                // Gradient
                float gradient = Vector2.Dot(gradientDir, new Vector2(nx - 0.5f, ny - 0.5f)) + verticalBias * (ny - 0.5f);
                float t = Mathf.Clamp01(gradient * 0.5f + 0.5f + noise);

                Color color = ColorHSL.Lerp(c1, c2, t).ToColor();
                pixels[y * size + x] = color;
            }
        }

        tex.SetPixels32(pixels);
        tex.Apply();
        return tex;
    }

    private static ColorHSL RandomHSL()
    {
        return new ColorHSL
        {
            h = Random.Range(0f, 1f),
            s = Random.Range(0.1f, 0.6f),
            l = Random.Range(0.15f, 0.65f)
        };
    }

    private struct ColorHSL
    {
        public float h, s, l;

        public Color ToColor()
        {
            float r, g, b;
            if (s == 0)
            {
                r = g = b = l;
            }
            else
            {
                float q = l < 0.5f ? l * (1f + s) : l + s - l * s;
                float p = 2f * l - q;
                r = HueToRgb(p, q, h + 1f / 3f);
                g = HueToRgb(p, q, h);
                b = HueToRgb(p, q, h - 1f / 3f);
            }
            return new Color(r, g, b, 1f);
        }

        public static ColorHSL Lerp(ColorHSL a, ColorHSL b, float t)
        {
            return new ColorHSL
            {
                h = Mathf.Lerp(a.h, b.h, t),
                s = Mathf.Lerp(a.s, b.s, t),
                l = Mathf.Lerp(a.l, b.l, t)
            };
        }

        private static float HueToRgb(float p, float q, float t)
        {
            if (t < 0) t += 1;
            if (t > 1) t -= 1;
            if (t < 1f / 6f) return p + (q - p) * 6f * t;
            if (t < 1f / 2f) return q;
            if (t < 2f / 3f) return p + (q - p) * (2f / 3f - t) * 6f;
            return p;
        }
    }
}

#endif
