using System.Collections.Generic;

namespace Tracking
{
    /// <summary>
    /// Minimal 3x5 bitmap font for burning text into a raw RGBA byte buffer.
    ///
    /// QA overlays are drawn on a worker thread, where TextMeshPro and every other Unity
    /// text API are off-limits. The numbers on an overlay (hinge angle, frame index,
    /// trust flags) are the whole point of it — an overlay you cannot read the angle off
    /// only tells you the markers moved, not whether they moved to the right place.
    ///
    /// Glyphs are written as literal pixel art so a wrong one is obvious on sight.
    /// All coordinates are top-down (row 0 = top), matching the label convention.
    /// </summary>
    public static class TinyTextRenderer
    {
        private const int GlyphW = 3;
        private const int GlyphH = 5;

        private static readonly Dictionary<char, string[]> Glyphs = new Dictionary<char, string[]>
        {
            ['0'] = new[] { "###", "#.#", "#.#", "#.#", "###" },
            ['1'] = new[] { "..#", "..#", "..#", "..#", "..#" },
            ['2'] = new[] { "###", "..#", "###", "#..", "###" },
            ['3'] = new[] { "###", "..#", "###", "..#", "###" },
            ['4'] = new[] { "#.#", "#.#", "###", "..#", "..#" },
            ['5'] = new[] { "###", "#..", "###", "..#", "###" },
            ['6'] = new[] { "###", "#..", "###", "#.#", "###" },
            ['7'] = new[] { "###", "..#", "..#", "..#", "..#" },
            ['8'] = new[] { "###", "#.#", "###", "#.#", "###" },
            ['9'] = new[] { "###", "#.#", "###", "..#", "###" },

            ['A'] = new[] { "###", "#.#", "###", "#.#", "#.#" },
            ['B'] = new[] { "##.", "#.#", "##.", "#.#", "##." },
            ['C'] = new[] { "###", "#..", "#..", "#..", "###" },
            ['D'] = new[] { "##.", "#.#", "#.#", "#.#", "##." },
            ['E'] = new[] { "###", "#..", "###", "#..", "###" },
            ['F'] = new[] { "###", "#..", "###", "#..", "#.." },
            ['G'] = new[] { "###", "#..", "#.#", "#.#", "###" },
            ['H'] = new[] { "#.#", "#.#", "###", "#.#", "#.#" },
            ['I'] = new[] { "###", ".#.", ".#.", ".#.", "###" },
            ['J'] = new[] { "..#", "..#", "..#", "#.#", "###" },
            ['K'] = new[] { "#.#", "#.#", "##.", "#.#", "#.#" },
            ['L'] = new[] { "#..", "#..", "#..", "#..", "###" },
            ['M'] = new[] { "#.#", "###", "###", "#.#", "#.#" },
            ['N'] = new[] { "#.#", "###", "###", "###", "#.#" },
            ['O'] = new[] { "###", "#.#", "#.#", "#.#", "###" },
            ['P'] = new[] { "###", "#.#", "###", "#..", "#.." },
            ['Q'] = new[] { "###", "#.#", "#.#", "###", "..#" },
            ['R'] = new[] { "###", "#.#", "###", "##.", "#.#" },
            ['S'] = new[] { "###", "#..", "###", "..#", "###" },
            ['T'] = new[] { "###", ".#.", ".#.", ".#.", ".#." },
            ['U'] = new[] { "#.#", "#.#", "#.#", "#.#", "###" },
            ['V'] = new[] { "#.#", "#.#", "#.#", "#.#", ".#." },
            ['W'] = new[] { "#.#", "#.#", "###", "###", "#.#" },
            ['X'] = new[] { "#.#", "#.#", ".#.", "#.#", "#.#" },
            ['Y'] = new[] { "#.#", "#.#", ".#.", ".#.", ".#." },
            ['Z'] = new[] { "###", "..#", ".#.", "#..", "###" },

            ['-'] = new[] { "...", "...", "###", "...", "..." },
            ['.'] = new[] { "...", "...", "...", "...", ".#." },
            [':'] = new[] { "...", ".#.", "...", ".#.", "..." },
            ['/'] = new[] { "..#", "..#", ".#.", "#..", "#.." },
            ['#'] = new[] { "#.#", "###", "#.#", "###", "#.#" },
            ['%'] = new[] { "#.#", "..#", ".#.", "#..", "#.#" },
            ['+'] = new[] { "...", ".#.", "###", ".#.", "..." },
            ['='] = new[] { "...", "###", "...", "###", "..." },
            ['('] = new[] { "..#", ".#.", ".#.", ".#.", "..#" },
            [')'] = new[] { "#..", ".#.", ".#.", ".#.", "#.." },
            ['*'] = new[] { "#.#", ".#.", "#.#", "...", "..." },   // stands in for the degree sign
            [' '] = new[] { "...", "...", "...", "...", "..." },
        };

        /// <summary>
        /// Draws text into an RGBA byte buffer. <paramref name="scale"/> multiplies the
        /// 3x5 cell; at 1280x960 a scale of 3 or 4 stays readable when the QA image is
        /// viewed at a glance. Characters with no glyph render as blanks rather than
        /// throwing — a QA overlay must never be the thing that crashes a capture.
        /// </summary>
        public static void DrawText(byte[] rgba, int imgW, int imgH, string text, int x, int y,
            int scale, byte r, byte g, byte b, bool withShadow = true)
        {
            if (string.IsNullOrEmpty(text) || rgba == null) return;
            if (scale < 1) scale = 1;

            int penX = x;
            foreach (char raw in text)
            {
                char c = char.ToUpperInvariant(raw);
                if (!Glyphs.TryGetValue(c, out var glyph))
                {
                    penX += (GlyphW + 1) * scale;
                    continue;
                }

                for (int gy = 0; gy < GlyphH; gy++)
                {
                    for (int gx = 0; gx < GlyphW; gx++)
                    {
                        if (glyph[gy][gx] != '#') continue;

                        for (int sy = 0; sy < scale; sy++)
                        {
                            for (int sx = 0; sx < scale; sx++)
                            {
                                int px = penX + gx * scale + sx;
                                int py = y + gy * scale + sy;

                                // A dark halo keeps light text legible over a bright
                                // passthrough frame, which is most of the lab.
                                if (withShadow)
                                    SetPixel(rgba, imgW, imgH, px + scale, py + scale, 0, 0, 0);
                                SetPixel(rgba, imgW, imgH, px, py, r, g, b);
                            }
                        }
                    }
                }

                penX += (GlyphW + 1) * scale;
            }
        }

        public static int MeasureWidth(string text, int scale) =>
            string.IsNullOrEmpty(text) ? 0 : text.Length * (GlyphW + 1) * scale;

        public static int LineHeight(int scale) => (GlyphH + 2) * scale;

        /// <summary>Sets one pixel, ignoring out-of-bounds writes.</summary>
        public static void SetPixel(byte[] rgba, int imgW, int imgH, int x, int y, byte r, byte g, byte b)
        {
            if (x < 0 || y < 0 || x >= imgW || y >= imgH) return;
            int i = (y * imgW + x) * 4;
            if (i < 0 || i + 3 >= rgba.Length) return;
            rgba[i] = r;
            rgba[i + 1] = g;
            rgba[i + 2] = b;
            rgba[i + 3] = 255;
        }

        /// <summary>Filled square centred on a point — the keypoint marker.</summary>
        public static void DrawFilledSquare(byte[] rgba, int imgW, int imgH, int cx, int cy, int halfSize,
            byte r, byte g, byte b)
        {
            for (int dy = -halfSize; dy <= halfSize; dy++)
                for (int dx = -halfSize; dx <= halfSize; dx++)
                    SetPixel(rgba, imgW, imgH, cx + dx, cy + dy, r, g, b);
        }

        /// <summary>Hollow square — marks a keypoint that projected outside the frame.</summary>
        public static void DrawHollowSquare(byte[] rgba, int imgW, int imgH, int cx, int cy, int halfSize,
            byte r, byte g, byte b)
        {
            for (int d = -halfSize; d <= halfSize; d++)
            {
                SetPixel(rgba, imgW, imgH, cx + d, cy - halfSize, r, g, b);
                SetPixel(rgba, imgW, imgH, cx + d, cy + halfSize, r, g, b);
                SetPixel(rgba, imgW, imgH, cx - halfSize, cy + d, r, g, b);
                SetPixel(rgba, imgW, imgH, cx + halfSize, cy + d, r, g, b);
            }
        }

        /// <summary>Crosshair with a gap at the centre so the pixel under it stays visible.</summary>
        public static void DrawCrosshair(byte[] rgba, int imgW, int imgH, int cx, int cy, int arm, int gap,
            byte r, byte g, byte b)
        {
            for (int d = gap; d <= arm; d++)
            {
                SetPixel(rgba, imgW, imgH, cx + d, cy, r, g, b);
                SetPixel(rgba, imgW, imgH, cx - d, cy, r, g, b);
                SetPixel(rgba, imgW, imgH, cx, cy + d, r, g, b);
                SetPixel(rgba, imgW, imgH, cx, cy - d, r, g, b);
            }
        }

        /// <summary>Bresenham line — used for the arm skeleton and the crop outline.</summary>
        public static void DrawLine(byte[] rgba, int imgW, int imgH, int x0, int y0, int x1, int y1,
            byte r, byte g, byte b, int thickness = 1)
        {
            int dx = System.Math.Abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
            int dy = -System.Math.Abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
            int err = dx + dy;
            int half = thickness / 2;

            while (true)
            {
                for (int oy = -half; oy <= half; oy++)
                    for (int ox = -half; ox <= half; ox++)
                        SetPixel(rgba, imgW, imgH, x0 + ox, y0 + oy, r, g, b);

                if (x0 == x1 && y0 == y1) break;
                int e2 = 2 * err;
                if (e2 >= dy) { err += dy; x0 += sx; }
                if (e2 <= dx) { err += dx; y0 += sy; }
            }
        }

        public static void DrawRect(byte[] rgba, int imgW, int imgH, int x, int y, int w, int h,
            byte r, byte g, byte b, int thickness = 1)
        {
            DrawLine(rgba, imgW, imgH, x, y, x + w, y, r, g, b, thickness);
            DrawLine(rgba, imgW, imgH, x, y + h, x + w, y + h, r, g, b, thickness);
            DrawLine(rgba, imgW, imgH, x, y, x, y + h, r, g, b, thickness);
            DrawLine(rgba, imgW, imgH, x + w, y, x + w, y + h, r, g, b, thickness);
        }
    }
}
