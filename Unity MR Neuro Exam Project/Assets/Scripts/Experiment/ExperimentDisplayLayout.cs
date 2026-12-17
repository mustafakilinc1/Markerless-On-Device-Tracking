using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace Experiment
{
    /// <summary>
    /// C# port of Tools/ExperimentRig/rig/layout.py (SPEC section 5). Coordinates are screen pixels,
    /// top-left origin. Keep numerically identical to the Python (same rounding, same int truncation).
    /// </summary>
    public sealed class ExperimentDisplayLayout
    {
        public const double TopBand = 0.08, BottomBand = 0.08, MarkerTile = 0.12, CodeCellFrac = 0.035, CodeGapFrac = 0.004;
        public const int CodeBits = 16, CodeCells = 2 + CodeBits;

        public int ScreenW, ScreenH;
        public RectInt Img;
        public int Tile;
        public RectInt[] MarkerRects;        // TL, TR, BR, BL (ids 0,1,2,3)
        public double CodeX0, CodeYc, CodeCell, CodePitch;
        public RectInt TextRect;

        public static ExperimentDisplayLayout Compute(int W, int H, int imgW, int imgH)
        {
            var l = new ExperimentDisplayLayout { ScreenW = W, ScreenH = H };
            int bandT = (int)Math.Round(TopBand * H), bandB = (int)Math.Round(BottomBand * H);
            int availH = H - bandT - bandB;
            double s = Math.Min((double)W / imgW, (double)availH / imgH);
            int w = (int)Math.Round(imgW * s), h = (int)Math.Round(imgH * s);
            int x = (W - w) / 2, y = bandT + (availH - h) / 2;
            l.Img = new RectInt(x, y, w, h);
            int tile = (int)Math.Round(MarkerTile * H);
            l.Tile = tile;
            // Content box = image rect widened by 1.08*tile each side (clamped): markers, code and text are placed
            // relative to it, not to the screen edges (rig/layout.py is the reference; keep them identical).
            int pad = (int)Math.Round(MarkerTile * H * 1.08);
            int cx0 = Math.Max(0, x - pad), cx1 = Math.Min(W, x + w + pad);
            l.MarkerRects = new[]
            {
                new RectInt(cx0, 0, tile, tile), new RectInt(cx1 - tile, 0, tile, tile),
                new RectInt(cx1 - tile, H - tile, tile, tile), new RectInt(cx0, H - tile, tile, tile),
            };
            double c = CodeCellFrac * H;
            double pitch = c + CodeGapFrac * H;
            double x0 = (cx0 + cx1) / 2.0 - CodeCells * pitch / 2.0;
            l.CodeCell = c; l.CodePitch = pitch; l.CodeX0 = x0;
            l.CodeYc = bandT / 2.0;
            l.TextRect = new RectInt(cx0 + pad, H - bandB, (cx1 - pad) - (cx0 + pad), bandB);
            return l;
        }

        /// <summary>18 cell values: start guard 0,1 then 16 bits of seq, MSB first.</summary>
        public static void CodeBitsOf(long seq, int[] bits)
        {
            long v = seq & 0xFFFF;
            bits[0] = 0; bits[1] = 1;
            for (int i = 0; i < CodeBits; i++) bits[2 + i] = (int)((v >> (15 - i)) & 1);
        }

        public static string LabelText(int seq, string itemId, double? gtAngle, string source, string shown)
        {
            string gt = gtAngle.HasValue ? gtAngle.Value.ToString("F1", System.Globalization.CultureInfo.InvariantCulture) : "n/a";
            return "#" + seq + "  " + itemId + "  GT " + gt + "\u00B0  " + source + "  shown " + shown;
        }
    }

    /// <summary>The four ArUco DICT_4X4_50 tiles as 6x6 bit grids, read from Tools/ExperimentRig/assets/*.png.</summary>
    public static class ExperimentArucoTiles
    {
        private static bool[][,] _bits;   // [id][row,col] true = white, 6x6 inner marker

        public static bool[,] Get(int id)
        {
            if (_bits == null) Load();
            return _bits[id];
        }

        private static void Load()
        {
            _bits = new bool[4][,];
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Tools", "ExperimentRig", "assets"));
            for (int id = 0; id < 4; id++)
            {
                string p = Path.Combine(dir, "aruco_4x4_50_id" + id + ".png");
                var tex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
                if (!File.Exists(p) || !ImageConversion.LoadImage(tex, File.ReadAllBytes(p)))
                    throw new FileNotFoundException("ArUco tile PNG missing/unreadable: " + p);
                int cell = tex.width / 8;     // tile = 8x8 cells, one quiet-zone cell all around
                var g = new bool[6, 6];
                for (int r = 0; r < 6; r++)
                    for (int c = 0; c < 6; c++)
                    {
                        // PNG row 0 is the top; Texture2D rows are bottom-up.
                        int px = (c + 1) * cell + cell / 2;
                        int py = tex.height - 1 - ((r + 1) * cell + cell / 2);
                        g[r, c] = tex.GetPixel(px, py).r > 0.5f;
                    }
                _bits[id] = g;
                UnityEngine.Object.Destroy(tex);
            }
        }
    }

    /// <summary>Python random.Random(seed).randint port (MT19937 init_by_array + getrandbits rejection), so the
    /// sync-burst schedule is bit-identical to rig/playlist.py sync_sequence.</summary>
    public sealed class PyRandom
    {
        private readonly uint[] _mt = new uint[624];
        private int _idx = 624;

        public PyRandom(uint seed)
        {
            InitGenrand(19650218u);
            uint[] key = { seed };
            int i = 1, j = 0;
            for (int k = Math.Max(624, key.Length); k > 0; k--)
            {
                _mt[i] = (_mt[i] ^ ((_mt[i - 1] ^ (_mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint)j;
                i++; j++;
                if (i >= 624) { _mt[0] = _mt[623]; i = 1; }
                if (j >= key.Length) j = 0;
            }
            for (int k = 623; k > 0; k--)
            {
                _mt[i] = (_mt[i] ^ ((_mt[i - 1] ^ (_mt[i - 1] >> 30)) * 1566083941u)) - (uint)i;
                i++;
                if (i >= 624) { _mt[0] = _mt[623]; i = 1; }
            }
            _mt[0] = 0x80000000u;
        }

        private void InitGenrand(uint s)
        {
            _mt[0] = s;
            for (int i = 1; i < 624; i++) _mt[i] = 1812433253u * (_mt[i - 1] ^ (_mt[i - 1] >> 30)) + (uint)i;
        }

        private uint Next32()
        {
            if (_idx >= 624)
            {
                for (int k = 0; k < 624; k++)
                {
                    uint y = (_mt[k] & 0x80000000u) | (_mt[(k + 1) % 624] & 0x7fffffffu);
                    uint v = _mt[(k + 397) % 624] ^ (y >> 1);
                    if ((y & 1u) != 0) v ^= 0x9908b0dfu;
                    _mt[k] = v;
                }
                _idx = 0;
            }
            uint x = _mt[_idx++];
            x ^= x >> 11; x ^= (x << 7) & 0x9d2c5680u; x ^= (x << 15) & 0xefc60000u; x ^= x >> 18;
            return x;
        }

        public int RandInt(int a, int b)
        {
            int n = b - a + 1;
            int k = 0; for (int t = n; t > 0; t >>= 1) k++;
            uint r = Next32() >> (32 - k);
            while (r >= (uint)n) r = Next32() >> (32 - k);
            return a + (int)r;
        }

        /// <summary>rig/playlist.py sync_sequence: (level, ms), level alternates starting white; end uses seed+1.</summary>
        public static List<KeyValuePair<int, int>> SyncSequence(int seed, int segments, int minMs, int maxMs, bool end)
        {
            var rng = new PyRandom((uint)(seed + (end ? 1 : 0)));
            var list = new List<KeyValuePair<int, int>>();
            for (int i = 0; i < segments; i++)
                list.Add(new KeyValuePair<int, int>(1 - (i % 2), rng.RandInt(minMs, maxMs)));
            return list;
        }
    }
}
