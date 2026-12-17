using System.Text;
using UnityEngine;

namespace Tracking
{
    /// <summary>
    /// Live coverage of a capture session: camera elevation × viewing direction relative to
    /// the hinge axis × hinge-angle bin, plus how many frames had a hand on the forearm.
    ///
    /// Why: v003 was one session from one narrow viewpoint sector (elevation 13–57°, a
    /// 70° azimuth band), which capped what every later analysis could conclude — e.g. the
    /// angle head's low-camera bias could be seen but not settled. Showing the operator the
    /// empty cells while capturing is the cheapest way to fill them.
    /// </summary>
    public sealed class CaptureCoverage
    {
        // Rows: camera elevation above the elbow. Columns: angle between the view ray and the
        // hinge axis (face-on = rotation plane seen flat, best for the angle; edge-on = flexion
        // moves toward/away from the camera). Inner bins: hinge angle.
        private static readonly float[] ElevationEdges = { 20f, 45f };      // low | mid | high
        private static readonly float[] ObliquityEdges = { 40f, 70f };      // face-on | oblique | edge-on
        public const int AngleBins = 4;

        private readonly int[,,] _counts = new int[3, 3, AngleBins];
        public int Total { get; private set; }
        public int HandOnForearm { get; private set; }
        public int TargetPerCell { get; set; } = 40;

        public void Reset()
        {
            System.Array.Clear(_counts, 0, _counts.Length);
            Total = 0;
            HandOnForearm = 0;
        }

        /// <param name="cameraPos">World camera position for this frame.</param>
        /// <param name="elbowWorld">World elbow keypoint.</param>
        /// <param name="hingeAxisWorld">World hinge axis direction (any length).</param>
        /// <param name="hingeDeg">Labelled hinge angle (model space).</param>
        /// <param name="rangeDeg">Physical hinge range (min, max).</param>
        /// <param name="handDistForearmM">Label's min_hand_dist_forearm_m (-1 = no hand).</param>
        public void Add(Vector3 cameraPos, Vector3 elbowWorld, Vector3 hingeAxisWorld,
            float hingeDeg, Vector2 rangeDeg, float handDistForearmM)
        {
            Vector3 toCam = cameraPos - elbowWorld;
            if (toCam.sqrMagnitude < 1e-6f || hingeAxisWorld.sqrMagnitude < 1e-8f) return;

            float elev = Mathf.Asin(Mathf.Clamp(Vector3.Dot(toCam.normalized, Vector3.up), -1f, 1f)) * Mathf.Rad2Deg;
            float a = Vector3.Angle(-toCam, hingeAxisWorld);
            float obl = a > 90f ? 180f - a : a;

            int r = elev < ElevationEdges[0] ? 0 : elev < ElevationEdges[1] ? 1 : 2;
            int c = obl < ObliquityEdges[0] ? 0 : obl < ObliquityEdges[1] ? 1 : 2;
            float lo = Mathf.Min(rangeDeg.x, rangeDeg.y), hi = Mathf.Max(rangeDeg.x, rangeDeg.y);
            float t = hi > lo ? Mathf.InverseLerp(hi, lo, hingeDeg) : 0f;   // 0 = extension end
            int b = Mathf.Clamp(Mathf.FloorToInt(t * AngleBins), 0, AngleBins - 1);

            _counts[r, c, b]++;
            Total++;
            if (handDistForearmM >= 0f && handDistForearmM < 0.06f) HandOnForearm++;
        }

        private char Glyph(int n)
        {
            if (n <= 0) return '.';
            if (n < TargetPerCell / 2) return 'o';
            if (n < TargetPerCell) return 'O';
            return '#';
        }

        /// <summary>TMP rich text: 3×3 view grid, each cell four angle bins from
        /// extension to deep flexion.</summary>
        public string Summary()
        {
            var sb = new StringBuilder(256);
            sb.Append("<b>CAPTURE COVERAGE</b>  per cell: 4 angle bins, extension→flexion\n");
            sb.Append($". none  o <{TargetPerCell / 2}  O <{TargetPerCell}  # ≥{TargetPerCell} frames\n");
            sb.Append("<mspace=0.62em>");
            sb.Append("       face     obliq    edge\n");
            string[] rows = { "high ", "mid  ", "low  " };
            for (int ri = 2; ri >= 0; ri--)
            {
                sb.Append(rows[2 - ri]);
                for (int c = 0; c < 3; c++)
                {
                    sb.Append("  ");
                    for (int b = 0; b < AngleBins; b++) sb.Append(Glyph(_counts[ri, c, b]));
                    sb.Append("   ");
                }
                sb.Append('\n');
            }
            sb.Append("</mspace>");
            int filled = 0;
            foreach (int n in _counts) if (n >= TargetPerCell) filled++;
            sb.Append($"labeled {Total}  |  hand on forearm {HandOnForearm}  |  cells done {filled}/{_counts.Length}");
            return sb.ToString();
        }
    }
}
