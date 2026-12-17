using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection;
using UnityEngine;

namespace Experiment
{
    /// <summary>
    /// Thin adapter over SyntheticKeypointDataGenerator (not edited): drives the hinge through its private
    /// SetHingeAngle, projects the GT keypoints through its private ProjectKeypoints, and places the render
    /// camera on the generator's participant-view sector with the Quest 4:3 capture projection.
    /// </summary>
    public sealed class ExperimentSimArmRig
    {
        public struct View
        {
            public float Azimuth, Elevation, Distance;
            public string Desc;
        }

        public struct Kp
        {
            public bool Valid;
            public float X, Y;    // render-texture pixels, TOP-down origin
        }

        private readonly SyntheticKeypointDataGenerator _gen;
        private readonly MethodInfo _setHinge, _project;
        public Camera Cam { get; private set; }
        public RenderTexture Rt { get; private set; }

        public ExperimentSimArmRig(SyntheticKeypointDataGenerator gen)
        {
            _gen = gen;
            const BindingFlags F = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
            _setHinge = typeof(SyntheticKeypointDataGenerator).GetMethod("SetHingeAngle", F);
            _project = typeof(SyntheticKeypointDataGenerator).GetMethod("ProjectKeypoints", F);
            if (_setHinge == null || _project == null)
                throw new MissingMethodException("SyntheticKeypointDataGenerator.SetHingeAngle/ProjectKeypoints not found");
            var pause = typeof(SyntheticKeypointDataGenerator).GetMethod("PauseLiveTracking", F);
            if (pause != null) pause.Invoke(gen, null);   // same live-tracking pause the generator does while generating

            // The scene's serialized sector is the stale wide one (az 0, el 8, +-90 deg, 0.28-0.8 m). Use the
            // participant sector measured from real Quest captures (the generator's own recorded defaults).
            gen.frontAzimuthDeg = 13.60854f;
            gen.referenceElevationDeg = 50.62621f;
            gen.azimuthOffsetRange = new Vector2(-2.72171f, 2.72171f);
            gen.elevationOffsetRange = new Vector2(-10.12524f, 10.12524f);
            gen.cameraDistance = new Vector2(0.35211188f, 0.52816784f);
            gen.closeRangeBias = 0.45f;
            gen.closeRangeMax = 0.35f;

            Cam = Camera.main != null ? Camera.main : UnityEngine.Object.FindFirstObjectByType<Camera>();
            if (Cam == null) throw new InvalidOperationException("no camera in scene");
            if (Cam.tag != "MainCamera") Cam.tag = "MainCamera";   // splat renderer only draws for MainCamera
            var drv = Cam.GetComponent<UnityEngine.InputSystem.XR.TrackedPoseDriver>();
            if (drv != null) drv.enabled = false;

            Rt = new RenderTexture(gen.renderResolution.x, gen.renderResolution.y, 24, RenderTextureFormat.ARGB32)
            { name = "ExperimentSimArmRT", filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp };
            Rt.Create();
            Cam.targetTexture = Rt;
            Cam.clearFlags = CameraClearFlags.SolidColor;
            if (gen.useQuestCaptureProjection)
            {
                Cam.fieldOfView = gen.questVerticalFovDeg;
                Cam.aspect = gen.questProjectionAspect;
                Cam.lensShift = Vector2.zero;
            }
        }

        public void SetBackground(Color c, bool transparent)
        {
            Cam.backgroundColor = transparent ? new Color(0, 0, 0, 0) : c;
        }

        public void Dispose()
        {
            if (Cam != null) Cam.targetTexture = null;
            if (Rt != null) { Rt.Release(); UnityEngine.Object.Destroy(Rt); }
        }

        // ── Views ───────────────────────────────────────────────────
        public View FrontView()
        {
            float d = 0.5f * (_gen.cameraDistance.x + _gen.cameraDistance.y);
            return Make(_gen.frontAzimuthDeg, _gen.referenceElevationDeg, d, "front");
        }

        private static View Make(float az, float el, float d, string desc)
        {
            return new View { Azimuth = az, Elevation = Mathf.Clamp(el, -89f, 89f), Distance = d, Desc = desc };
        }

        /// <summary>view = null/"front"/preset names joined by underscore (left,right,high,low,near,far), "random[:seed]",
        /// or a dictionary {azimuth_deg, elevation_deg, distance_m} (absolute; missing keys = front values).</summary>
        public View Resolve(object spec, string itemId, int playlistSeed)
        {
            View f = FrontView();
            var dict = spec as Dictionary<string, object>;
            if (dict != null)
            {
                float az = (float)ExperimentJson.Num(dict, "azimuth_deg", f.Azimuth);
                float el = (float)ExperimentJson.Num(dict, "elevation_deg", f.Elevation);
                float di = (float)ExperimentJson.Num(dict, "distance_m", f.Distance);
                return Make(az, el, di, string.Format(CultureInfo.InvariantCulture, "explicit az={0:F2} el={1:F2} d={2:F3}", az, el, di));
            }
            string s = ((spec as string) ?? "front").Trim().ToLowerInvariant();
            if (s.StartsWith("random"))
            {
                int seed = playlistSeed;
                int colon = s.IndexOf(':');
                int sv;
                if (colon > 0 && int.TryParse(s.Substring(colon + 1), out sv)) seed = sv;
                int h = seed * 31;
                foreach (char ch in itemId ?? "") h = h * 31 + ch;
                var rng = new System.Random(h);
                float azLo = Mathf.Min(_gen.azimuthOffsetRange.x, _gen.azimuthOffsetRange.y);
                float azHi = Mathf.Max(_gen.azimuthOffsetRange.x, _gen.azimuthOffsetRange.y);
                float elLo = Mathf.Min(_gen.elevationOffsetRange.x, _gen.elevationOffsetRange.y);
                float elHi = Mathf.Max(_gen.elevationOffsetRange.x, _gen.elevationOffsetRange.y);
                float az = f.Azimuth + Mathf.Lerp(azLo, azHi, (float)rng.NextDouble());
                float el = f.Elevation + Mathf.Lerp(elLo, elHi, (float)rng.NextDouble());
                bool close = rng.NextDouble() < _gen.closeRangeBias;
                float dmax = close ? Mathf.Min(_gen.closeRangeMax, _gen.cameraDistance.y) : _gen.cameraDistance.y;
                float di = Mathf.Lerp(_gen.cameraDistance.x, dmax, (float)rng.NextDouble());
                return Make(az, el, di, string.Format(CultureInfo.InvariantCulture, "random az={0:F2} el={1:F2} d={2:F3}", az, el, di));
            }
            float azOff = 0, elOff = 0, dist = f.Distance;
            float azMax = Mathf.Max(Mathf.Abs(_gen.azimuthOffsetRange.x), Mathf.Abs(_gen.azimuthOffsetRange.y));
            float elMax = Mathf.Max(Mathf.Abs(_gen.elevationOffsetRange.x), Mathf.Abs(_gen.elevationOffsetRange.y));
            foreach (string tok in s.Split(new[] { '_', '+', ' ' }))
            {
                switch (tok)
                {
                    case "front": case "": break;
                    case "left": azOff -= azMax; break;
                    case "right": azOff += azMax; break;
                    case "high": elOff += elMax; break;
                    case "low": elOff -= elMax; break;
                    case "near": dist = _gen.cameraDistance.x; break;
                    case "far": dist = _gen.cameraDistance.y; break;
                    default: throw new FormatException("unknown view '" + spec + "'");
                }
            }
            return Make(f.Azimuth + azOff, f.Elevation + elOff, dist, s);
        }

        // ── Per-frame pose ──────────────────────────────────────────
        public Pose Apply(float hingeDeg, View v)
        {
            _setHinge.Invoke(_gen, new object[] { hingeDeg });
            Vector3 target = _gen.ArmTargetWorld(hingeDeg);
            float er = v.Elevation * Mathf.Deg2Rad, ar = v.Azimuth * Mathf.Deg2Rad;
            Vector3 dir = new Vector3(Mathf.Cos(er) * Mathf.Sin(ar), Mathf.Sin(er), Mathf.Cos(er) * Mathf.Cos(ar));
            Vector3 pos = target + dir * v.Distance;
            Vector3 aim = (target - pos).normalized;
            Vector3 up = Mathf.Abs(Vector3.Dot(aim, Vector3.up)) > 0.98f ? Vector3.forward : Vector3.up;
            var pose = new Pose(pos, Quaternion.LookRotation(aim, up));
            Cam.transform.SetPositionAndRotation(pose.position, pose.rotation);
            return pose;
        }

        /// <summary>tip, mid, hinge in RT pixels (top-down). Valid only when inside the frame.</summary>
        public void Project(Pose pose, Kp[] outKps)
        {
            var labels = (List<KeypointLabel>)_project.Invoke(_gen, new object[] { pose, Cam });
            int h = Rt.height, w = Rt.width;
            for (int i = 0; i < 3; i++) outKps[i] = default(Kp);
            foreach (var l in labels)
            {
                int idx = l.name.Contains("tip") || l.name.Contains("end") ? 0 : l.name.Contains("mid") ? 1 : l.name.Contains("hinge") ? 2 : -1;
                if (idx < 0) continue;
                // generator labels are bottom-up (WorldToScreenPoint); top-down y = h - y (its SaveFrame convention).
                float x = l.x, y = h - l.y;
                bool ok = !float.IsNaN(x) && !float.IsNaN(y) && x >= 0 && x <= w && y >= 0 && y <= h;
                outKps[idx] = new Kp { Valid = ok, X = x, Y = y };
            }
        }
    }
}
