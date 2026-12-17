using System.Collections.Generic;
using UnityEngine;

namespace Tracking
{
    /// <summary>
    /// Snapshot of both tracked hands' joint positions for capture labels.
    ///
    /// Why: the trainee's hand grips the forearm during the exam (Phase 0b: 38% of
    /// deep-flexion frames), and nothing in a label said so. Recording the joints at capture
    /// time makes "hand on the forearm" a filterable field for evaluation bins and future
    /// visibility labels, at the cost of reading ~26 Transforms per hand.
    ///
    /// Typed OVRSkeleton access, no reflection, and the component lookup is cached and
    /// refreshed once per second (FindObjectsByType is a scene-wide scan; the 2026-07-12
    /// occlusion veto was removed partly because it paid that cost every frame).
    /// </summary>
    public static class HandJointSampler
    {
        public struct Hand
        {
            public bool IsLeft;
            public bool Tracked;
            public bool HighConfidence;
            public Vector3[] Joints;
        }

        private const float RefreshIntervalSec = 1f;
        private static OVRSkeleton[] _skeletons = System.Array.Empty<OVRSkeleton>();
        private static float _lastRefresh = float.NegativeInfinity;
        private static readonly List<Hand> _scratch = new List<Hand>(2);

        /// <summary>Hand skeletons that exist in the scene; each with Tracked=false when the
        /// runtime has no data (controllers in use, hand out of view).</summary>
        public static IReadOnlyList<Hand> Sample()
        {
            float now = Time.realtimeSinceStartup;
            if (now - _lastRefresh > RefreshIntervalSec)
            {
                _lastRefresh = now;
                _skeletons = Object.FindObjectsByType<OVRSkeleton>(FindObjectsSortMode.None);
            }

            _scratch.Clear();
            foreach (var s in _skeletons)
            {
                if (s == null) continue;
                var type = s.GetSkeletonType();
                bool left = type == OVRSkeleton.SkeletonType.HandLeft || type == OVRSkeleton.SkeletonType.XRHandLeft;
                bool right = type == OVRSkeleton.SkeletonType.HandRight || type == OVRSkeleton.SkeletonType.XRHandRight;
                if (!left && !right) continue;

                var hand = new Hand { IsLeft = left };
                var bones = s.Bones;
                hand.Tracked = s.IsInitialized && s.IsDataValid && bones != null && bones.Count > 0;
                hand.HighConfidence = hand.Tracked && s.IsDataHighConfidence;
                if (hand.Tracked)
                {
                    hand.Joints = new Vector3[bones.Count];
                    for (int i = 0; i < bones.Count; i++)
                        hand.Joints[i] = bones[i]?.Transform != null ? bones[i].Transform.position : Vector3.zero;
                }
                _scratch.Add(hand);
            }
            return _scratch;
        }

        /// <summary>Shortest distance from any joint to the segment a–b (metres).</summary>
        public static float MinDistanceToSegment(Vector3[] joints, Vector3 a, Vector3 b)
        {
            if (joints == null || joints.Length == 0) return float.PositiveInfinity;
            Vector3 ab = b - a;
            float len2 = Mathf.Max(ab.sqrMagnitude, 1e-9f);
            float best = float.PositiveInfinity;
            foreach (var p in joints)
            {
                float t = Mathf.Clamp01(Vector3.Dot(p - a, ab) / len2);
                best = Mathf.Min(best, Vector3.Distance(p, a + t * ab));
            }
            return best;
        }
    }
}
