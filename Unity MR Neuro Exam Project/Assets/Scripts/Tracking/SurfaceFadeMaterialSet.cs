using System;
using System.Collections.Generic;
using UnityEngine;

namespace Tracking
{
    /// <summary>
    /// Pre-built fade materials for the virtual patient, one per avatar material, made by
    /// Tools > Virtual Patient > Build Fade Materials and loaded from Resources at runtime.
    ///
    /// They are assets rather than runtime copies because the fade is a shader_feature keyword
    /// on MRNeuro/ImmersiveClip: a player build only compiles the keyword combinations some
    /// built material uses, so a copy created on the headset would silently get the variant
    /// without the fade. Living in Resources keeps them (and their variants) in every build.
    /// </summary>
    public sealed class SurfaceFadeMaterialSet : ScriptableObject
    {
        public const string ResourceName = "VirtualPatientFadeMaterials";

        public enum FadeMode
        {
            /// <summary>Swap to <see cref="Entry.fade"/>, an opaque MSAA-coverage fade.</summary>
            Coverage,
            /// <summary>Already alpha blended (lashes, brows): scale its _BaseColor alpha.</summary>
            ScaleAlpha,
            /// <summary>Hidden behind another surface when opaque (the eye under the cornea);
            /// would float in view once that surface fades, so it is not drawn at all.</summary>
            Hide,
        }

        [Serializable]
        public struct Entry
        {
            public Material original;
            public FadeMode mode;
            public Material fade;
        }

        public List<Entry> entries = new List<Entry>();

        [Tooltip("Discards every pixel; stands in for FadeMode.Hide materials.")]
        public Material hiddenMaterial;

        public bool TryGet(Material original, out Entry entry)
        {
            foreach (Entry e in entries)
            {
                if (e.original == original)
                {
                    entry = e;
                    return true;
                }
            }
            entry = default;
            return false;
        }
    }
}
