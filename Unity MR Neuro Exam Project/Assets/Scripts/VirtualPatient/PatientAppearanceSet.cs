using System;
using System.Collections.Generic;
using Tracking;
using UnityEngine;

/// <summary>
/// Material-only appearance variants of the virtual patient, built by
/// Tools > Virtual Patient > Build Appearance Variants and loaded from Resources by
/// <see cref="PatientAppearance"/>. Each variant replaces some of the avatar's materials
/// (shirt, jeans, hair, brows, scalp, shoes, face skin) and carries the matching
/// coverage-fade material so the patient opacity slider keeps the variant.
/// </summary>
public sealed class PatientAppearanceSet : ScriptableObject
{
    public const string ResourceName = "PatientAppearanceVariants";

    [Serializable]
    public struct Slot
    {
        /// <summary>The avatar's own material this slot replaces.</summary>
        public Material original;
        /// <summary>The variant's replacement for <see cref="original"/>.</summary>
        public Material material;
        public SurfaceFadeMaterialSet.FadeMode fadeMode;
        /// <summary>Coverage-fade copy of <see cref="material"/> (FadeMode.Coverage only).</summary>
        public Material fade;
    }

    [Serializable]
    public class Variant
    {
        public string name = "Variant";
        /// <summary>Outfit/hair look: 0 Healthy, 1 Spasticity, 2 Rigidity (followed by condition), 3+ manual.</summary>
        public int look;
        /// <summary>Face texture alternative within the look (0-based).</summary>
        public int face;
        public List<Slot> slots = new List<Slot>();
    }

    public List<Variant> variants = new List<Variant>();
}
