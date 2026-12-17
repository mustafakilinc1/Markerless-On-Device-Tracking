using UnityEngine;

/// <summary>Neurological presentation the virtual patient acts out.</summary>
public enum PatientCondition
{
    Healthy,
    /// <summary>Multiple sclerosis with mild hemispasticity: spastic tone, brisk ankle reflex, clonus.</summary>
    Spasticity,
    /// <summary>Parkinsonian syndrome: cogwheel rigidity (rigidity + superimposed tremor), bradykinesia, hypomimia, resting tremor, stooped posture.</summary>
    Rigidity,
}

/// <summary>
/// Clinical severity grades the virtual patient can show, matched to what the arm trainer
/// simulates: spasticity MAS 1-4, cogwheel rigidity UPDRS 1-3. Healthy has no grade (0).
/// </summary>
public static class PatientSeverity
{
    public static int Min(PatientCondition c) => c == PatientCondition.Healthy ? 0 : 1;

    public static int Max(PatientCondition c)
    {
        switch (c)
        {
            case PatientCondition.Spasticity: return 4;
            case PatientCondition.Rigidity: return 3;
            default: return 0;
        }
    }

    public static int Clamp(PatientCondition c, int level) => Mathf.Clamp(level, Min(c), Max(c));

    /// <summary>Short scale label for the UI, e.g. "MAS 2" or "UPDRS 3".</summary>
    public static string Label(PatientCondition c, int level)
    {
        switch (c)
        {
            case PatientCondition.Spasticity: return $"MAS {level}";
            case PatientCondition.Rigidity: return $"UPDRS {level}";
            default: return "-";
        }
    }
}

/// <summary>
/// Tunables for one <see cref="PatientCondition"/>. "Affected side" values apply to the
/// hemiparetic / tremor-dominant side (<see cref="VirtualPatientBehaviour.AffectedSide"/>);
/// the other side always uses the healthy reflexes.
///
/// Continuous values (posture, tremor, expressivity) crossfade when the condition changes;
/// rates and ankle-test values take effect immediately.
/// </summary>
[System.Serializable]
public class PatientConditionProfile
{
    [Header("Face")]
    [Tooltip("Spontaneous blinks per minute. Healthy adults ~15-20; Parkinsonian hypomimia ~5-10.")]
    public float blinksPerMinute = 17f;
    [Tooltip("Spontaneous social smiles per minute.")]
    public float smilesPerMinute = 2.5f;
    [Tooltip("Peak smile weight (0-1). Hypomimia shrinks and slows it.")]
    [Range(0f, 1f)] public float smileAmplitude = 0.7f;
    [Tooltip("Resting lip parting (0-1). Parkinsonian 'masked face' rests with the lips slightly apart.")]
    [Range(0f, 1f)] public float lipsParted = 0f;
    [Tooltip("Resting lid widening (0-1), the Parkinsonian stare. Needs Eye_Wide shapes.")]
    [Range(0f, 1f)] public float stare = 0f;

    [Header("Spontaneous movement")]
    [Tooltip("Scales every spontaneous movement: sway, head glances, fidgets. Hypokinesia < 1.")]
    [Range(0f, 1.5f)] public float movementAmplitude = 1f;
    [Tooltip("Seconds a spontaneous movement takes to settle. Bradykinesia makes it longer.")]
    [Range(0.1f, 3f)] public float movementSmoothTime = 0.35f;
    [Tooltip("Head re-targets (toward the examiner or around the room) per minute.")]
    public float glancesPerMinute = 9f;
    [Tooltip("Share of glances that go to the examiner (main camera).")]
    [Range(0f, 1f)] public float lookAtExaminer = 0.6f;
    [Tooltip("Small hand and foot repositionings per minute, per limb.")]
    public float fidgetsPerMinute = 3f;
    public float breathsPerMinute = 14f;
    [Tooltip("Seated free (untracked) arm: peak shoulder flexion of its spontaneous repositionings, degrees " +
             "(abduction is 0.6x, elbow 1.6x). Scaled by movementAmplitude; the continuous sway is 0.2x.")]
    [Range(0f, 10f)] public float freeArmSwingDeg = 5f;
    [Tooltip("Free-arm repositionings per minute.")]
    public float freeArmMovesPerMinute = 4f;

    [Header("Posture")]
    [Tooltip("Stooped (flexed) posture, 0-1: thoracic kyphosis, rounded shoulders, forward head, flexed free arm.")]
    [Range(0f, 1f)] public float stoop = 0f;

    [Header("Affected side: arm")]
    [Tooltip("Resting tremor amplitude, degrees of pronation-supination, ZERO-TO-PEAK (pronation = tremor * sin(phase)). 0 = none.")]
    [Range(0f, 20f)] public float restTremorDeg = 0f;
    [Tooltip("Resting tremor frequency. Parkinsonian rest tremor is 4-6 Hz.")]
    [Range(3f, 7f)] public float restTremorHz = 4.8f;
    [Tooltip("Fraction of the time the rest tremor is present (MDS-UPDRS 3.18 constancy). It comes in episodes of a few seconds that fade in and out; 1 = continuous.")]
    [Range(0f, 1f)] public float tremorDutyCycle = 1f;
    [Tooltip("Tremor on the less affected hand, as a fraction of the affected hand's.")]
    [Range(0f, 1f)] public float tremorOtherSide = 0f;
    [Tooltip("Wrist flexion held by flexor tone (degrees).")]
    [Range(0f, 40f)] public float spasticWristFlexDeg = 0f;
    [Tooltip("Forearm pronation held by tone (degrees). Applied at the wrist: the tracked forearm follows the robot.")]
    [Range(0f, 30f)] public float spasticPronationDeg = 0f;
    [Tooltip("Extra elbow flexion. Only shown on the untracked arm; the tracked elbow follows the robot hinge.")]
    [Range(0f, 40f)] public float spasticElbowFlexDeg = 0f;
    [Tooltip("Finger flexion held by tone, from relaxed (0) to a fist (1).")]
    [Range(0f, 1f)] public float spasticFistCurl = 0f;
    [Tooltip("Share of spontaneous fidgets the affected limbs still make (spastic limbs move less).")]
    [Range(0f, 1f)] public float affectedFidget = 1f;

    [Header("MS extras (Spasticity condition only; gated by VirtualPatientBehaviour.msAtaxia / msIno)")]
    [Tooltip("Cerebellar ataxia of the free (contralateral) arm: intention tremor, dysmetria, decomposition. 0 = none, 1 = mild MS.")]
    [Range(0f, 1f)] public float ataxiaAmount = 0f;
    [Tooltip("Left internuclear ophthalmoplegia: slowed left-eye adduction on rightward gaze, dissociated nystagmus of the right eye. 0 = none, 1 = mild.")]
    [Range(0f, 1f)] public float inoAmount = 0f;

    [Header("Affected side: leg (only with VirtualPatientBehaviour.animateLegs)")]
    [Tooltip("Resting plantarflexion (equinus) of the affected foot, degrees.")]
    [Range(0f, 25f)] public float equinusDeg = 0f;
    [Tooltip("Resting inversion of the affected foot, degrees.")]
    [Range(0f, 20f)] public float inversionDeg = 0f;
    [Tooltip("Achilles reflex plantarflexion peak, degrees. ~7 = normal (2+), ~16 = brisk (3+).")]
    [Range(0f, 30f)] public float reflexDeg = 7f;
    [Tooltip("Seconds from tendon tap to peak plantarflexion. Brisk reflexes are quicker.")]
    [Range(0.03f, 0.2f)] public float reflexRiseTime = 0.08f;
    [Tooltip("Decaying after-beats following the reflex (spread / brisk).")]
    [Range(0, 4)] public int reflexAfterBeats = 0;
    [Tooltip("Clonus beats on held dorsiflexion: 0 = none, n = unsustained (n beats), -1 = sustained while held.")]
    public int clonusBeats = 0;
    [Tooltip("Clonus beat frequency. Ankle clonus is typically 5-7 Hz.")]
    [Range(3f, 9f)] public float clonusHz = 6f;
    [Tooltip("Clonus beat amplitude, degrees of plantarflexion.")]
    [Range(0f, 25f)] public float clonusDeg = 10f;

    public static PatientConditionProfile Healthy() => new PatientConditionProfile();

    /// <summary>MS, mild hemispasticity, authored at the reference grade MAS 2 (the base profile
    /// <see cref="PatientSeverityTable.Apply"/> starts from; its graded knobs are overwritten per
    /// grade): face and trunk normal; flexor tone in the arm, extensor (equinovarus) tone in the
    /// leg, brisk Achilles reflex, unsustained clonus. Also carries the MS extras: ataxic free arm
    /// and left INO (each gated by a VirtualPatientBehaviour toggle).</summary>
    public static PatientConditionProfile Spasticity() => new PatientConditionProfile
    {
        freeArmSwingDeg = 5f,
        freeArmMovesPerMinute = 4f,
        spasticWristFlexDeg = 3f,
        spasticPronationDeg = 2f,
        spasticElbowFlexDeg = 3f,
        spasticFistCurl = 0.1f,
        affectedFidget = 0.8f,
        equinusDeg = 3f,
        inversionDeg = 0f,
        reflexDeg = 16f,
        reflexRiseTime = 0.055f,
        reflexAfterBeats = 1,
        clonusBeats = 3,
        clonusHz = 6f,
        clonusDeg = 3f,
        ataxiaAmount = 1f,
        inoAmount = 1f,
    };

    /// <summary>Parkinsonian syndrome, authored at the reference grade UPDRS 2 (graded knobs are
    /// overwritten per grade by <see cref="PatientSeverityTable.Apply"/>): masked face with sparse
    /// blinking, slow and small spontaneous movement, stooped flexed posture, asymmetric 4-6 Hz
    /// pill-rolling rest tremor in episodes. Reflexes stay normal and there is no clonus.
    ///
    /// Clinical terms, per a clinical collaborator (meetings 11/16 and 11/30): this is cogwheel
    /// rigidity, i.e. rigidity with a superimposed tremor, so the hand shows the resting
    /// tremor (plain lead-pipe rigidity would have none). The cogwheel itself is felt as
    /// torque from the arm robot, not drawn on the avatar. Do NOT add a "catch and release"
    /// to the wrist: catch-and-release is a spasticity term (torque spikes, then drops as
    /// the examiner moves the joint). Opening/closing the other hand is a co-activation
    /// manoeuvre the examiner asks for to unmask mild rigidity, not a tremor.</summary>
    public static PatientConditionProfile Rigidity() => new PatientConditionProfile
    {
        blinksPerMinute = 8f,
        smilesPerMinute = 0.8f,
        smileAmplitude = 0.35f,
        lipsParted = 0f,
        stare = 0.2f,
        movementAmplitude = 0.55f,
        movementSmoothTime = 1f,
        glancesPerMinute = 6f,
        lookAtExaminer = 0.7f,
        fidgetsPerMinute = 1.5f,
        freeArmSwingDeg = 5f,          // x movementAmplitude = contralateral bradykinesia
        freeArmMovesPerMinute = 2f,
        stoop = 0.4f,
        restTremorDeg = 6f,
        restTremorHz = 4.8f,
        tremorDutyCycle = 0.45f,
        tremorOtherSide = 0.2f,
        affectedFidget = 0.7f,
    };

    /// <summary>Writes a blend of <paramref name="from"/> → <paramref name="to"/> into this
    /// profile. Only the continuous values blend; discrete ones are taken from <paramref name="to"/>.</summary>
    public void SetBlend(PatientConditionProfile from, PatientConditionProfile to, float t)
    {
        blinksPerMinute = to.blinksPerMinute;
        smilesPerMinute = to.smilesPerMinute;
        glancesPerMinute = to.glancesPerMinute;
        fidgetsPerMinute = to.fidgetsPerMinute;
        freeArmMovesPerMinute = to.freeArmMovesPerMinute;
        restTremorHz = to.restTremorHz;
        tremorDutyCycle = Mathf.Lerp(from.tremorDutyCycle, to.tremorDutyCycle, t);
        ataxiaAmount = Mathf.Lerp(from.ataxiaAmount, to.ataxiaAmount, t);
        inoAmount = Mathf.Lerp(from.inoAmount, to.inoAmount, t);
        reflexDeg = to.reflexDeg;
        reflexRiseTime = to.reflexRiseTime;
        reflexAfterBeats = to.reflexAfterBeats;
        clonusBeats = to.clonusBeats;
        clonusHz = to.clonusHz;
        clonusDeg = to.clonusDeg;

        smileAmplitude = Mathf.Lerp(from.smileAmplitude, to.smileAmplitude, t);
        lipsParted = Mathf.Lerp(from.lipsParted, to.lipsParted, t);
        stare = Mathf.Lerp(from.stare, to.stare, t);
        movementAmplitude = Mathf.Lerp(from.movementAmplitude, to.movementAmplitude, t);
        freeArmSwingDeg = Mathf.Lerp(from.freeArmSwingDeg, to.freeArmSwingDeg, t);
        movementSmoothTime = Mathf.Lerp(from.movementSmoothTime, to.movementSmoothTime, t);
        lookAtExaminer = Mathf.Lerp(from.lookAtExaminer, to.lookAtExaminer, t);
        breathsPerMinute = Mathf.Lerp(from.breathsPerMinute, to.breathsPerMinute, t);
        stoop = Mathf.Lerp(from.stoop, to.stoop, t);
        restTremorDeg = Mathf.Lerp(from.restTremorDeg, to.restTremorDeg, t);
        tremorOtherSide = Mathf.Lerp(from.tremorOtherSide, to.tremorOtherSide, t);
        spasticWristFlexDeg = Mathf.Lerp(from.spasticWristFlexDeg, to.spasticWristFlexDeg, t);
        spasticPronationDeg = Mathf.Lerp(from.spasticPronationDeg, to.spasticPronationDeg, t);
        spasticElbowFlexDeg = Mathf.Lerp(from.spasticElbowFlexDeg, to.spasticElbowFlexDeg, t);
        spasticFistCurl = Mathf.Lerp(from.spasticFistCurl, to.spasticFistCurl, t);
        affectedFidget = Mathf.Lerp(from.affectedFidget, to.affectedFidget, t);
        equinusDeg = Mathf.Lerp(from.equinusDeg, to.equinusDeg, t);
        inversionDeg = Mathf.Lerp(from.inversionDeg, to.inversionDeg, t);
    }

    public PatientConditionProfile Clone() => (PatientConditionProfile)MemberwiseClone();
}

/// <summary>
/// Per-grade values for the severity scale (research-severity.md): spasticity MAS 1-4 and
/// cogwheel rigidity (PD) UPDRS 1-3. <see cref="Apply"/> overwrites the graded knobs of a clone of the
/// condition's base profile; knobs not listed keep the base profile's value. Healthy ignores severity.
/// Arrays are indexed by (grade - 1).
/// </summary>
public static class PatientSeverityTable
{
    // Spasticity, MAS 1 / 2 / 3 / 4
    public static readonly float[] SpWristFlexDeg = { 0f, 3f, 12f, 22f };
    public static readonly float[] SpPronationDeg = { 0f, 2f, 8f, 15f };
    public static readonly float[] SpElbowFlexDeg = { 0f, 3f, 10f, 20f };
    public static readonly float[] SpFistCurl = { 0f, 0.1f, 0.3f, 0.55f };
    // Share of fidgets the spastic limb still makes. The research table lists involuntary activity
    // (0 / 0.05 / 0.15 / 0.30); this knob is a share of normal fidgets, so the grades run the other
    // way: MAS 1 shows no reduced movement.
    public static readonly float[] SpAffectedFidget = { 1f, 0.8f, 0.5f, 0.25f };
    public static readonly float[] SpEquinusDeg = { 0f, 3f, 6f, 12f };
    public static readonly float[] SpInversionDeg = { 0f, 0f, 3f, 8f };
    public static readonly float[] SpReflexDeg = { 10f, 16f, 16f, 20f };
    public static readonly int[] SpReflexAfterBeats = { 0, 1, 2, 3 };
    public static readonly int[] SpClonusBeats = { 0, 3, 5, -1 };
    public static readonly float[] SpClonusDeg = { 3f, 3f, 5f, 8f };
    public const float SpClonusHz = 6f;
    public static readonly float[] SpMovementAmplitude = { 1f, 1f, 0.9f, 0.8f };
    public static readonly float[] SpSmoothTime = { 0.35f, 0.35f, 0.40f, 0.45f };
    public static readonly float[] SpStoop = { 0f, 0f, 0f, 0.1f };
    public static readonly float[] SpFreeArmSwingDeg = { 5f, 5f, 4.5f, 4f };
    public static readonly float[] SpFreeArmMoves = { 4f, 4f, 3.5f, 3f };

    // Rigidity (cogwheel PD), UPDRS 1 / 2 / 3
    public static readonly float[] PdBlinks = { 11f, 8f, 5f };
    public static readonly float[] PdSmiles = { 1.5f, 0.8f, 0.4f };
    public static readonly float[] PdSmileAmplitude = { 0.6f, 0.35f, 0.2f };
    public static readonly float[] PdLipsParted = { 0f, 0f, 0.30f };
    public static readonly float[] PdStare = { 0.1f, 0.2f, 0.35f };
    public static readonly float[] PdMovementAmplitude = { 0.8f, 0.55f, 0.35f };
    public static readonly float[] PdSmoothTime = { 0.6f, 1f, 1.5f };
    public static readonly float[] PdGlances = { 7.5f, 6f, 4.5f };       // 5/4/3 per min scaled to the 9/min healthy baseline
    public static readonly float[] PdFidgets = { 2f, 1.5f, 0.8f };
    public static readonly float[] PdLookAtExaminer = { 0.65f, 0.7f, 0.75f };
    public static readonly float[] PdStoop = { 0.15f, 0.40f, 0.70f };
    public static readonly float[] PdTremorDeg = { 2.5f, 6f, 16f };      // zero-to-peak
    public static readonly float[] PdTremorHz = { 5.0f, 4.8f, 4.8f };
    public static readonly float[] PdTremorDuty = { 0.25f, 0.45f, 0.70f };
    public static readonly float[] PdTremorOtherSide = { 0f, 0.2f, 0.5f };
    public static readonly float[] PdAffectedFidget = { 0.8f, 0.7f, 0.6f };  // share kept (see SpAffectedFidget)
    public static readonly float[] PdFreeArmMoves = { 3f, 2f, 1.2f };

    /// <summary>Writes the graded knobs for <paramref name="level"/> into <paramref name="p"/> and returns it.</summary>
    public static PatientConditionProfile Apply(PatientConditionProfile p, PatientCondition c, int level)
    {
        int g = PatientSeverity.Clamp(c, level) - 1;
        switch (c)
        {
            case PatientCondition.Spasticity:
                p.spasticWristFlexDeg = SpWristFlexDeg[g];
                p.spasticPronationDeg = SpPronationDeg[g];
                p.spasticElbowFlexDeg = SpElbowFlexDeg[g];
                p.spasticFistCurl = SpFistCurl[g];
                p.affectedFidget = SpAffectedFidget[g];
                p.equinusDeg = SpEquinusDeg[g];
                p.inversionDeg = SpInversionDeg[g];
                p.reflexDeg = SpReflexDeg[g];
                p.reflexAfterBeats = SpReflexAfterBeats[g];
                p.clonusBeats = SpClonusBeats[g];
                p.clonusHz = SpClonusHz;
                p.clonusDeg = SpClonusDeg[g];
                p.movementAmplitude = SpMovementAmplitude[g];
                p.movementSmoothTime = SpSmoothTime[g];
                p.stoop = SpStoop[g];
                p.freeArmSwingDeg = SpFreeArmSwingDeg[g];
                p.freeArmMovesPerMinute = SpFreeArmMoves[g];
                break;
            case PatientCondition.Rigidity:
                p.blinksPerMinute = PdBlinks[g];
                p.smilesPerMinute = PdSmiles[g];
                p.smileAmplitude = PdSmileAmplitude[g];
                p.lipsParted = PdLipsParted[g];
                p.stare = PdStare[g];
                p.movementAmplitude = PdMovementAmplitude[g];
                p.movementSmoothTime = PdSmoothTime[g];
                p.glancesPerMinute = PdGlances[g];
                p.fidgetsPerMinute = PdFidgets[g];
                p.lookAtExaminer = PdLookAtExaminer[g];
                p.stoop = PdStoop[g];
                p.restTremorDeg = PdTremorDeg[g];
                p.restTremorHz = PdTremorHz[g];
                p.tremorDutyCycle = PdTremorDuty[g];
                p.tremorOtherSide = PdTremorOtherSide[g];
                p.affectedFidget = PdAffectedFidget[g];
                p.freeArmMovesPerMinute = PdFreeArmMoves[g];
                break;
        }
        return p;
    }
}

/// <summary>
/// Left internuclear ophthalmoplegia (MLF lesion), mild. On rightward gaze the left eye (adducting)
/// moves slower and falls a little short; the right (abducting) eye shows a short burst of dissociated
/// nystagmus after each large saccade. Leftward gaze, small glances and convergence are normal.
/// Yaw is positive toward the patient's right. Pure math so it can be unit-checked.
/// </summary>
public static class PatientIno
{
    public const float OnsetDeg = 8f, FullDeg = 20f;
    /// <summary>Adducting-eye peak velocity as a fraction of the abducting eye's, at full eccentricity.</summary>
    public const float AdductionSpeed = 0.65f;
    /// <summary>Static adduction shortfall at full eccentricity, degrees.</summary>
    public const float AdductionDeficitDeg = 3f;
    public const float NystagmusHz = 2.5f;
    /// <summary>Delay after saccade onset before the nystagmus beats start, seconds.</summary>
    public const float NystagmusDelay = 0.15f;

    /// <summary>0 below 8 deg of rightward target eccentricity (and for any leftward target), 1 from 20 deg.</summary>
    public static float Eccentricity(float targetYawDeg) =>
        targetYawDeg <= OnsetDeg ? 0f : Mathf.SmoothStep(0f, 1f, Mathf.Clamp01((targetYawDeg - OnsetDeg) / (FullDeg - OnsetDeg)));

    /// <summary>Where the left eye is headed: the shared target, short by the adduction deficit.</summary>
    public static float LeftEyeTarget(float targetYawDeg, float amount) =>
        targetYawDeg - AdductionDeficitDeg * Eccentricity(targetYawDeg) * amount;

    /// <summary>SmoothDamp time of the left eye: the base time stretched by the velocity ratio.</summary>
    public static float LeftEyeSmoothTime(float baseTime, float targetYawDeg, float amount) =>
        baseTime / Mathf.Lerp(1f, AdductionSpeed, Eccentricity(targetYawDeg) * amount);

    /// <summary>Right-eye yaw offset, degrees: a sawtooth, slow drift back toward centre then a fast
    /// phase toward the gaze, <paramref name="beats"/> beats starting <see cref="NystagmusDelay"/> after the
    /// saccade, fast-phase size dying away linearly. 0 outside the burst.</summary>
    public static float NystagmusOffset(float secondsSinceSaccade, int beats, float fastPhaseDeg)
    {
        float s = secondsSinceSaccade - NystagmusDelay;
        if (s < 0f || beats <= 0) return 0f;
        float n = s * NystagmusHz;
        if (n >= beats) return 0f;
        float decay = 1f - n / beats;
        return fastPhaseDeg * decay * (0.5f - (n - Mathf.Floor(n)));
    }
}
