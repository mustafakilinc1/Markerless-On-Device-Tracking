using UnityEngine;

/// <summary>
/// Controls manual position, rotation, and scale offsets for the GaussianSplatArm (base arm splat).
/// Implements ISplatOffsetController to cooperate with SplatOffsetCalibrationUIManager.
/// Also implements IScalableSplatOffsetController so the UI can expose a scale slider.
/// Scaling the arm scales its entire hierarchy (Forearm, keypoint anchors, ...) so relative
/// proportions and keypoint placement follow the arm.
/// </summary>
public class SplatArmOffsetController : MonoBehaviour, ISplatOffsetController, IScalableSplatOffsetController
{
    [Header("Offsets")]
    public Vector3 positionOffset;
    public Vector3 rotationOffset;

    [Tooltip("Additive scale offset for the arm and everything parented under it. 0 = original size, e.g. 0.5 = 150% size, -0.5 = 50% size.")]
    public float scaleOffset;

    private Vector3 _initialLocalPos;
    private Vector3 _initialLocalRot;
    private Vector3 _initialLocalScale;

    [Tooltip("Namespaces the saved PlayerPrefs offsets. Offsets are expressed in this " +
             "transform's authored frame, so they are only meaningful for the splat asset and " +
             "hierarchy they were saved against. Change it when the arm geometry changes so a " +
             "headset's old calibration is not silently applied to the new arm. Empty = the " +
             "original unversioned keys.")]
    [SerializeField] private string calibrationProfile = "";

    // Keys for PlayerPrefs
    private string PrefsRoot => string.IsNullOrEmpty(calibrationProfile)
        ? "MRTrainer.SplatArm." : $"MRTrainer.SplatArm.{calibrationProfile}.";
    private string PrefsPosX => PrefsRoot + "PosX";
    private string PrefsPosY => PrefsRoot + "PosY";
    private string PrefsPosZ => PrefsRoot + "PosZ";
    private string PrefsRotX => PrefsRoot + "RotX";
    private string PrefsRotY => PrefsRoot + "RotY";
    private string PrefsRotZ => PrefsRoot + "RotZ";
    private string PrefsScale => PrefsRoot + "Scale";
    private string PrefsSaved => PrefsRoot + "Saved";

    public Vector3 PositionOffset
    {
        get => positionOffset;
        set
        {
            positionOffset = value;
            ApplyOffset();
        }
    }

    public Vector3 RotationOffset
    {
        get => rotationOffset;
        set
        {
            rotationOffset = value;
            ApplyOffset();
        }
    }

    public float ScaleOffset
    {
        get => scaleOffset;
        set
        {
            scaleOffset = value;
            ApplyOffset();
        }
    }

    // ── Clean (pre-offset) local frame ──────────────────────────
    // Display calibration offsets belong to the AVATAR, not to the physical arm.
    // KalmanPoseFusion composes the RobotBase→geometry hierarchy to build the
    // PHYSICAL base pose that HingeAngleEstimator.SetBasePose is contracted to
    // receive "without avatar display calibration offsets" — but this component
    // writes those offsets into that very Transform. Expose the untouched frame so
    // the composition can subtract our contribution instead of inheriting it.
    private bool _cleanFrameCaptured;

    /// <summary>True once Start() has captured the pre-offset local frame.</summary>
    public bool HasCleanFrame => _cleanFrameCaptured;

    /// <summary>This transform's local TRS with display offsets removed.</summary>
    public Matrix4x4 CleanLocalMatrix => _cleanFrameCaptured
        ? Matrix4x4.TRS(_initialLocalPos, Quaternion.Euler(_initialLocalRot), _initialLocalScale)
        : Matrix4x4.TRS(transform.localPosition, transform.localRotation, transform.localScale);

    /// <summary>This transform's local scale with the display scale offset removed.</summary>
    public Vector3 CleanLocalScale =>
        _cleanFrameCaptured ? _initialLocalScale : transform.localScale;

    private void Start()
    {
        // 1. Capture the 'clean' prefab state as the base reference
        _initialLocalPos = transform.localPosition;
        _initialLocalRot = transform.localEulerAngles;
        _initialLocalScale = transform.localScale;
        _cleanFrameCaptured = true;

        // 2. Load previous calibration if it exists
        LoadCalibration();

        // 3. Apply the offsets
        ApplyOffset();

        // Log unconditionally. LoadCalibration() returns early when nothing was ever
        // saved, so an absent log was indistinguishable from zero offsets — the exact
        // ambiguity that kept a contaminated base pose invisible in device logs.
        Debug.Log($"[SplatArmOffset] Start: offsets pos={positionOffset} rot={rotationOffset} " +
            $"scale={scaleOffset} (saved={PlayerPrefs.GetInt(PrefsSaved, 0) == 1}) | " +
            $"cleanLocalScale={_initialLocalScale} localScale={transform.localScale} " +
            $"lossyScale={transform.lossyScale}");
    }

    public void ApplyOffset()
    {
        transform.localPosition = _initialLocalPos + positionOffset;
        transform.localRotation = Quaternion.Euler(_initialLocalRot + rotationOffset);

        // Scaling this transform propagates down the hierarchy, so the Forearm and any
        // keypoint anchors parented under the arm scale (and move) along with it.
        transform.localScale = _initialLocalScale * (1f + scaleOffset);
    }

    public void SaveCalibration()
    {
        PlayerPrefs.SetFloat(PrefsPosX, positionOffset.x);
        PlayerPrefs.SetFloat(PrefsPosY, positionOffset.y);
        PlayerPrefs.SetFloat(PrefsPosZ, positionOffset.z);
        PlayerPrefs.SetFloat(PrefsRotX, rotationOffset.x);
        PlayerPrefs.SetFloat(PrefsRotY, rotationOffset.y);
        PlayerPrefs.SetFloat(PrefsRotZ, rotationOffset.z);
        PlayerPrefs.SetFloat(PrefsScale, scaleOffset);
        PlayerPrefs.SetInt(PrefsSaved, 1);
        PlayerPrefs.Save();
        Debug.Log($"[SplatArmOffset] Saved offsets: pos={positionOffset}, rot={rotationOffset}, scale={scaleOffset}");
        LimbCalibrationStore.Save(OwnLimb, "SplatArmOffset save");
    }

    /// <summary>Which limb this base belongs to (LimbRig on the same object; no LimbRig = the arm).</summary>
    private Limb OwnLimb
    {
        get { var rig = GetComponent<LimbRig>(); return rig != null ? rig.limb : Limb.Arm; }
    }

    private void LoadCalibration()
    {
        if (PlayerPrefs.GetInt(PrefsSaved, 0) != 1)
        {
            // Nothing saved on this device: fall back to the pulled file / baked JSON.
            var d = LimbCalibrationStore.Load(OwnLimb);
            if (d != null && d.hasBaseOffsets)
            {
                positionOffset = d.basePosOffset;
                rotationOffset = d.baseRotOffset;
                // The metres-per-unit scale is the physical truth; the additive offset is only valid against
                // the scene's authored scale (0.1607 vs 0.139 differ between scenes), so derive it from that.
                scaleOffset = d.scale > 1e-4f && _initialLocalScale.y > 1e-5f
                    ? d.scale / _initialLocalScale.y - 1f : d.baseScaleOffset;
                Debug.Log($"[SplatArmOffset] Applied {d.source} calibration: pos={positionOffset} rot={rotationOffset} scale={scaleOffset:F3} (-> {d.scale:F4} m/unit)");
            }
            return;
        }

        positionOffset = new Vector3(
            PlayerPrefs.GetFloat(PrefsPosX, 0f),
            PlayerPrefs.GetFloat(PrefsPosY, 0f),
            PlayerPrefs.GetFloat(PrefsPosZ, 0f));

        rotationOffset = new Vector3(
            PlayerPrefs.GetFloat(PrefsRotX, 0f),
            PlayerPrefs.GetFloat(PrefsRotY, 0f),
            PlayerPrefs.GetFloat(PrefsRotZ, 0f));

        scaleOffset = PlayerPrefs.GetFloat(PrefsScale, 0f);
    }

    public void ResetOffsets()
    {
        positionOffset = Vector3.zero;
        rotationOffset = Vector3.zero;
        scaleOffset = 0f;
        ApplyOffset();
        ClearSavedOffsets();
    }

    private void ClearSavedOffsets()
    {
        PlayerPrefs.DeleteKey(PrefsPosX);
        PlayerPrefs.DeleteKey(PrefsPosY);
        PlayerPrefs.DeleteKey(PrefsPosZ);
        PlayerPrefs.DeleteKey(PrefsRotX);
        PlayerPrefs.DeleteKey(PrefsRotY);
        PlayerPrefs.DeleteKey(PrefsRotZ);
        PlayerPrefs.DeleteKey(PrefsScale);
        PlayerPrefs.DeleteKey(PrefsSaved);
        PlayerPrefs.Save();
    }
}
