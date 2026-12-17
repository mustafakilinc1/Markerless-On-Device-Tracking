#if UNITY_EDITOR
using System;
using System.Reflection;
using UnityEngine;

/// <summary>
/// Editor-only stand-ins for the two things a capture session needs that the Editor does
/// not have, so the real-capture flow (BLE tracking, BLE calibration, FK preview, Confirm
/// Alignment, Capture) can be rehearsed in Play mode with every other component unmodified.
///
/// - BLE: sends A5 5A + float32 packets into HM10BluetoothManager.OnDataReceived — the
///   method the Android bridge calls — so parsing, calibration and the hinge drive run
///   the production path. The raw angle sweeps between two stops like a hand sweep.
/// - Camera: CameraFrameProvider's Editor simulation feeds a checkerboard. This renders the
///   scene from the pose and intrinsics of the frame the provider just emitted and copies
///   it into that placeholder, so the frames contain the rendered splat arm (the camera is
///   tagged MainCamera: GaussianSplatRenderer skips untagged game cameras that render to a
///   texture) plus avatar and FK markers. The detector therefore runs on the same kind of
///   image it was trained on, which makes vision tracking testable. Pose is one frame behind.
/// - BLE readiness: the Editor's HM10 manager never reaches Ready (no Java bridge), which
///   gates vision calibration; it is forced to Ready while packets are being sent.
/// - It also flips the two Editor-only switches a rehearsal needs: the camera provider's
///   simulation on (the Virtual Patient scene ships it off) and the telemetry controller's
///   simulated hinge off (on device it is forced off), so the splat follows the BLE path.
///
/// Usage: enter Play mode, add this component to any GameObject (not saved in any scene),
/// then use the CalibrationCanvas buttons exactly as on the headset. Captures land in
/// Application.persistentDataPath/real_captures_full. Never compiled into a player.
/// </summary>
public class EditorCaptureRehearsal : MonoBehaviour
{
    [Header("Simulated BLE")]
    public bool sendBle = true;
    [Tooltip("Raw sensor angle range of the sweep (the real sensor reports about +14..+140).")]
    public float rawMin = 14f, rawMax = 140f;
    [Tooltip("Seconds for one stop-to-stop-and-back sweep. 0 holds rawHold.")]
    public float sweepPeriod = 20f;
    public float rawHold = 14f;
    public float packetHz = 20f;

    [Header("Rendered camera frames")]
    public bool renderFrames = true;
    [Tooltip("Photograph the arm at the BLE ground-truth angle, as a real camera sees the real " +
             "arm. The on-screen splat follows the FUSED angle, which in vision/calibration " +
             "routing is partly the network's own output; rendering that closes a feedback loop " +
             "(measured: +50-60 deg mid-range errors during a calibration fit).")]
    public bool renderTruthArm = true;
    [Tooltip("Aim the simulated camera at the arm (the Editor's OVR head pose is identity, so " +
             "without this the camera looks straight ahead from a fixed point).")]
    public bool aimAtArm = true;
    [Tooltip("Camera distance from the elbow, metres.")]
    public float viewDistance = 0.9f;
    [Tooltip("View direction mix in the arm's frame: x along the hinge axis (side view), y up.")]
    public Vector2 viewMix = new Vector2(0.8f, 0.45f);

    public float CurrentRaw { get; private set; }
    public int PacketsSent { get; private set; }
    public int FramesRendered { get; private set; }

    private float _nextPacket;
    private float _t0;
    private CameraFrameProvider _provider;
    private Texture2D _placeholder;
    private Camera _cam;
    private RenderTexture _rt;
    private bool _hasPose;
    private Matrix4x4 _pose;
    private CameraIntrinsics _intr;

    private void Start()
    {
        _t0 = Time.time;
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        _provider = FindFirstObjectByType<CameraFrameProvider>(FindObjectsInactive.Include);
        if (_provider != null)
        {
            _provider.OnNewFrame += OnFrame;
            typeof(CameraFrameProvider).GetField("simulateInEditor", flags)?.SetValue(_provider, true);
            if (!(bool)(typeof(CameraFrameProvider).GetField("_initialized", flags)?.GetValue(_provider) ?? true))
                typeof(CameraFrameProvider).GetMethod("InitializeEditorSimulation", flags)?.Invoke(_provider, null);
        }
        var telemetry = TelemetrySplatAvatarController.Active;
        if (telemetry != null)
            typeof(TelemetrySplatAvatarController).GetField("simulateInEditor", flags)?.SetValue(telemetry, false);
    }

    private void OnDestroy()
    {
        if (_provider != null) { _provider.OnNewFrame -= OnFrame; _provider.EditorCameraToWorldOverride = null; }
        if (_rt != null) { _rt.Release(); Destroy(_rt); }
        if (_cam != null) Destroy(_cam.gameObject);
    }

    private void OnFrame(CameraFrameData frame)
    {
        _pose = frame.CameraToWorld;
        _intr = frame.Intrinsics;
        _hasPose = true;
    }

    private void Update()
    {
        if (sendBle && HM10BluetoothManager.Instance != null && Time.time >= _nextPacket)
        {
            _nextPacket = Time.time + 1f / Mathf.Max(1f, packetHz);
            float raw = rawHold;
            if (sweepPeriod > 0f)
            {
                float phase = (Time.time - _t0) / sweepPeriod * 2f * Mathf.PI;
                raw = Mathf.Lerp(rawMin, rawMax, 0.5f - 0.5f * Mathf.Cos(phase));
            }
            CurrentRaw = raw;
            byte[] f = BitConverter.GetBytes(raw);
            string hex = $"A55A{f[0]:X2}{f[1]:X2}{f[2]:X2}{f[3]:X2}";
            HM10BluetoothManager.Instance.SendMessage("OnDataReceived", hex);
            PacketsSent++;
            if (HM10BluetoothManager.Instance.ConnectionState != BLEConnectionState.Ready)
                typeof(HM10BluetoothManager)
                    .GetField("<ConnectionState>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)
                    ?.SetValue(HM10BluetoothManager.Instance, BLEConnectionState.Ready);
        }

        if (aimAtArm && _provider != null) AimCamera();
        if (renderFrames && _hasPose && _provider != null) RenderIntoPlaceholder();
    }

    private void AimCamera()
    {
        var telemetry = TelemetrySplatAvatarController.Active;
        Transform hinge = telemetry != null ? telemetry.splatHingeTransform : null;
        if (hinge == null) return;
        Transform baseT = hinge.parent != null ? hinge.parent : hinge;
        Vector3 target = hinge.position - baseT.up * 0.12f;
        // Leg: frame the foot (ankle–toe midpoint), like the leg_v001 generator's camera target.
        LimbRig rig = LimbRigManager.ActiveRigOrNull;
        if (rig != null && rig.limb == Limb.Leg)
            target = Vector3.Lerp(hinge.position, hinge.TransformPoint(rig.distalLandmarkLocal), 0.5f);
        Vector3 side = -hinge.parent.right;                 // the tracked arm's open side
        Vector3 offset = (side * viewMix.x + Vector3.up * viewMix.y).normalized * viewDistance;
        Vector3 pos = target + offset;
        _provider.EditorCameraToWorldOverride =
            Matrix4x4.TRS(pos, Quaternion.LookRotation(target - pos, Vector3.up), Vector3.one);
    }

    /// <summary>Hinge local rotation for the current BLE reading, composed exactly like
    /// TelemetrySplatAvatarController.ApplyJointRotation (calibrated zero x joint rotation).</summary>
    private bool TryTruthHingeRotation(out Transform hinge, out Quaternion rotation)
    {
        hinge = null; rotation = Quaternion.identity;
        var telemetry = TelemetrySplatAvatarController.Active;
        if (telemetry == null || telemetry.splatHingeTransform == null || !telemetry.HasFreshBleData) return false;
        BleMappingParams mapping = telemetry.CurrentBleMapping;
        BleAngleMapping.ToModelSpace(telemetry.RawSensorAngle, in mapping, out _, out float angle);
        var initField = typeof(TelemetrySplatAvatarController).GetField("_initialLocalRot",
            BindingFlags.Instance | BindingFlags.NonPublic);
        Vector3 init = initField != null ? (Vector3)initField.GetValue(telemetry) : Vector3.zero;
        hinge = telemetry.splatHingeTransform;
        rotation = Quaternion.Euler(init + telemetry.RotationOffset) * Quaternion.AngleAxis(angle, Vector3.right);
        return true;
    }

    private void RenderIntoPlaceholder()
    {
        if (_placeholder == null)
        {
            var field = typeof(CameraFrameProvider).GetField("_editorPlaceholder",
                BindingFlags.Instance | BindingFlags.NonPublic);
            _placeholder = field?.GetValue(_provider) as Texture2D;
            if (_placeholder == null) return;
        }
        int w = _placeholder.width, h = _placeholder.height;
        if (_cam == null)
        {
            var go = new GameObject("EditorCaptureRehearsal Camera") { hideFlags = HideFlags.HideAndDontSave };
            _cam = go.AddComponent<Camera>();
            _cam.enabled = false;            // disabled: Camera.main never resolves to it
            go.tag = "MainCamera";           // required for GaussianSplatRenderer to draw into it
            // Splats only: the avatar, FK preview markers, anchor dots and UI are virtual
            // overlays a passthrough camera never sees. Drawing them into the frame put the
            // preview markers on top of the arm and wrecked detection (gates all failed).
            _cam.cullingMask = 0;
            _cam.stereoTargetEye = StereoTargetEyeMask.None;
            _rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32);
            _cam.targetTexture = _rt;
        }

        // Pinhole matching the frame: centred principal point, vertical FOV from fy.
        _cam.transform.SetPositionAndRotation(_pose.GetPosition(), _pose.rotation);
        _cam.fieldOfView = 2f * Mathf.Atan(_intr.height * 0.5f / _intr.fy) * Mathf.Rad2Deg;
        _cam.aspect = (float)w / h;
        _cam.nearClipPlane = 0.05f;
        Transform hinge = null;
        Quaternion displayed = Quaternion.identity;
        if (renderTruthArm && TryTruthHingeRotation(out hinge, out Quaternion truth))
        {
            displayed = hinge.localRotation;
            hinge.localRotation = truth;
        }
        _cam.Render();
        if (hinge != null) hinge.localRotation = displayed;

        var prev = RenderTexture.active;
        RenderTexture.active = _rt;
        _placeholder.ReadPixels(new Rect(0, 0, w, h), 0, 0, false);
        _placeholder.Apply(false);
        RenderTexture.active = prev;
        FramesRendered++;
    }
}
#endif
