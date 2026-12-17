using UnityEngine;
using UnityEngine.XR;

namespace Tracking
{
    /// <summary>
    /// Runtime-settable Quest rendering/performance knobs, so they can be swept on the headset
    /// (experiment bridge: "QuestPerformanceSettings.member") without a rebuild per setting.
    ///
    /// Why it exists (2026-12-03): with vision tracking on, the app ran at 61–66 of 72 fps while
    /// the renderer's own GPU frame was only ~10–13 ms. Each Sentis inference (~30–37 ms of GPU)
    /// competes with eye rendering, and OVRManager's dynamic resolution (Quest 3 max 1.6x in the
    /// scenes) grows the eye buffers into any spare GPU time, leaving none for the model.
    ///
    /// Defaults: render scale FIXED at 1.0 (dynamic resolution off). Measured 2026-12-03 with
    /// qinfer + direct camera: dynamic resolution rendered at ~1.23x native (eye scale 1.6 x
    /// viewport 0.77), ~11 ms of the 13.9 ms frame, so every 12.5 ms inference missed a frame
    /// (65–68 fps). Fixed 1.0: ~8.7 ms eye rendering, 71–72 fps at 11–19 detections/s.
    /// Everything else defaults to "Unchanged". Changes are applied on the next Update and
    /// logged as [QuestPerf].
    /// </summary>
    [DefaultExecutionOrder(-500)]
    public sealed class QuestPerformanceSettings : MonoBehaviour
    {
        public enum PerfLevel { Unchanged = -1, PowerSavings = 0, SustainedLow = 1, SustainedHigh = 2, Boost = 3 }
        public enum ResolutionMode { Unchanged = 0, Dynamic = 1, Fixed = 2 }
        public enum Foveation { Unchanged = -1, Off = 0, Low = 1, Medium = 2, High = 3, HighTop = 4 }

        [Tooltip("CPU clock hint for the OS (OVRManager.suggestedCpuPerfLevel).")]
        public PerfLevel cpuLevel = PerfLevel.Unchanged;
        [Tooltip("GPU clock hint for the OS (OVRManager.suggestedGpuPerfLevel).")]
        public PerfLevel gpuLevel = PerfLevel.Unchanged;

        [Tooltip("Dynamic = OVRManager dynamic resolution on; Fixed = off, eye buffers at fixedResolutionScale.")]
        public ResolutionMode resolutionMode = ResolutionMode.Fixed;
        [Tooltip("Eye-texture scale used in Fixed mode (XRSettings.eyeTextureResolutionScale).")]
        [Range(0.5f, 1.6f)] public float fixedResolutionScale = 1.0f;

        [Tooltip("Fixed foveated rendering level (OVRManager.foveatedRenderingLevel).")]
        public Foveation foveation = Foveation.Unchanged;
        [Tooltip("Let the runtime raise foveation under GPU load (applies when foveation is set).")]
        public bool dynamicFoveation;

        [Tooltip("Seconds between [QuestPerf] status lines in the device log (0 = off).")]
        public float statusLogIntervalSec = 5f;

        private PerfLevel _cpuApplied = PerfLevel.Unchanged, _gpuApplied = PerfLevel.Unchanged;
        private ResolutionMode _resApplied = ResolutionMode.Unchanged;
        private float _scaleApplied = -1f;
        private Foveation _fovApplied = Foveation.Unchanged;
        private bool _dynFovApplied;
        private float _nextStatusLog;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void AutoCreate()
        {
            if (FindFirstObjectByType<QuestPerformanceSettings>() != null) return;
            if (FindFirstObjectByType<OVRManager>() == null) return;
            var go = new GameObject("QuestPerformanceSettings");
            DontDestroyOnLoad(go);
            go.AddComponent<QuestPerformanceSettings>();
        }

        private void Update()
        {
            if (cpuLevel != _cpuApplied)
            {
                if (cpuLevel != PerfLevel.Unchanged)
                    OVRManager.suggestedCpuPerfLevel = (OVRManager.ProcessorPerformanceLevel)(int)cpuLevel;
                _cpuApplied = cpuLevel;
                Log("cpu level");
            }
            if (gpuLevel != _gpuApplied)
            {
                if (gpuLevel != PerfLevel.Unchanged)
                    OVRManager.suggestedGpuPerfLevel = (OVRManager.ProcessorPerformanceLevel)(int)gpuLevel;
                _gpuApplied = gpuLevel;
                Log("gpu level");
            }

            float scale = Mathf.Clamp(fixedResolutionScale, 0.5f, 1.6f);
            if (resolutionMode != _resApplied
                || (resolutionMode == ResolutionMode.Fixed && !Mathf.Approximately(scale, _scaleApplied)))
            {
                ApplyResolution(scale);
                _resApplied = resolutionMode;
                _scaleApplied = scale;
                Log("resolution");
            }

            if (foveation != _fovApplied || dynamicFoveation != _dynFovApplied)
            {
                if (foveation != Foveation.Unchanged)
                {
                    OVRManager.foveatedRenderingLevel = (OVRManager.FoveatedRenderingLevel)(int)foveation;
                    OVRManager.useDynamicFoveatedRendering = dynamicFoveation;
                }
                _fovApplied = foveation;
                _dynFovApplied = dynamicFoveation;
                Log("foveation");
            }

            if (statusLogIntervalSec > 0f && Time.realtimeSinceStartup >= _nextStatusLog)
            {
                _nextStatusLog = Time.realtimeSinceStartup + statusLogIntervalSec;
                Log("status");
            }
        }

        private void ApplyResolution(float scale)
        {
            OVRManager manager = OVRManager.instance;
            switch (resolutionMode)
            {
                case ResolutionMode.Dynamic:
                    if (manager != null) manager.enableDynamicResolution = true;
                    break;
                case ResolutionMode.Fixed:
                    if (manager != null) manager.enableDynamicResolution = false;
                    XRSettings.eyeTextureResolutionScale = scale;
                    XRSettings.renderViewportScale = 1f;
                    ScalableBufferManager.ResizeBuffers(1f, 1f);
                    if (UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline
                        is UnityEngine.Rendering.Universal.UniversalRenderPipelineAsset urp)
                        urp.renderScale = scale;
                    break;
            }
        }

        private void Log(string reason)
        {
            OVRManager manager = OVRManager.instance;
            Debug.Log($"[QuestPerf] {reason}: cpu={cpuLevel} gpu={gpuLevel} res={resolutionMode} " +
                      $"dynres={(manager != null && manager.enableDynamicResolution)} " +
                      $"eyeScale={XRSettings.eyeTextureResolutionScale:F2} viewport={XRSettings.renderViewportScale:F2} " +
                      $"eyeTex={XRSettings.eyeTextureWidth}x{XRSettings.eyeTextureHeight} " +
                      $"fov={OVRManager.foveatedRenderingLevel}{(OVRManager.useDynamicFoveatedRendering ? "+dyn" : "")} " +
                      $"fovSupported={OVRManager.fixedFoveatedRenderingSupported}");
        }
    }
}
