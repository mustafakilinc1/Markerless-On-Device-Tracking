// SPDX-License-Identifier: MIT
#if GS_ENABLE_URP

#if !UNITY_6000_0_OR_NEWER
#error Unity Gaussian Splatting URP support only works in Unity 6 or later
#endif

using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.XR;

namespace GaussianSplatting.Runtime
{
    // ReSharper disable once InconsistentNaming
    class GaussianSplatURPFeature : ScriptableRendererFeature
    {
        class GSRenderPass : ScriptableRenderPass
        {
            const string GaussianSplatRTName = "_GaussianSplatRT";

            // Format of the splat accumulation buffer. Front-to-back "under" blending drives
            // dst.a toward 1, and at fp16 the (1 - dst.a) factor stops resolving once dst.a is
            // within ~2^-12 of 1 -- so the farthest splats silently stop contributing. Exposed
            // here so the precision can be A/B'd against the CPU reference renderer.
            internal static GraphicsFormat s_AccumFormat = GraphicsFormat.R16G16B16A16_SFloat;

            const string ProfilerTag = "GaussianSplatRenderGraph";
            static readonly ProfilingSampler s_profilingSampler = new(ProfilerTag);
            static readonly int s_gaussianSplatRT = Shader.PropertyToID(GaussianSplatRTName);

            internal Matrix4x4 m_PrevMatrixMV = Matrix4x4.identity;

            // One-shot so the multi-pass diagnostic below doesn't spam every frame.
            static bool s_WarnedMultiPass;

            class PassData
            {
                internal UniversalCameraData CameraData;
                internal TextureHandle SourceTexture;
                internal TextureHandle SourceDepth;
                internal TextureHandle GaussianSplatRT;       // mono path
                internal TextureHandle GaussianSplatRTEye0;   // stereo path: left eye
                internal TextureHandle GaussianSplatRTEye1;   // stereo path: right eye
                internal TextureHandle DepthCopy;
                internal Matrix4x4 PrevMatrixMV;
                internal int RTWidth;
                internal int RTHeight;
                internal int NumEyes;
                internal bool IsStereo;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                using var builder = renderGraph.AddUnsafePass(ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();

                RenderTextureDescriptor rtDesc = cameraData.cameraTargetDescriptor;
                rtDesc.depthBufferBits = 0;
                rtDesc.msaaSamples = 1;
                rtDesc.graphicsFormat = s_AccumFormat;
                // Force flat 2D: the camera descriptor may inherit Tex2DArray from SPI stereo,
                // but our intermediate per-eye RTs are independent single-plane textures.
                rtDesc.dimension = TextureDimension.Tex2D;
                rtDesc.volumeDepth = 1;
                // Clamp to XR eye texture size so each per-eye RT is the native headset resolution
                // and _ScreenParams auto-resolves correctly without manual overrides.
                if (XRSettings.eyeTextureWidth > 0)
                {
                    rtDesc.width  = (int)XRSettings.eyeTextureWidth;
                    rtDesc.height = (int)XRSettings.eyeTextureHeight;
                }

                bool isStereo = cameraData.camera.stereoEnabled;
                int numEyes = isStereo ? 2 : 1;

                // The stereo path below composites BOTH eyes in a single pass invocation, writing
                // each into its own slice of the single-pass-instanced Tex2DArray camera target.
                // Under multi-pass XR the pipeline instead runs once per eye against a plain 2D
                // target, so that loop renders both eyes on top of each other in the same slice --
                // a horizontally offset double image, worst on transparent surfaces where the
                // composite alpha-blends twice. Fail loudly rather than misrender silently:
                // set Project Settings > XR Plug-in Management > OpenXR > Render Mode to
                // "Single Pass Instanced" for this build target.
                if (isStereo && !s_WarnedMultiPass &&
                    XRSettings.stereoRenderingMode == XRSettings.StereoRenderingMode.MultiPass)
                {
                    s_WarnedMultiPass = true;
                    Debug.LogError("[GaussianSplat] OpenXR Render Mode is Multi Pass; the splat " +
                                   "composite requires Single Pass Instanced and will draw both " +
                                   "eyes into one target (ghosted double image). Switch Render Mode " +
                                   "to Single Pass Instanced for this build target.");
                }

                TextureHandle rtMain = TextureHandle.nullHandle;
                TextureHandle rtEye0 = TextureHandle.nullHandle;
                TextureHandle rtEye1 = TextureHandle.nullHandle;

                if (isStereo)
                {
                    rtEye0 = UniversalRenderer.CreateRenderGraphTexture(renderGraph, rtDesc, "_GaussianSplatRTEye0", true);
                    rtEye1 = UniversalRenderer.CreateRenderGraphTexture(renderGraph, rtDesc, "_GaussianSplatRTEye1", true);
                }
                else
                {
                    rtMain = UniversalRenderer.CreateRenderGraphTexture(renderGraph, rtDesc, GaussianSplatRTName, true);
                }

                passData.CameraData = cameraData;
                passData.SourceTexture = resourceData.activeColorTexture;
                passData.SourceDepth = resourceData.activeDepthTexture;
                passData.DepthCopy = resourceData.activeDepthTexture;
                passData.PrevMatrixMV = m_PrevMatrixMV;
                passData.GaussianSplatRT = rtMain;
                passData.GaussianSplatRTEye0 = rtEye0;
                passData.GaussianSplatRTEye1 = rtEye1;
                passData.RTWidth = rtDesc.width;
                passData.RTHeight = rtDesc.height;
                passData.NumEyes = numEyes;
                passData.IsStereo = isStereo;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.activeDepthTexture);
                if (isStereo)
                {
                    builder.UseTexture(rtEye0, AccessFlags.Write);
                    builder.UseTexture(rtEye1, AccessFlags.Write);
                }
                else
                {
                    builder.UseTexture(rtMain, AccessFlags.Write);
                }
                builder.AllowPassCulling(false);
                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    using var _ = new ProfilingScope(commandBuffer, s_profilingSampler);
                    commandBuffer.SetGlobalTexture("_CameraDepthTexture", data.DepthCopy);
                    commandBuffer.SetGlobalTexture("_VirtualDepthTex", data.DepthCopy);

                    var cam = data.CameraData.camera;
                    Material matComposite = null;

                    // No Y-flip compensation for either mono or stereo: under Unity 6
                    // RenderGraph the composite always blits into an intermediate texture
                    // (activeColorTexture) — never the backbuffer — so the legacy
                    // backbuffer heuristic (GPU-projection m11 mismatch, which is ALWAYS
                    // true on D3D regardless of the actual target) never applies here.
                    // That heuristic used to make Game-view cameras render splats upside
                    // down in the editor while device (stereo) and scene view (excluded by
                    // camera type) were correct. The built-in render pipeline path
                    // (GaussianSplatRenderer.cs) legitimately still varies this, since it
                    // composites directly to BuiltinRenderTextureType.CameraTarget.
                    commandBuffer.SetGlobalFloat(GaussianSplatRenderer.Props.SplatFlipY, 0.0f);

                    if (data.IsStereo)
                    {
                        for (int eye = 0; eye < 2; eye++)
                        {
                            // Each eye renders to its own single-size RT, which means
                            // _ScreenParams and _CameraTargetTexture both auto-resolve to
                            // the correct per-eye dimensions – no manual overrides needed.
                            RenderTargetIdentifier eyeRT = eye == 0
                                ? (RenderTargetIdentifier)data.GaussianSplatRTEye0
                                : (RenderTargetIdentifier)data.GaussianSplatRTEye1;
                            CoreUtils.SetRenderTarget(commandBuffer, eyeRT, ClearFlag.Color, Color.clear);
                            commandBuffer.SetGlobalTexture(GaussianSplatRenderer.Props.CameraTargetTexture, eyeRT);

                            Matrix4x4 viewMatrix = cam.GetStereoViewMatrix((Camera.StereoscopicEye)eye);
                            Matrix4x4 projMatrix = cam.GetStereoProjectionMatrix((Camera.StereoscopicEye)eye);
                            Matrix4x4 invView = viewMatrix.inverse;
                            Vector3 eyePos = new Vector3(invView.m03, invView.m13, invView.m23);

                            matComposite = GaussianSplatRenderSystem.instance.SortAndRenderSplatsForEye(
                                cam, commandBuffer, eye, viewMatrix, projMatrix, eyePos);
                        }

                    }
                    else
                    {
                        commandBuffer.SetGlobalTexture(GaussianSplatRenderer.Props.CameraTargetTexture, data.GaussianSplatRT);
                        CoreUtils.SetRenderTarget(commandBuffer, data.GaussianSplatRT, data.SourceDepth, ClearFlag.Color, Color.clear);
                        commandBuffer.SetGlobalTexture(s_gaussianSplatRT, data.GaussianSplatRT);

                        matComposite = GaussianSplatRenderSystem.instance.SortAndRenderSplats(cam, commandBuffer);
                    }

                    commandBuffer.SetGlobalMatrix("_PrevMatrixMV", data.PrevMatrixMV);
                    commandBuffer.SetGlobalTexture("_CameraMotionVectorsTexture", data.DepthCopy);

                    commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);
                    if (data.IsStereo)
                    {
                        // Blitter always issues a single-instance fullscreen triangle, so
                        // unity_StereoEyeIndex is never 1 inside the composite fragment
                        // shader — a branch on it would composite eye 0 into both eyes.
                        // Composite each eye explicitly instead: bind that eye's splat RT
                        // and target the matching slice of the single-pass-instanced
                        // Tex2DArray camera colour target.
                        for (int eye = 0; eye < 2; eye++)
                        {
                            var eyeRT = eye == 0 ? data.GaussianSplatRTEye0 : data.GaussianSplatRTEye1;
                            commandBuffer.SetGlobalTexture(s_gaussianSplatRT, eyeRT);
                            // No clear: the composite blends splats over the scene colour
                            // already in this slice (Blend SrcAlpha OneMinusSrcAlpha).
                            commandBuffer.SetRenderTarget((RenderTargetIdentifier)data.SourceTexture,
                                0, CubemapFace.Unknown, eye);
                            Blitter.BlitTexture(commandBuffer, eyeRT, new Vector4(1, 1, 0, 0), matComposite, 0);
                        }
                    }
                    else
                    {
                        Blitter.BlitCameraTexture(commandBuffer, data.GaussianSplatRT,
                            data.SourceTexture, matComposite, 0);
                    }
                    commandBuffer.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
                });
            }
        }

        GSRenderPass m_Pass;
        bool m_HasCamera;
        Matrix4x4 m_LastFrameMatrixMV = Matrix4x4.identity;

        public override void Create()
        {
            m_Pass = new GSRenderPass
            {
                // Composite splats before Unity draws transparent/overlay geometry.
                // FK preview markers use the Overlay queue and ZTest Always, so they
                // must be submitted after this fullscreen composite or the composite
                // simply paints over them regardless of their depth state.
                renderPassEvent = RenderPassEvent.BeforeRenderingTransparents
            };
        }

        public override void OnCameraPreCull(ScriptableRenderer renderer, in CameraData cameraData)
        {
            m_HasCamera = false;
            var system = GaussianSplatRenderSystem.instance;
            if (!system.GatherSplatsForCamera(cameraData.camera))
                return;

            m_HasCamera = true;
            // Pass last frame's MV matrix for motion vectors
            m_Pass.m_PrevMatrixMV = m_LastFrameMatrixMV;
            m_LastFrameMatrixMV = cameraData.camera.worldToCameraMatrix;
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            if (!m_HasCamera)
                return;

            renderer.EnqueuePass(m_Pass);
        }

        protected override void Dispose(bool disposing)
        {
            m_Pass = null;
        }
    }
}

#endif // #if GS_ENABLE_URP
