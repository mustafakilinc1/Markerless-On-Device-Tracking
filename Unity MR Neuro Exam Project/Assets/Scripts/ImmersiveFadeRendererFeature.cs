using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

/// <summary>Draws the translucent boundary of the immersive environment over opaque geometry.</summary>
public sealed class ImmersiveFadeRendererFeature : ScriptableRendererFeature
{
    /// <summary>
    /// Rendering-layer bit ImmersiveModeController sets on renderers whose bounds touch the
    /// fade band. Only those are drawn by the band passes; an unnamed bit, so no light or
    /// decal layer reacts to it.
    /// </summary>
    public const uint BandRenderingLayer = 1u << 31;

    private static readonly int ClipSphere = Shader.PropertyToID("_ImmersiveClipSphere");
    private FadeBandPass pass;

    public override void Create()
    {
        pass = new FadeBandPass
        {
            // The Gaussian composite runs at BeforeRenderingTransparents. It can
            // then use opaque depth and remain visible over the translucent room.
            renderPassEvent = RenderPassEvent.BeforeRenderingTransparents - 1
        };
    }

    public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
    {
        if (Shader.GetGlobalVector(ClipSphere).w > 0f)
            renderer.EnqueuePass(pass);
    }

    private sealed class FadeBandPass : ScriptableRenderPass
    {
        private static readonly ShaderTagId FadeBand = new ShaderTagId("ImmersiveFadeBand");
        private static readonly ShaderTagId FadeBandDepth = new ShaderTagId("ImmersiveFadeBandDepth");

        private sealed class PassData
        {
            public RendererListHandle renderers;
        }

        public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
        {
            var camera = frameData.Get<UniversalCameraData>();
            var rendering = frameData.Get<UniversalRenderingData>();
            var lights = frameData.Get<UniversalLightData>();
            var resources = frameData.Get<UniversalResourceData>();

            // Materials remain in the opaque queue so their interiors are drawn
            // normally. Only their band passes run here.
            var filter = new FilteringSettings(RenderQueueRange.opaque, -1, BandRenderingLayer);

            // 1. Band depth: the nearest band surface per pixel. Without it the blended pass
            //    below stacks every face in the band, so a fading cabinet shows its back panel
            //    and drawer interiors through its front.
            var depthDrawing = RenderingUtils.CreateDrawingSettings(FadeBandDepth, rendering, camera, lights,
                SortingCriteria.CommonOpaque);
            AddBandPass(renderGraph, "Immersive Fade Band Depth", camera, resources,
                new RendererListParams(rendering.cullResults, depthDrawing, filter), AccessFlags.ReadWrite);

            // 2. Band colour, blended over what is behind; ZTest LEqual keeps only that surface.
            var drawing = RenderingUtils.CreateDrawingSettings(FadeBand, rendering, camera, lights,
                SortingCriteria.CommonTransparent);
            AddBandPass(renderGraph, "Immersive Fade Band", camera, resources,
                new RendererListParams(rendering.cullResults, drawing, filter), AccessFlags.Read);
        }

        // Both passes bind the same attachments so they merge into one native render pass on tilers.
        private static void AddBandPass(RenderGraph renderGraph, string name, UniversalCameraData camera,
            UniversalResourceData resources, RendererListParams list, AccessFlags depthAccess)
        {
            using var builder = renderGraph.AddRasterRenderPass<PassData>(name, out var data);
            data.renderers = renderGraph.CreateRendererList(list);
            builder.UseRendererList(data.renderers);
            builder.UseAllGlobalTextures(true);
            builder.SetRenderAttachment(resources.activeColorTexture, 0, AccessFlags.ReadWrite);
            builder.SetRenderAttachmentDepth(resources.activeDepthTexture, depthAccess);
            builder.EnableFoveatedRasterization(camera.xr.supportsFoveatedRendering);
            builder.SetRenderFunc(static (PassData data, RasterGraphContext context) =>
                context.cmd.DrawRendererList(data.renderers));
        }
    }
}
