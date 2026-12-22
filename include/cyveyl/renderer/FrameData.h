#pragma once

// Cyngine (neural rendering): the image data and frame parameters Cyveyl exposes to the host,
// for its render extensions (FrameBlackboard::frameData / frameParams) and the
// ReconstructionHook. Every image is a resource of the frame graph: declare the accesses in the
// pass that reads or writes it. Conversions to the conventions of a library (signs, UV <->
// pixels, centimetres -> metres) are FlatBufferPasses settings (cyveyl/renderer/FlatBufferPasses.h).
//
// Common conventions
// - Resolution: the render resolution (FrameBlackboard::renderExtent), pixels row-major, top row
//   first; (0, 0) is the top-left pixel and UV (0, 0) its top-left corner.
// - Space: world axes, camera-relative (the camera at the origin), in centimetres. Directions
//   are unit vectors in world axes.
// - Sky pixels (no surface) have valid = 0 and the values listed below.
// - Radiance is linear HDR, before exposure, in the renderer's working units (the units of
//   hdrColorTarget): nits divided by GpuScene::luminanceUnit(), as the lights, the sky and the
//   materials of the GPU buffers. An extension that reads the CPU descriptions divides them too.
//
// Motion vectors (FrameBlackboard::motionVectors, RG16F, every mode): mv = prevUV - curUV in UV
// units (1 = the full width / height, +x right, +y down). The history of a pixel is at
// prevUV = uv + mv. Both projections are jitter-free: mv carries no sub-pixel jitter. Sky pixels
// have mv = 0 (the camera rotation is not in it).
//
// Produced in the visibility-buffer modes (RasterPure, RasterForward, Hybrid, PathTraceRealtime);
// PathTraceOffline produces none (handles stay invalid). Stereo frames produce none. Debug views
// (RenderSettings::debugView of the visibility buffer) produce no FinalWithoutUi.

#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/renderer/RenderSettings.h"

#include <cyskalyr/linear/Mat4.h>
#include <cyskalyr/linear/Vec2.h>
#include <cyskalyr/linear/Vec3.h>

namespace cyveyl::renderer {

// Images of FrameDataMask. A handle is valid only when its data was produced this frame.
struct FrameDataImages {
    // ---- FrameDataMask::Guides (computed from the visibility buffer and the materials) ----
    // RGBA16F. rgb = diffuse albedo (base colour x (1 - metallic) x (1 - transmission)),
    // a = valid (1 surface, 0 sky). At least 1e-3 per channel on surfaces; 0 on the sky.
    graph::RgTextureHandle diffuseAlbedo{};
    // RGBA16F. rgb = specular directional albedo (split-sum estimate of the specular reflection:
    // F0 x A + B, F0 from the IOR, specular weight and metallic base colour), a = valid.
    // At least 1e-3 per channel on surfaces; 0 on the sky.
    graph::RgTextureHandle specularAlbedo{};
    // RGBA16F. xyz = world-space shading normal (unit, normal map applied, facing the camera),
    // w = roughness (0..1, OpenPBR specular roughness). Sky: (0, 0, 1, 1).
    graph::RgTextureHandle normalRoughness{};
    // RGBA16F. x = metallic (0..1), y = material class (0 dielectric, 1 metal, 2 skin,
    // 3 foliage, 4 cloth), z = transmission weight (0..1), w = valid. Sky: 0.
    // Classes: metal = metallic >= 0.5; skin = subsurface weight >= 0.5; foliage = transmission
    // weight >= 0.5 with roughness >= 0.3; cloth = fuzz weight >= 0.5; tested in that order.
    graph::RgTextureHandle material{};
    // RGBA32F. xyz = camera-relative position of the surface in centimetres, w = valid. Sky: 0.
    // World position = camera world position (FrameParameters::cameraWorldPosition) + xyz.
    graph::RgTextureHandle worldPosition{};
    // R32F. View-space depth in centimetres: the distance along the camera forward axis (positive,
    // unjittered), 0 on the sky. (Not the reversed-Z depth of FrameBlackboard::depthBuffer.)
    graph::RgTextureHandle viewDepth{};
    // RGBA16F. rgb = emitted radiance of the surface, a = valid. Sky: 0 (the sky radiance is
    // only in the HDR colour).
    graph::RgTextureHandle emission{};

    // ---- FrameDataMask::DiffuseSpecular (PathTraceRealtime with RealtimePathTracer::RestirDiGi)
    // RGBA16F, demodulated: rgb = diffuse radiance / diffuseAlbedo. Remodulating with
    // diffuseAlbedo gives back the diffuse radiance exactly. a = valid. Sky: 0.
    graph::RgTextureHandle diffuseRadiance{};
    // RGBA16F, demodulated: rgb = specular radiance / specularAlbedo; w = hit distance in
    // centimetres of the indirect sample (0 when unknown: sky sample, mirror / glass path, no
    // sample). Sky: 0.
    // The split: direct and one-bounce indirect light leaving through the diffuse base is
    // diffuse; the specular, coat, fuzz and transmission lobes are specular. Before
    // demodulation, diffuse + specular + emission = the noisy HDR radiance, except the
    // per-channel firefly clamp at 64 applied to each part.
    graph::RgTextureHandle specularRadiance{};

    // ---- FrameDataMask::ReactiveMask ----
    // R16F (stored in .r of an RGBA16F image), 0..1, cleared to 0 every frame. Render extensions
    // write it at RenderStage::TransparentAndVolumetric where their transparent / particle
    // pixels are not described by the guides and motion vectors (1 = do not trust the history).
    graph::RgTextureHandle reactiveMask{};

    // ---- FrameDataMask::FinalWithoutUi (frame generation, CyNFI) ----
    // DISPLAY resolution, the render target's format: the final image (tone mapped, FXAA / lens
    // effects applied) before RenderStage::UiOverlay; the target receives a texel-exact copy of
    // it, then the UiOverlay extensions draw the interface on the target only. Valid from
    // RenderStage::UiOverlay on (read it there: Sampled | Storage | TransferSrc).
    graph::RgTextureHandle finalWithoutUi{};
    // The previous frame's finalWithoutUi (two persistent images, swapped each frame). Invalid on
    // the first frame, after FrameParameters::resetHistory, when the display extent or the
    // target format changed, or when the previous frame did not produce it.
    graph::RgTextureHandle prevFinalWithoutUi{};
};

// Per-frame parameters (CPU values, filled for every frame of renderFrame(), in every mode;
// renderStereoFrame() leaves them at their defaults).
struct FrameParameters {
    // Exposure: RG buffer of 4 floats; [0] = the exposure multiplier the tone mapper applies,
    // [1] = average scene luminance. At RenderStage::PostReconstruction and before, it holds the
    // PREVIOUS frame's values (this frame's auto-exposure runs after the reconstruction); from
    // DebugOverlay on, this frame's. Without auto-exposure it is 1.
    graph::RgBufferHandle exposure{};

    // Sub-pixel jitter. Each pixel samples the scene at its centre + jitterNdc in the unjittered
    // NDC (x right, y down; NDC spans 2 per screen). jitterPixels = jitterNdc x renderExtent / 2.
    // 0 when the camera jitter is off (no TAA, upscaler or reconstruction hook; always 0 in
    // PathTraceRealtime and PathTraceOffline).
    cyskalyr::Vec2 jitterNdc{0.0f, 0.0f};
    cyskalyr::Vec2 prevJitterNdc{0.0f, 0.0f};
    cyskalyr::Vec2 jitterPixels{0.0f, 0.0f};
    cyskalyr::Vec2 prevJitterPixels{0.0f, 0.0f};

    // Camera matrices without jitter (column vectors, Vulkan clip space: +y down, reversed-Z with
    // an infinite far plane: depth = nearPlane / viewDepth). Camera-relative: `view` has no
    // translation. prev* are the previous frame's, relative to the previous camera position
    // (prevViewProjNoJitter x prevPosition matches the motion vectors).
    cyskalyr::Mat4 view{};
    cyskalyr::Mat4 projNoJitter{};
    cyskalyr::Mat4 viewProjNoJitter{};
    cyskalyr::Mat4 invViewProjNoJitter{};
    cyskalyr::Mat4 prevViewProjNoJitter{};
    cyskalyr::DVec3 cameraWorldPosition{0.0, 0.0, 0.0};     // centimetres, double precision
    cyskalyr::DVec3 prevCameraWorldPosition{0.0, 0.0, 0.0}; // centimetres
    f32 nearPlane = 5.0f;   // centimetres
    f32 fovYRadians = 1.04719755f;

    // True when the temporal history of a reconstruction must not be used: camera cut
    // (RenderSettings::resetAccumulation), render mode, render or display extent, or hook change,
    // or the previous frame did not run the same reconstruction.
    bool resetHistory = true;

    // Box enclosing the scene's instances (bounding spheres of the live instances, massive
    // instance batches excluded), camera-relative, centimetres. Empty (lower > upper) without any.
    cyskalyr::Vec3 sceneBoundsMin{0.0f, 0.0f, 0.0f};
    cyskalyr::Vec3 sceneBoundsMax{0.0f, 0.0f, 0.0f};
    bool sceneBoundsValid = false;

    Extent2D renderExtent{0u, 0u};
    Extent2D displayExtent{0u, 0u};
    u32 frameIndex = 0u;
};

} // namespace cyveyl::renderer
