#pragma once

#include "cyveyl/core/Types.h"
#include "cyveyl/graph/RenderGraph.h"
#include "cyveyl/renderer/FrameData.h"
#include "cyveyl/renderer/RenderSettings.h"
#include "cyveyl/rhi/BindlessHeap.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"
#include "cyveyl/scene/Camera.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/scene/RtScene.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <cyskalyr/geom/Aabb.h>
#include <cyskalyr/geom/Frustum.h>
#include <cyskalyr/geom/Sphere.h>
#include <cyskalyr/linear/Mat4.h>
#include <cyskalyr/linear/Quat.h>
#include <cyskalyr/linear/Vec2.h>
#include <cyskalyr/linear/Vec3.h>
#include <cyskalyr/linear/Vec4.h>
#include <cyskalyr/lwc/Sectors.h>
#include <cyskalyr/lwc/WorldCoords.h>

namespace cyveyl::renderer {

// Per-frame LWC camera snapshot exposed to external render extensions.
// All GPU-space matrices are strictly camera-relative (camera at origin, Reversed-Z infinite).
struct CameraUniformsSnapshot {
    cyskalyr::DVec3 worldPosition{0.0, 0.0, 0.0};
    cyskalyr::DVec3 prevWorldPosition{0.0, 0.0, 0.0};
    cyskalyr::Mat4 view{};
    cyskalyr::Mat4 proj{};
    cyskalyr::Mat4 viewProj{};
    cyskalyr::Mat4 invViewProj{};
    cyskalyr::Mat4 prevViewProj{};
    cyskalyr::Frustum frustum{};
    cyskalyr::Vec2 jitterNdc{0.0f, 0.0f};
    cyskalyr::Vec2 prevJitterNdc{0.0f, 0.0f};
    f32 nearPlane = 5.0f; // centimetres
    f32 fovYRadians = 1.04719755f;
    f32 deltaTime = 1.0f / 60.0f;
    u32 frameIndex = 0u;
    u64 gpuCameraBufferAddr = 0ull; // BDA pointer to GpuCameraData uploaded for the active frame
};

// Shared per-frame resource blackboard passed to IRenderExtension::recordPasses().
// All RenderGraph texture handles participate in automatic Vulkan Sync2 barrier insertion and
// transient VRAM lifetime tracking — extensions never insert raw Vulkan barriers or create a
// second Vulkan device.
struct FrameBlackboard {
    // Core RenderGraph frame targets (check `.valid()` per stage & RenderMode)
    graph::RgTextureHandle depthBuffer{};      // Reversed-Z D32_FLOAT scene depth
    graph::RgTextureHandle hiZPyramid{};       // Reversed-Z Hi-Z pyramid (previous frame in PreCull, current after VisibilityBuffer)
    graph::RgTextureHandle visibilityBuffer{}; // R32_UINT VisibilityBuffer (Modes 1 & 2, RT-PT primary)
    graph::RgTextureHandle motionVectors{};    // RG16_FLOAT screen-space velocity vectors
    graph::RgTextureHandle gbufferNormals{};   // Optional world normals/roughness guide (when produced by active mode)
    graph::RgTextureHandle hdrColorTarget{};   // Pre-ToneMap HDR color target (ColorAttachment | Storage | Sampled)
    graph::RgTextureHandle ldrOutputTarget{};  // Post-ToneMap AgX final LDR output target

    // GPU-driven visibility buffers (valid from GeometryOpaque on, Modes 1/2 and RT-PT primary).
    // visibleClusters: GpuVisibleCluster[maxVisibleClusters]; visibleCount: u32 counter at offset 0
    // (also the drawIndirectCount count buffer); indirectDrawArgs: VkDrawIndirectCommand per entry.
    graph::RgBufferHandle visibleClusters{};
    graph::RgBufferHandle visibleCount{};
    graph::RgBufferHandle indirectDrawArgs{};
    u32 maxVisibleClusters = 0u;

    // Frame data (cyveyl/renderer/FrameData.h): images of the requested FrameDataMask (valid from
    // TransparentAndVolumetric on; reactiveMask is written at TransparentAndVolumetric), and the
    // frame parameters (filled from FrameUpload on; exposure from TransparentAndVolumetric on).
    FrameDataImages frameData{};
    FrameParameters frameParams{};

    // Stereo (renderStereoFrame): color/depth targets are 2-layer Texture2DArrays (layer = eye)
    bool isStereo = false;
    u32 viewCount = 1u;

    // Hardware Ray Tracing TLAS (allows VK_KHR_ray_query in external shaders): valid in Hybrid, in
    // the path-traced modes, and in the raster modes with DDGI or RenderSettings::enableRayScene
    rhi::AccelerationStructureHandle tlasHandle{};
    u32 tlasBindlessIndex = kInvalidBindlessIndex;

    // Camera, timing & viewport metadata
    CameraUniformsSnapshot cameraUniforms{};
    Extent2D renderExtent{0u, 0u};
    Extent2D displayExtent{0u, 0u};
    RenderMode activeMode = RenderMode::RasterPure;
    u32 frameSlot = 0u; // 0..kMaxFramesInFlight-1 for lock-free ring buffers in extensions

    // Controlled access to Cyveyl's single shared GPU device, BindlessHeap, ShaderSystem & Scene
    rhi::Device* device = nullptr;
    const rhi::BindlessHeap* bindlessHeap = nullptr;
    shader::ShaderSystem* shaderSystem = nullptr;
    scene::GpuScene* scene = nullptr;
    scene::RtScene* rtScene = nullptr;
    const RenderSettings* settings = nullptr;
};

} // namespace cyveyl::renderer
