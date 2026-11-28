#pragma once

#include "cyveyl/core/Types.h"

#include <cyprisme/math/Lwc.h>
#include <cyprisme/math/Vectors.h>

#include <vector>

namespace cyveyl::scene {

enum class LightType : u32 {
    Directional = 0u,
    Point = 1u,
    AreaSphere = 2u,
};

// GPU light record (64 bytes, 16-byte aligned). Positions are camera-relative on GPU.
struct alignas(16) GpuLight {
    cyprisme::Vec4 posOrDirAndType{0.0f, 1.0f, 0.0f, 0.0f}; // xyz = cam-rel pos or dir-to-light, w = LightType
    cyprisme::Vec4 colorAndIntensity{1.0f, 0.96f, 0.90f, 3.0f}; // rgb = color, w = intensity/radiance
    cyprisme::Vec4 radiusAndRange{0.05f, 100.0f, 0.0f, 0.0f};   // x = radius (soft shadows/area), y = range
    u32 flags = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

static_assert(sizeof(GpuLight) == 64, "GpuLight must be 64 bytes");

struct LightDesc {
    LightType type = LightType::Directional;
    cyprisme::WorldPos worldPos{0.0, 5.0, 0.0};
    cyprisme::Vec3 direction{0.4f, 0.85f, 0.35f}; // Direction TOWARDS sun for Directional lights
    cyprisme::Vec3 color{1.0f, 0.96f, 0.90f};
    f32 intensity = 3.0f;
    f32 radius = 0.05f;
    f32 range = 100.0f;
};

struct alignas(16) GpuSkyParams {
    cyprisme::Vec4 sunDirAndIntensity{0.4f, 0.85f, 0.35f, 3.0f};
    cyprisme::Vec4 zenithColorAndScale{0.12f, 0.30f, 0.72f, 1.0f};
    cyprisme::Vec4 horizonColorAndGround{0.62f, 0.76f, 0.92f, 0.12f};
    cyprisme::Vec4 planetCenterAndRadius{0.0f, -6371000.0f, 0.0f, 6371000.0f}; // Multi-scale LWC
    cyprisme::Vec4 atmosphereParams{100000.0f, 8000.0f, 1200.0f, 0.76f}; // topH, rayleighH, mieH, mieG
};

static_assert(sizeof(GpuSkyParams) == 80, "GpuSkyParams must be 80 bytes");

} // namespace cyveyl::scene
