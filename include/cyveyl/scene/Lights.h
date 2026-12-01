#pragma once

#include "cyveyl/core/Types.h"

#include <cyskalyr/linear/Mat4.h>
#include <cyskalyr/linear/Quat.h>
#include <cyskalyr/linear/Vec2.h>
#include <cyskalyr/linear/Vec3.h>
#include <cyskalyr/linear/Vec4.h>
#include <cyskalyr/lwc/Sectors.h>
#include <cyskalyr/lwc/WorldCoords.h>

#include <vector>

namespace cyveyl::scene {

enum class LightType : u32 {
    Directional = 0u,
    Point = 1u,
    AreaSphere = 2u,
    Spot = 3u,
    AreaRect = 4u,
};

// GPU light record (64 bytes, 16-byte aligned). Positions are camera-relative on GPU.
struct alignas(16) GpuLight {
    cyskalyr::Vec4 posOrDirAndType{0.0f, 0.0f, 1.0f, 0.0f}; // xyz = cam-rel pos (cm) or dir-to-light, w = LightType
    // rgb = color, w = LightDesc::intensity (cd, lux or nits depending on the type, see LightDesc)
    cyskalyr::Vec4 colorAndIntensity{1.0f, 0.96f, 0.90f, 3.0f};
    cyskalyr::Vec4 radiusAndRange{5.0f, 10000.0f, 0.9f, 0.7f};  // x = radius (cm), or tan(angular radius) for directional, y = range (cm), z = spotCosInner, w = spotCosOuter
    u32 flags = 0u;             // bit0 = castShadows
    u32 shadowSlot = 0xFFFFFFFFu; // 0..3 into 2x2 LocalShadowAtlas, or 0xFFFFFFFF
    u32 spotDirXY = 0u;         // packed f16x2 (dx, dy)
    u32 spotDirZ = 0u;          // packed f16x2 (dz, 0)
};

static_assert(sizeof(GpuLight) == 64, "GpuLight must be 64 bytes");

struct LightDesc {
    LightType type = LightType::Directional;
    cyskalyr::DVec3 worldPos{0.0, 0.0, 500.0}; // centimetres
    cyskalyr::Vec3 direction{-0.35f, 0.4f, 0.85f}; // Direction TOWARDS sun (Directional) or BEAM direction (Spot)
    cyskalyr::Vec3 color{1.0f, 0.96f, 0.90f};
    // Photometric unit, by type (the shaders' 1/d^2 uses square metres: common/Units.slang):
    //   Point, Spot, AreaSphere : candela (cd), luminous intensity
    //   Directional             : lux (lx), illuminance at normal incidence
    //   AreaRect                : nits (cd/m^2), emitted luminance
    f32 intensity = 3.0f;
    f32 radius = 5.0f;     // centimetres (point, spot and sphere lights)
    f32 angularRadius = 0.05f; // Directional: tangent of the sun's angular radius (soft shadows)
    f32 range = 10000.0f;  // centimetres
    f32 spotInnerConeRad = 0.35f;
    f32 spotOuterConeRad = 0.65f;
    f32 rectHalfWidth = 100.0f;  // AreaRect half-width (centimetres)
    f32 rectHalfHeight = 100.0f; // AreaRect half-height (centimetres)
    f32 rectRollRad = 0.0f;    // AreaRect orientation roll around emitting normal
    bool castShadows = false;
};

// Projected OBB Deferred/Visibility Decal (96 bytes, 16-byte aligned)
struct alignas(16) GpuDecal {
    cyskalyr::Mat4 invModelMatrix{}; // camera-relative world -> decal local [-0.5, +0.5]^3
    cyskalyr::Vec4 baseColorAndOpacity{1.0f, 1.0f, 1.0f, 1.0f};
    u32 albedoTexIndex = 0xFFFFFFFFu;
    u32 samplerIndex = 0xFFFFFFFFu;
    f32 roughnessOverride = -1.0f;
    f32 metallicOverride = -1.0f;
};

static_assert(sizeof(GpuDecal) == 96, "GpuDecal must be 96 bytes");

// Members from the most aligned to the least (Quat and Vec4 are aligned on 16 bytes).
struct DecalDesc {
    cyskalyr::Quat rotation = cyskalyr::Quat::identity();
    cyskalyr::Vec4 baseColorAndOpacity{1.0f, 1.0f, 1.0f, 1.0f};
    cyskalyr::DVec3 worldPos{0.0, 0.0, 0.0};
    cyskalyr::Vec3 size{100.0f, 100.0f, 100.0f}; // full OBB dimensions (centimetres)
    u32 albedoTexIndex = 0xFFFFFFFFu;
    u32 samplerIndex = 0xFFFFFFFFu;
    f32 roughnessOverride = -1.0f;
    f32 metallicOverride = -1.0f;
};

struct alignas(16) GpuSkyParams {
    cyskalyr::Vec4 sunDirAndIntensity{-0.35f, 0.4f, 0.85f, 3.0f}; // xyz = towards the sun, w = sun illuminance (lux)
    cyskalyr::Vec4 zenithColorAndScale{0.12f, 0.30f, 0.72f, 1.0f};
    cyskalyr::Vec4 horizonColorAndGround{0.62f, 0.76f, 0.92f, 0.12f};
    cyskalyr::Vec4 planetCenterAndRadius{0.0f, 0.0f, -637100000.0f, 637100000.0f}; // cm, multi-scale LWC
    cyskalyr::Vec4 atmosphereParams{10000000.0f, 800000.0f, 120000.0f, 0.76f}; // topH, rayleighH, mieH (cm), mieG
    u32 iblEnvSampledIndex = 0xFFFFFFFFu;
    u32 iblIrradianceSampledIndex = 0xFFFFFFFFu;
    u32 iblSpecularSampledIndex = 0xFFFFFFFFu;
    u32 iblSamplerIndex = 0xFFFFFFFFu;
    cyskalyr::Vec4 iblParams{1.0f, 4.0f, 0.0f, 0.0f}; // x = intensity (unitless scale of the map's nits), y = maxMip, z = rotationRad
};

static_assert(sizeof(GpuSkyParams) == 112, "GpuSkyParams must be 112 bytes");

} // namespace cyveyl::scene
