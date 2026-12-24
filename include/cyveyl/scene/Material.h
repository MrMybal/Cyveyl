#pragma once

#include "cyveyl/core/Types.h"

#include <cyprisme/core/Types.h>
#include <cyskalyr/linear/Mat4.h>
#include <cyskalyr/linear/Quat.h>
#include <cyskalyr/linear/Vec2.h>
#include <cyskalyr/linear/Vec3.h>
#include <cyskalyr/linear/Vec4.h>

namespace cyveyl::scene {

// OpenPBR Surface GPU material descriptor (176 bytes, 16-byte aligned).
// Shared identically across Raster Pure, Hybrid, Wavefront PT, ReSTIR, and Offline PT.
struct alignas(16) GpuMaterial {
    cyskalyr::Vec4 baseColorWeight{0.8f, 0.8f, 0.8f, 1.0f};       // rgb = baseColor, w = baseWeight
    cyskalyr::Vec4 specularColorWeight{1.0f, 1.0f, 1.0f, 1.0f};   // rgb = F82/spec tint, w = specWeight
    cyskalyr::Vec4 baseParams{0.0f, 0.4f, 1.5f, 0.0f};            // x = metallic, y = roughness, z = ior, w = anisotropy
    cyskalyr::Vec4 diffuseAndSubsurface{0.0f, 0.0f, 0.0f, 0.0f};  // x = baseDiffuseRoughness(EON), y = transmissionWeight, z = sssWeight, w = sssRadius
    cyskalyr::Vec4 absorptionAndThinFilm{1.0f, 1.0f, 1.0f, 0.0f}; // rgb = transmissionColor/absorption, w = thinFilmWeight
    cyskalyr::Vec4 thinFilmParams{400.0f, 1.5f, 0.0f, 0.0f};      // x = thicknessNm, y = thinFilmIor, z = coatWeight, w = coatRoughness
    cyskalyr::Vec4 coatColorIor{1.0f, 1.0f, 1.0f, 1.5f};          // rgb = coatColor, w = coatIor
    cyskalyr::Vec4 fuzzColorWeight{1.0f, 1.0f, 1.0f, 0.0f};       // rgb = fuzzColor, w = fuzzWeight
    cyskalyr::Vec4 emissionAndFuzzRough{0.0f, 0.0f, 0.0f, 0.5f};  // rgb = emitted luminance (nits, cd/m^2), w = fuzzRoughness
    u32 albedoTexIndex = kInvalidBindlessIndex;
    u32 normalTexIndex = kInvalidBindlessIndex;
    u32 ormTexIndex = kInvalidBindlessIndex;
    u32 surfaceFlags = static_cast<u32>(cyprisme::SurfaceFlags::DefaultOpaque);
    u32 emissiveTexIndex = kInvalidBindlessIndex;
    u32 samplerIndex = kInvalidBindlessIndex;
    f32 alphaCutoff = 0.5f;
    f32 normalScale = 1.0f;
};

static_assert(sizeof(GpuMaterial) == 176, "GpuMaterial must be 176 bytes");
static_assert(alignof(GpuMaterial) == 16, "GpuMaterial must be 16-byte aligned");

struct MaterialBuilder {
    GpuMaterial mat{};

    MaterialBuilder& baseColor(f32 r, f32 g, f32 b, f32 weight = 1.0f) noexcept {
        mat.baseColorWeight = {r, g, b, weight};
        return *this;
    }
    MaterialBuilder& metallic(f32 m) noexcept {
        mat.baseParams.x = m;
        return *this;
    }
    MaterialBuilder& roughness(f32 r) noexcept {
        mat.baseParams.y = r;
        return *this;
    }
    MaterialBuilder& ior(f32 v) noexcept {
        mat.baseParams.z = v;
        return *this;
    }
    MaterialBuilder& anisotropy(f32 a) noexcept {
        mat.baseParams.w = a;
        return *this;
    }
    MaterialBuilder& specularTint(f32 r, f32 g, f32 b, f32 weight = 1.0f) noexcept {
        mat.specularColorWeight = {r, g, b, weight};
        return *this;
    }
    MaterialBuilder& diffuseRoughness(f32 r) noexcept {
        mat.diffuseAndSubsurface.x = r;
        return *this;
    }
    MaterialBuilder& transmission(f32 w, f32 ar = 1.0f, f32 ag = 1.0f, f32 ab = 1.0f,
                                  f32 absorptionDistance = 100.0f) noexcept { // centimetres
        mat.diffuseAndSubsurface.y = w;
        if (mat.diffuseAndSubsurface.z <= 1e-4f) {
            mat.diffuseAndSubsurface.w = absorptionDistance;
        }
        mat.absorptionAndThinFilm.x = ar;
        mat.absorptionAndThinFilm.y = ag;
        mat.absorptionAndThinFilm.z = ab;
        return *this;
    }
    // `radius`: subsurface mean free path, in centimetres.
    MaterialBuilder& subsurface(f32 w, f32 radius = 50.0f, f32 sr = 1.0f, f32 sg = 0.45f,
                                f32 sb = 0.35f) noexcept {
        mat.diffuseAndSubsurface.z = w;
        mat.diffuseAndSubsurface.w = radius;
        mat.absorptionAndThinFilm.x = sr;
        mat.absorptionAndThinFilm.y = sg;
        mat.absorptionAndThinFilm.z = sb;
        return *this;
    }
    MaterialBuilder& thinFilm(f32 w, f32 thicknessNm, f32 filmIor = 1.5f) noexcept {
        mat.absorptionAndThinFilm.w = w;
        mat.thinFilmParams.x = thicknessNm;
        mat.thinFilmParams.y = filmIor;
        return *this;
    }
    MaterialBuilder& coat(f32 w, f32 r = 0.05f, f32 coatIor = 1.5f, f32 cr = 1.0f, f32 cg = 1.0f,
                          f32 cb = 1.0f) noexcept {
        mat.thinFilmParams.z = w;
        mat.thinFilmParams.w = r;
        mat.coatColorIor = {cr, cg, cb, coatIor};
        return *this;
    }
    MaterialBuilder& fuzz(f32 w, f32 r = 0.5f, f32 fr = 1.0f, f32 fg = 1.0f,
                          f32 fb = 1.0f) noexcept {
        mat.fuzzColorWeight = {fr, fg, fb, w};
        mat.emissionAndFuzzRough.w = r;
        return *this;
    }
    // Emitted luminance, in nits (cd/m^2).
    MaterialBuilder& emission(f32 r, f32 g, f32 b) noexcept {
        mat.emissionAndFuzzRough.x = r;
        mat.emissionAndFuzzRough.y = g;
        mat.emissionAndFuzzRough.z = b;
        return *this;
    }
    // Surface flags (bits 0..15); the host material id (bits 16..31) is kept.
    MaterialBuilder& flags(cyprisme::SurfaceFlags f) noexcept {
        mat.surfaceFlags = (mat.surfaceFlags & ~kSurfaceFlagsMask) |
                           (static_cast<u32>(f) & kSurfaceFlagsMask);
        return *this;
    }
    // Cyngine neural materials (CyNM): a non-zero id (1..65535) marks the material as evaluated by
    // the host. The path tracers built with CYVEYL_PATH_HOOKS call the host's
    // pathHookResolveMaterial() for it; the other programs shade the OpenPBR parameters of this
    // material (the host's fallback). 0 = Cyveyl's own material.
    MaterialBuilder& hostMaterial(u16 id) noexcept {
        mat.surfaceFlags = (mat.surfaceFlags & kSurfaceFlagsMask) | (static_cast<u32>(id) << 16u);
        return *this;
    }
    static constexpr u32 kSurfaceFlagsMask = 0xFFFFu;
    // The alpha of the ORM texture multiplies the specular weight (kMaterialFlagSpecularInOrmAlpha,
    // MaterialSampling.slang). A bit the Cyprisme surface flags do not use; flags() clears it.
    static constexpr u32 kSpecularInOrmAlpha = 1u << 15u;
    MaterialBuilder& specularInOrmAlpha(bool on) noexcept {
        mat.surfaceFlags = on ? (mat.surfaceFlags | kSpecularInOrmAlpha) : (mat.surfaceFlags & ~kSpecularInOrmAlpha);
        return *this;
    }
    MaterialBuilder& opacity(f32 alpha) noexcept {
        mat.baseColorWeight.w = alpha;
        if (alpha < 0.999f) {
            mat.surfaceFlags |= static_cast<u32>(cyprisme::SurfaceFlags::Translucent);
        }
        return *this;
    }
    MaterialBuilder& sampler(u32 samplerIdx) noexcept {
        mat.samplerIndex = samplerIdx;
        return *this;
    }
    MaterialBuilder& albedoTexture(u32 texIdx,
                                   u32 samplerIdx = kInvalidBindlessIndex) noexcept {
        mat.albedoTexIndex = texIdx;
        if (samplerIdx != kInvalidBindlessIndex) {
            mat.samplerIndex = samplerIdx;
        }
        return *this;
    }
    MaterialBuilder& normalTexture(u32 texIdx, f32 scale = 1.0f,
                                   u32 samplerIdx = kInvalidBindlessIndex) noexcept {
        mat.normalTexIndex = texIdx;
        mat.normalScale = scale;
        if (samplerIdx != kInvalidBindlessIndex) {
            mat.samplerIndex = samplerIdx;
        }
        return *this;
    }
    MaterialBuilder& ormTexture(u32 texIdx, u32 samplerIdx = kInvalidBindlessIndex) noexcept {
        mat.ormTexIndex = texIdx;
        if (samplerIdx != kInvalidBindlessIndex) {
            mat.samplerIndex = samplerIdx;
        }
        return *this;
    }
    MaterialBuilder& emissiveTexture(u32 texIdx,
                                     u32 samplerIdx = kInvalidBindlessIndex) noexcept {
        mat.emissiveTexIndex = texIdx;
        if (samplerIdx != kInvalidBindlessIndex) {
            mat.samplerIndex = samplerIdx;
        }
        return *this;
    }
    MaterialBuilder& alphaCutoff(f32 cutoff) noexcept {
        mat.alphaCutoff = cutoff;
        return *this;
    }
    [[nodiscard]] GpuMaterial build() const noexcept {
        return mat;
    }
};

} // namespace cyveyl::scene
