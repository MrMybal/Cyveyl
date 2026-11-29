#pragma once

#include "cyveyl/core/Types.h"

#include <cyprisme/math/Bounds.h>
#include <cyprisme/math/Lwc.h>
#include <cyprisme/math/Vectors.h>

#include <array>
#include <cstddef>

namespace cyveyl::scene {

// GPU-side camera constants (scalar / std430 compatible, matches shaders/cyveyl/common/Camera.slang).
// All positions on GPU are camera-relative: the camera is ALWAYS at (0, 0, 0).
struct alignas(16) GpuCameraData {
    cyprisme::Mat4 view{};
    cyprisme::Mat4 proj{};
    cyprisme::Mat4 viewProj{};
    cyprisme::Mat4 invViewProj{};
    cyprisme::Mat4 prevViewProj{};
    cyprisme::Vec4 frustumPlanes[6]{};
    cyprisme::Vec4 cameraDeltaAndNear{}; // xyz = prevWorldPos - curWorldPos (camera-relative), w = nearPlane
    cyprisme::Vec4 viewportAndInv{};     // xy = (width, height), zw = (1/width, 1/height)
    cyprisme::Vec4 jitterCurPrev{};      // xy = current jitter (NDC), zw = prev jitter (NDC)
    u32 frameIndex = 0u;
    u32 hizMipCount = 1u;
    u32 flags = 0u;
    u32 pad0 = 0u;
    // Appended (keeps every previous offset): current view-projection WITHOUT TAA sub-pixel jitter.
    // prevViewProj is also unjittered, so motion vectors (prev - cur) are computed from two
    // unjittered projections and never contain the jitter delta.
    cyprisme::Mat4 viewProjNoJitter{};
};

static_assert(sizeof(cyprisme::Mat4) == 64, "cyprisme::Mat4 must be 64 bytes (column-major float4x4)");
static_assert(offsetof(GpuCameraData, viewProj) == 128, "GpuCameraData::viewProj offset (Camera.slang)");
static_assert(offsetof(GpuCameraData, prevViewProj) == 256, "GpuCameraData::prevViewProj offset (Camera.slang)");
static_assert(offsetof(GpuCameraData, frustumPlanes) == 320, "GpuCameraData::frustumPlanes offset (Camera.slang)");
static_assert(offsetof(GpuCameraData, cameraDeltaAndNear) == 416, "GpuCameraData::cameraDeltaAndNear offset (Camera.slang)");
static_assert(offsetof(GpuCameraData, frameIndex) == 464, "GpuCameraData::frameIndex offset (Camera.slang)");
static_assert(offsetof(GpuCameraData, viewProjNoJitter) == 480, "GpuCameraData::viewProjNoJitter offset (Camera.slang)");
static_assert(sizeof(GpuCameraData) == 544, "GpuCameraData must be 544 bytes (matches Camera.slang)");

class Camera {
public:
    Camera() = default;

    void setWorldPosition(const cyprisme::WorldPos& pos) noexcept;
    void setSectorPosition(const cyprisme::SectorCoord& coord,
                           f64 sectorSize = cyprisme::kDefaultSectorSizeMeters) noexcept;
    void lookAt(const cyprisme::WorldPos& eye, const cyprisme::WorldPos& target,
                const cyprisme::Vec3& up = {0.0f, 1.0f, 0.0f}) noexcept;
    void setOrientation(const cyprisme::Vec3& forward,
                        const cyprisme::Vec3& up = {0.0f, 1.0f, 0.0f}) noexcept;

    void setPerspective(f32 fovYRadians, u32 viewportWidth, u32 viewportHeight,
                        f32 nearPlane = 0.05f) noexcept;
    void setJitterEnabled(bool enabled) noexcept {
        jitterEnabled_ = enabled;
    }

    // Call once at the start of each frame to latch previous-frame matrices for motion vectors.
    void beginFrame(u32 frameIndex) noexcept;

    [[nodiscard]] const cyprisme::WorldPos& worldPosition() const noexcept {
        return worldPos_;
    }
    [[nodiscard]] const cyprisme::WorldPos& prevWorldPosition() const noexcept {
        return prevWorldPos_;
    }
    [[nodiscard]] const cyprisme::Vec3& forward() const noexcept {
        return forward_;
    }
    [[nodiscard]] const cyprisme::Vec3& right() const noexcept {
        return right_;
    }
    [[nodiscard]] const cyprisme::Vec3& up() const noexcept {
        return up_;
    }
    [[nodiscard]] f32 fovYRadians() const noexcept {
        return fovYRadians_;
    }
    [[nodiscard]] f32 nearPlane() const noexcept {
        return nearPlane_;
    }
    [[nodiscard]] u32 viewportWidth() const noexcept {
        return viewportWidth_;
    }
    [[nodiscard]] u32 viewportHeight() const noexcept {
        return viewportHeight_;
    }
    [[nodiscard]] u32 frameIndex() const noexcept {
        return frameIndex_;
    }
    [[nodiscard]] const cyprisme::Vec2& currentJitterNdc() const noexcept {
        return curJitter_;
    }
    [[nodiscard]] f32 projectionScale() const noexcept;

    // Camera-relative view matrix (camera sits at (0,0,0), right-handed looking down -Z).
    [[nodiscard]] cyprisme::Mat4 viewMatrix() const noexcept;
    // Infinite Reversed-Z perspective projection (near -> 1.0, far -> 0.0, Vulkan clip Y-down).
    [[nodiscard]] cyprisme::Mat4 projectionMatrix(bool applyJitter = true) const noexcept;
    [[nodiscard]] cyprisme::Mat4 viewProjectionMatrix(bool applyJitter = true) const noexcept;
    [[nodiscard]] cyprisme::FrustumPlanes extractFrustumPlanes() const noexcept;

    [[nodiscard]] GpuCameraData buildGpuData(u32 hizMipCount = 1u) const noexcept;

    [[nodiscard]] static cyprisme::Vec2 haltonJitterNdc(u32 frameIndex, u32 width,
                                                        u32 height) noexcept;

private:
    cyprisme::WorldPos worldPos_{0.0, 0.0, 0.0};
    cyprisme::WorldPos prevWorldPos_{0.0, 0.0, 0.0};
    cyprisme::WorldPos lastFrameWorldPos_{0.0, 0.0, 0.0};
    cyprisme::Vec3 right_{1.0f, 0.0f, 0.0f};
    cyprisme::Vec3 up_{0.0f, 1.0f, 0.0f};
    cyprisme::Vec3 forward_{0.0f, 0.0f, -1.0f};

    f32 fovYRadians_ = 1.04719755f; // 60 deg
    f32 nearPlane_ = 0.05f;
    u32 viewportWidth_ = 1280u;
    u32 viewportHeight_ = 720u;
    u32 frameIndex_ = 0u;
    bool jitterEnabled_ = false;
    bool hasPrevFrame_ = false;

    cyprisme::Mat4 prevViewProj_{};
    cyprisme::Mat4 lastFrameViewProj_{};
    cyprisme::Vec2 curJitter_{0.0f, 0.0f};
    cyprisme::Vec2 prevJitter_{0.0f, 0.0f};
};

} // namespace cyveyl::scene
