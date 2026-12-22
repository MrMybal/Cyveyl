#pragma once

#include "cyveyl/core/Types.h"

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

#include <array>
#include <cstddef>

namespace cyveyl::scene {

// GPU-side camera constants (scalar / std430 compatible, matches shaders/cyveyl/common/Camera.slang).
// All positions on GPU are camera-relative: the camera is ALWAYS at (0, 0, 0).
struct alignas(16) GpuCameraData {
    cyskalyr::Mat4 view{};
    cyskalyr::Mat4 proj{};
    cyskalyr::Mat4 viewProj{};
    cyskalyr::Mat4 invViewProj{};
    cyskalyr::Mat4 prevViewProj{};
    cyskalyr::Vec4 frustumPlanes[6]{};
    cyskalyr::Vec4 cameraDeltaAndNear{}; // xyz = prevWorldPos - curWorldPos (camera-relative), w = nearPlane
    cyskalyr::Vec4 viewportAndInv{};     // xy = (width, height), zw = (1/width, 1/height)
    cyskalyr::Vec4 jitterCurPrev{};      // xy = current jitter (NDC), zw = prev jitter (NDC)
    u32 frameIndex = 0u;
    u32 hizMipCount = 1u;
    u32 flags = 0u;
    f32 textureGradScale = 1.0f; // Camera::setTextureGradientScale
    // Appended (keeps every previous offset): current view-projection WITHOUT TAA sub-pixel jitter.
    // prevViewProj is also unjittered, so motion vectors (prev - cur) are computed from two
    // unjittered projections and never contain the jitter delta.
    cyskalyr::Mat4 viewProjNoJitter{};
};

static_assert(sizeof(cyskalyr::Mat4) == 64, "cyskalyr::Mat4 must be 64 bytes (column-major float4x4)");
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

    void setWorldPosition(const cyskalyr::DVec3& pos) noexcept;
    // `local` is the offset from the sector's lower corner (cyskalyr::localInSector).
    void setSectorPosition(const cyskalyr::SectorCoord& sector, const cyskalyr::Vec3& local,
                           f64 sectorSize = cyskalyr::kDefaultSectorSize) noexcept;
    void lookAt(const cyskalyr::DVec3& eye, const cyskalyr::DVec3& target,
                const cyskalyr::Vec3& up = cyskalyr::Vec3::up()) noexcept;
    void setOrientation(const cyskalyr::Vec3& forward,
                        const cyskalyr::Vec3& up = cyskalyr::Vec3::up()) noexcept;

    void setPerspective(f32 fovYRadians, u32 viewportWidth, u32 viewportHeight,
                        f32 nearPlane = 5.0f) noexcept; // centimetres
    void setJitterEnabled(bool enabled) noexcept {
        jitterEnabled_ = enabled;
    }

    // Factor of the UV derivatives the material textures take their mip from: render resolution /
    // display resolution when the image is upscaled afterwards. Renderer::renderFrame sets it.
    void setTextureGradientScale(f32 scale) noexcept {
        textureGradScale_ = scale;
    }

    // Call once at the start of each frame to latch previous-frame matrices for motion vectors.
    void beginFrame(u32 frameIndex) noexcept;

    [[nodiscard]] const cyskalyr::DVec3& worldPosition() const noexcept {
        return worldPos_;
    }
    [[nodiscard]] const cyskalyr::DVec3& prevWorldPosition() const noexcept {
        return prevWorldPos_;
    }
    [[nodiscard]] const cyskalyr::Vec3& forward() const noexcept {
        return forward_;
    }
    [[nodiscard]] const cyskalyr::Vec3& right() const noexcept {
        return right_;
    }
    [[nodiscard]] const cyskalyr::Vec3& up() const noexcept {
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
    [[nodiscard]] const cyskalyr::Vec2& currentJitterNdc() const noexcept {
        return curJitter_;
    }
    [[nodiscard]] f32 projectionScale() const noexcept;

    // Camera-relative view matrix: view space is the camera's frame (+X forward, +Y right, +Z up).
    [[nodiscard]] cyskalyr::Mat4 viewMatrix() const noexcept;
    // Infinite reversed-Z perspective (near -> 1.0, infinity -> 0.0), Vulkan native clip (+Y down).
    [[nodiscard]] cyskalyr::Mat4 projectionMatrix(bool applyJitter = true) const noexcept;
    [[nodiscard]] cyskalyr::Mat4 viewProjectionMatrix(bool applyJitter = true) const noexcept;
    [[nodiscard]] cyskalyr::Frustum extractFrustumPlanes() const noexcept;

    [[nodiscard]] GpuCameraData buildGpuData(u32 hizMipCount = 1u) const noexcept;

    [[nodiscard]] static cyskalyr::Vec2 haltonJitterNdc(u32 frameIndex, u32 width,
                                                        u32 height) noexcept;

private:
    cyskalyr::DVec3 worldPos_{0.0, 0.0, 0.0};
    cyskalyr::DVec3 prevWorldPos_{0.0, 0.0, 0.0};
    cyskalyr::DVec3 lastFrameWorldPos_{0.0, 0.0, 0.0};
    cyskalyr::Vec3 forward_ = cyskalyr::Vec3::forward();
    cyskalyr::Vec3 right_ = cyskalyr::Vec3::right();
    cyskalyr::Vec3 up_ = cyskalyr::Vec3::up();

    f32 fovYRadians_ = 1.04719755f; // 60 deg
    f32 nearPlane_ = 5.0f; // centimetres
    u32 viewportWidth_ = 1280u;
    u32 viewportHeight_ = 720u;
    f32 textureGradScale_ = 1.0f;
    u32 frameIndex_ = 0u;
    bool jitterEnabled_ = false;
    bool hasPrevFrame_ = false;

    cyskalyr::Mat4 prevViewProj_{};
    cyskalyr::Mat4 lastFrameViewProj_{};
    cyskalyr::Vec2 curJitter_{0.0f, 0.0f};
    cyskalyr::Vec2 prevJitter_{0.0f, 0.0f};
};

} // namespace cyveyl::scene
