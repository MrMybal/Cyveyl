#include "cyveyl/scene/Camera.h"

#include <cyskalyr/conventions/Projection.h>
#include <cyskalyr/core/Math.h>
#include <cyskalyr/random/Sequences.h>

#include <algorithm>
#include <cmath>

namespace cyveyl::scene {

namespace {

// The former normalizeSafe() fell back below a squared length of 1e-20.
constexpr f32 kMinNormalizeLength = 1e-10f;

} // namespace


void Camera::setWorldPosition(const cyskalyr::DVec3& pos) noexcept {
    worldPos_ = pos;
}

void Camera::setSectorPosition(const cyskalyr::SectorCoord& sector, const cyskalyr::Vec3& local,
                               f64 sectorSize) noexcept {
    worldPos_ = cyskalyr::worldFromSector(sector, local, sectorSize);
}

void Camera::lookAt(const cyskalyr::DVec3& eye, const cyskalyr::DVec3& target,
                    const cyskalyr::Vec3& up) noexcept {
    worldPos_ = eye;
    const cyskalyr::Vec3 dir = cyskalyr::toCameraRelative(target, eye);
    setOrientation(dir, up);
}

void Camera::setOrientation(const cyskalyr::Vec3& forward, const cyskalyr::Vec3& up) noexcept {
    // Cyngine's camera frame (left-handed): columns forward, right, up. A forward parallel to `up`
    // gets an arbitrary perpendicular right vector (cyskalyr::lookBasis).
    const cyskalyr::Vec3 f = cyskalyr::normalizeOr(forward, cyskalyr::Vec3::forward(), kMinNormalizeLength);
    const cyskalyr::Vec3 u = cyskalyr::normalizeOr(up, cyskalyr::Vec3::up(), kMinNormalizeLength);
    const cyskalyr::Mat3 basis = cyskalyr::lookBasis(f, u);
    forward_ = basis.c0;
    right_ = basis.c1;
    up_ = basis.c2;
}

void Camera::setPerspective(f32 fovYRadians, u32 viewportWidth, u32 viewportHeight,
                            f32 nearPlane) noexcept {
    fovYRadians_ = std::clamp(fovYRadians, 0.05f, 3.0f);
    viewportWidth_ = std::max(1u, viewportWidth);
    viewportHeight_ = std::max(1u, viewportHeight);
    nearPlane_ = std::max(1e-4f, nearPlane);
}

void Camera::beginFrame(u32 frameIndex) noexcept {
    const cyskalyr::Mat4 curVpNoJitter = viewProjectionMatrix(false);
    if (!hasPrevFrame_) {
        prevWorldPos_ = worldPos_;
        prevJitter_ = {0.0f, 0.0f};
        prevViewProj_ = curVpNoJitter;
        hasPrevFrame_ = true;
    } else {
        prevWorldPos_ = lastFrameWorldPos_;
        prevViewProj_ = lastFrameViewProj_;
        prevJitter_ = curJitter_;
    }
    lastFrameWorldPos_ = worldPos_;
    lastFrameViewProj_ = curVpNoJitter;
    frameIndex_ = frameIndex;
    curJitter_ = jitterEnabled_ ? haltonJitterNdc(frameIndex, viewportWidth_, viewportHeight_)
                                : cyskalyr::Vec2{0.0f, 0.0f};
}

f32 Camera::projectionScale() const noexcept {
    return static_cast<f32>(viewportHeight_) / (2.0f * cyskalyr::tan(fovYRadians_ * 0.5f));
}

cyskalyr::Vec2 Camera::haltonJitterNdc(u32 frameIndex, u32 width, u32 height) noexcept {
    const u32 idx = (frameIndex % 16u) + 1u;
    const f32 jx = (cyskalyr::halton(idx, 2u) - 0.5f) * 2.0f / static_cast<f32>(std::max(1u, width));
    const f32 jy = (cyskalyr::halton(idx, 3u) - 0.5f) * 2.0f / static_cast<f32>(std::max(1u, height));
    return {jx, jy};
}

cyskalyr::Mat4 Camera::viewMatrix() const noexcept {
    // View space is the camera's own frame (+X forward, +Y right, +Z up) and the camera sits at the
    // camera-relative origin: the view matrix is the inverse of the rotation (forward, right, up).
    return cyskalyr::Mat4::fromRows({forward_, 0.0f}, {right_, 0.0f}, {up_, 0.0f},
                                    {0.0f, 0.0f, 0.0f, 1.0f});
}

cyskalyr::Mat4 Camera::projectionMatrix(bool applyJitter) const noexcept {
    const f32 aspect =
        static_cast<f32>(viewportWidth_) / static_cast<f32>(std::max(1u, viewportHeight_));
    // Infinite reversed depth (near -> 1, infinity -> 0) in Vulkan's native clip space (+Y down).
    cyskalyr::Mat4 p = cyskalyr::perspectiveReversedZ(fovYRadians_, aspect, nearPlane_,
                                                      cyskalyr::ClipSpaceY::Down);
    if (applyJitter && jitterEnabled_) {
        // clip.w = view.X: these terms move NDC by (-jitter.x, -jitter.y), as before.
        p.at(0, 0) = -curJitter_.x;
        p.at(1, 0) = -curJitter_.y;
    }
    return p;
}

cyskalyr::Mat4 Camera::viewProjectionMatrix(bool applyJitter) const noexcept {
    return projectionMatrix(applyJitter) * viewMatrix();
}

cyskalyr::Frustum Camera::extractFrustumPlanes() const noexcept {
    // Left, Right, Bottom, Top, Near (reversed depth: z <= w), Far (z >= 0; degenerate when infinite)
    return cyskalyr::Frustum::fromViewProjection(viewProjectionMatrix(false));
}

GpuCameraData Camera::buildGpuData(u32 hizMipCount) const noexcept {
    GpuCameraData data{};
    data.view = viewMatrix();
    data.proj = projectionMatrix(true);
    data.viewProj = data.proj * data.view;
    // A singular view-projection keeps the former fallback: the identity.
    const auto inverse = cyskalyr::tryInverse(data.viewProj);
    data.invViewProj = inverse ? inverse.value() : cyskalyr::Mat4::identity();
    // Both prevViewProj and viewProjNoJitter are jitter-free: motion vectors must not contain the
    // TAA sub-pixel offset (viewProj itself stays jittered for rasterization/reconstruction).
    data.viewProjNoJitter = viewProjectionMatrix(false);
    data.prevViewProj = hasPrevFrame_ ? prevViewProj_ : data.viewProjNoJitter;

    const auto frustum = extractFrustumPlanes();
    for (int i = 0; i < 6; ++i) {
        data.frustumPlanes[i] = {frustum.planes[i].normal, frustum.planes[i].d};
    }

    const cyskalyr::Vec3 delta = cyskalyr::toCameraRelative(prevWorldPos_, worldPos_);
    data.cameraDeltaAndNear = {delta.x, delta.y, delta.z, nearPlane_};
    data.viewportAndInv = {
        static_cast<f32>(viewportWidth_),
        static_cast<f32>(viewportHeight_),
        1.0f / static_cast<f32>(std::max(1u, viewportWidth_)),
        1.0f / static_cast<f32>(std::max(1u, viewportHeight_)),
    };
    data.jitterCurPrev = {curJitter_.x, curJitter_.y, prevJitter_.x, prevJitter_.y};
    data.frameIndex = frameIndex_;
    data.hizMipCount = std::max(1u, hizMipCount);
    data.textureGradScale = textureGradScale_;
    return data;
}

} // namespace cyveyl::scene
