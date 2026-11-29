#include "cyveyl/scene/Camera.h"

#include <algorithm>
#include <cmath>

namespace cyveyl::scene {

namespace {

f32 halton(u32 index, u32 base) noexcept {
    f32 f = 1.0f;
    f32 r = 0.0f;
    u32 i = index;
    while (i > 0u) {
        f /= static_cast<f32>(base);
        r += f * static_cast<f32>(i % base);
        i /= base;
    }
    return r;
}

cyprisme::Mat4 invertMat4(const cyprisme::Mat4& m) noexcept {
    const f32* a = m.m;
    f32 inv[16]{};

    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] +
             a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] -
             a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] +
             a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] -
              a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] -
             a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] +
             a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] -
             a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] +
              a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] +
             a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] -
             a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] +
              a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] -
              a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] -
             a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] +
             a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] -
              a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] +
              a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

    const f32 det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if (std::abs(det) < 1e-20f) {
        return cyprisme::Mat4::identity();
    }
    const f32 invDet = 1.0f / det;
    cyprisme::Mat4 out{};
    for (int i = 0; i < 16; ++i) {
        out.m[i] = inv[i] * invDet;
    }
    return out;
}

cyprisme::Vec4 normalizePlane(const cyprisme::Vec4& p) noexcept {
    const f32 len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
    if (len < 1e-12f) {
        // Infinite plane (e.g. infinite Reversed-Z far plane): always satisfied if p.w >= 0
        return {0.0f, 0.0f, 0.0f, (p.w >= 0.0f) ? 1.0f : -1.0f};
    }
    const f32 invLen = 1.0f / len;
    return {p.x * invLen, p.y * invLen, p.z * invLen, p.w * invLen};
}

} // namespace

void Camera::setWorldPosition(const cyprisme::WorldPos& pos) noexcept {
    worldPos_ = pos;
}

void Camera::setSectorPosition(const cyprisme::SectorCoord& coord, f64 sectorSize) noexcept {
    worldPos_ = cyprisme::sectorToWorldPos(coord, sectorSize);
}

void Camera::lookAt(const cyprisme::WorldPos& eye, const cyprisme::WorldPos& target,
                    const cyprisme::Vec3& up) noexcept {
    worldPos_ = eye;
    const cyprisme::Vec3 dir = cyprisme::toCameraRelative(target, eye);
    setOrientation(dir, up);
}

void Camera::setOrientation(const cyprisme::Vec3& forward, const cyprisme::Vec3& up) noexcept {
    forward_ = cyprisme::normalizeSafe(forward, {0.0f, 0.0f, -1.0f});
    cyprisme::Vec3 upN = cyprisme::normalizeSafe(up, {0.0f, 1.0f, 0.0f});
    if (std::abs(cyprisme::dot(forward_, upN)) > 0.999f) {
        upN = (std::abs(forward_.y) < 0.9f) ? cyprisme::Vec3{0.0f, 1.0f, 0.0f}
                                            : cyprisme::Vec3{1.0f, 0.0f, 0.0f};
    }
    right_ = cyprisme::normalizeSafe(cyprisme::cross(forward_, upN), {1.0f, 0.0f, 0.0f});
    up_ = cyprisme::normalizeSafe(cyprisme::cross(right_, forward_), {0.0f, 1.0f, 0.0f});
}

void Camera::setPerspective(f32 fovYRadians, u32 viewportWidth, u32 viewportHeight,
                            f32 nearPlane) noexcept {
    fovYRadians_ = std::clamp(fovYRadians, 0.05f, 3.0f);
    viewportWidth_ = std::max(1u, viewportWidth);
    viewportHeight_ = std::max(1u, viewportHeight);
    nearPlane_ = std::max(1e-4f, nearPlane);
}

void Camera::beginFrame(u32 frameIndex) noexcept {
    const cyprisme::Mat4 curVpNoJitter = viewProjectionMatrix(false);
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
                                : cyprisme::Vec2{0.0f, 0.0f};
}

f32 Camera::projectionScale() const noexcept {
    return static_cast<f32>(viewportHeight_) / (2.0f * std::tan(fovYRadians_ * 0.5f));
}

cyprisme::Vec2 Camera::haltonJitterNdc(u32 frameIndex, u32 width, u32 height) noexcept {
    const u32 idx = (frameIndex % 16u) + 1u;
    const f32 jx = (halton(idx, 2u) - 0.5f) * 2.0f / static_cast<f32>(std::max(1u, width));
    const f32 jy = (halton(idx, 3u) - 0.5f) * 2.0f / static_cast<f32>(std::max(1u, height));
    return {jx, jy};
}

cyprisme::Mat4 Camera::viewMatrix() const noexcept {
    // Camera-relative right-handed view matrix (camera sits at origin (0,0,0), looks down -Z)
    cyprisme::Mat4 v{};
    v.at(0, 0) = right_.x;
    v.at(1, 0) = right_.y;
    v.at(2, 0) = right_.z;
    v.at(3, 0) = 0.0f;

    v.at(0, 1) = up_.x;
    v.at(1, 1) = up_.y;
    v.at(2, 1) = up_.z;
    v.at(3, 1) = 0.0f;

    v.at(0, 2) = -forward_.x;
    v.at(1, 2) = -forward_.y;
    v.at(2, 2) = -forward_.z;
    v.at(3, 2) = 0.0f;

    v.at(0, 3) = 0.0f;
    v.at(1, 3) = 0.0f;
    v.at(2, 3) = 0.0f;
    v.at(3, 3) = 1.0f;
    return v;
}

cyprisme::Mat4 Camera::projectionMatrix(bool applyJitter) const noexcept {
    const f32 aspect =
        static_cast<f32>(viewportWidth_) / static_cast<f32>(std::max(1u, viewportHeight_));
    const f32 f = 1.0f / std::tan(fovYRadians_ * 0.5f);

    // Infinite Reversed-Z Vulkan projection (near -> 1.0, far -> 0.0, Y flipped for Vulkan NDC)
    cyprisme::Mat4 p{};
    for (int i = 0; i < 16; ++i) {
        p.m[i] = 0.0f;
    }
    p.at(0, 0) = f / aspect;
    p.at(1, 1) = -f;
    p.at(2, 2) = 0.0f;
    p.at(2, 3) = -1.0f;
    p.at(3, 2) = nearPlane_;
    if (applyJitter && jitterEnabled_) {
        p.at(2, 0) = curJitter_.x;
        p.at(2, 1) = curJitter_.y;
    }
    return p;
}

cyprisme::Mat4 Camera::viewProjectionMatrix(bool applyJitter) const noexcept {
    return cyprisme::multiply(projectionMatrix(applyJitter), viewMatrix());
}

cyprisme::FrustumPlanes Camera::extractFrustumPlanes() const noexcept {
    const cyprisme::Mat4 vp = viewProjectionMatrix(false);
    auto row = [&](int r) -> cyprisme::Vec4 {
        return {vp.at(0, r), vp.at(1, r), vp.at(2, r), vp.at(3, r)};
    };
    const auto r0 = row(0);
    const auto r1 = row(1);
    const auto r2 = row(2);
    const auto r3 = row(3);

    cyprisme::FrustumPlanes frustum{};
    // Left, Right, Bottom, Top, Near (Reversed-Z z <= w), Far (Reversed-Z z >= 0)
    frustum.planes[0] = normalizePlane(r3 + r0);
    frustum.planes[1] = normalizePlane(r3 - r0);
    frustum.planes[2] = normalizePlane(r3 + r1);
    frustum.planes[3] = normalizePlane(r3 - r1);
    frustum.planes[4] = normalizePlane(r3 - r2);
    frustum.planes[5] = normalizePlane(r2);
    return frustum;
}

GpuCameraData Camera::buildGpuData(u32 hizMipCount) const noexcept {
    GpuCameraData data{};
    data.view = viewMatrix();
    data.proj = projectionMatrix(true);
    data.viewProj = cyprisme::multiply(data.proj, data.view);
    data.invViewProj = invertMat4(data.viewProj);
    // Both prevViewProj and viewProjNoJitter are jitter-free: motion vectors must not contain the
    // TAA sub-pixel offset (viewProj itself stays jittered for rasterization/reconstruction).
    data.viewProjNoJitter = viewProjectionMatrix(false);
    data.prevViewProj = hasPrevFrame_ ? prevViewProj_ : data.viewProjNoJitter;

    const auto frustum = extractFrustumPlanes();
    for (int i = 0; i < 6; ++i) {
        data.frustumPlanes[i] = frustum.planes[i];
    }

    const cyprisme::Vec3 delta = cyprisme::toCameraRelative(prevWorldPos_, worldPos_);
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
    return data;
}

} // namespace cyveyl::scene
