#include "cyveyl/scene/GltfSceneLoader.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/io/GltfImporter.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace cyveyl::scene {

namespace {

void decomposeMat4d(const cyprisme::Mat4d& m, cyprisme::WorldPos& outPos,
                    cyprisme::Quat& outRot, cyprisme::Vec3& outScale) noexcept {
    outPos = {m.m[12], m.m[13], m.m[14]};

    cyprisme::Vec3d cx{m.m[0], m.m[1], m.m[2]};
    cyprisme::Vec3d cy{m.m[4], m.m[5], m.m[6]};
    cyprisme::Vec3d cz{m.m[8], m.m[9], m.m[10]};

    const f64 sx = cyprisme::length(cx);
    const f64 sy = cyprisme::length(cy);
    f64 sz = cyprisme::length(cz);

    const f64 det = cyprisme::dot(cyprisme::cross(cx, cy), cz);
    if (det < 0.0) {
        sz = -sz;
    }

    outScale = {
        static_cast<f32>(sx > 1e-12 ? sx : 1.0),
        static_cast<f32>(sy > 1e-12 ? sy : 1.0),
        static_cast<f32>(std::abs(sz) > 1e-12 ? sz : 1.0),
    };

    const cyprisme::Vec3d r0 = sx > 1e-12 ? cx / sx : cyprisme::Vec3d{1.0, 0.0, 0.0};
    const cyprisme::Vec3d r1 = sy > 1e-12 ? cy / sy : cyprisme::Vec3d{0.0, 1.0, 0.0};
    const cyprisme::Vec3d r2 = std::abs(sz) > 1e-12 ? cz / sz : cyprisme::Vec3d{0.0, 0.0, 1.0};

    // Convert 3x3 column-major rotation matrix [r0 r1 r2] to quaternion
    const f64 m00 = r0.x, m01 = r1.x, m02 = r2.x;
    const f64 m10 = r0.y, m11 = r1.y, m12 = r2.y;
    const f64 m20 = r0.z, m21 = r1.z, m22 = r2.z;
    const f64 trace = m00 + m11 + m22;

    f64 qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    if (trace > 0.0) {
        const f64 s = 0.5 / std::sqrt(trace + 1.0);
        qw = 0.25 / s;
        qx = (m21 - m12) * s;
        qy = (m02 - m20) * s;
        qz = (m10 - m01) * s;
    } else if (m00 > m11 && m00 > m22) {
        const f64 s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + m00 - m11 - m22));
        qw = (m21 - m12) / s;
        qx = 0.25 * s;
        qy = (m01 + m10) / s;
        qz = (m02 + m20) / s;
    } else if (m11 > m22) {
        const f64 s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + m11 - m00 - m22));
        qw = (m02 - m20) / s;
        qx = (m01 + m10) / s;
        qy = 0.25 * s;
        qz = (m12 + m21) / s;
    } else {
        const f64 s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + m22 - m00 - m11));
        qw = (m10 - m01) / s;
        qx = (m02 + m20) / s;
        qy = (m12 + m21) / s;
        qz = 0.25 * s;
    }

    outRot = cyprisme::normalizeQuat({static_cast<f32>(qx), static_cast<f32>(qy),
                                      static_cast<f32>(qz), static_cast<f32>(qw)});
}

Result<LoadedGltfScene> cookAndUploadGltf(const cyprisme::GltfImportResult& imported,
                                          GpuScene& scene, const GltfLoadOptions& options) {
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = options.buildClusterDag;
    cookCfg.buildRtMetadata = options.buildRtMetadata;

    LoadedGltfScene out{};
    cyprisme::WorldPos bMin{std::numeric_limits<f64>::max(), std::numeric_limits<f64>::max(),
                            std::numeric_limits<f64>::max()};
    cyprisme::WorldPos bMax{-std::numeric_limits<f64>::max(), -std::numeric_limits<f64>::max(),
                            -std::numeric_limits<f64>::max()};
    bool hasBounds = false;

    auto expandBounds = [&](const cyprisme::RawMesh& rm, const cyprisme::Mat4d& xf) {
        for (const auto& p : rm.positions) {
            const cyprisme::Vec3d wp = cyprisme::transformPoint(xf, p);
            const f64 wx = options.worldOrigin.x + wp.x;
            const f64 wy = options.worldOrigin.y + wp.y;
            const f64 wz = options.worldOrigin.z + wp.z;
            bMin.x = std::min(bMin.x, wx);
            bMin.y = std::min(bMin.y, wy);
            bMin.z = std::min(bMin.z, wz);
            bMax.x = std::max(bMax.x, wx);
            bMax.y = std::max(bMax.y, wy);
            bMax.z = std::max(bMax.z, wz);
            hasBounds = true;
        }
    };

    auto pickMaterialIndex = [&](const cyprisme::RawMesh& rm, usize meshIdx) -> u32 {
        if (options.overrideMaterialIndex != kInvalidBindlessIndex) {
            return options.overrideMaterialIndex;
        }
        MaterialBuilder mb{};
        // Assign subtle deterministic OpenPBR color variation when glTF lacks baked colors
        static constexpr f32 kPalette[6][3] = {
            {0.78f, 0.78f, 0.80f}, {0.82f, 0.36f, 0.24f}, {0.26f, 0.62f, 0.78f},
            {0.85f, 0.68f, 0.28f}, {0.34f, 0.72f, 0.42f}, {0.65f, 0.42f, 0.76f},
        };
        const auto& col = kPalette[meshIdx % 6u];
        mb.baseColor(col[0], col[1], col[2]).roughness(0.45f).metallic(0.05f);
        if (!rm.materials.empty()) {
            mb.flags(rm.materials[0].flags);
            mb.alphaCutoff(rm.materials[0].alphaCutoff);
        }
        const u32 matIdx = scene.addMaterial(mb.build());
        out.materials.push_back(matIdx);
        return matIdx;
    };

    if (options.mergeMeshes || imported.meshes.empty()) {
        if (imported.mergedMesh.positions.empty() || imported.mergedMesh.indices.empty()) {
            return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument,
                                                  "glTF contains no triangle geometry");
        }
        auto cookRes = cyprisme::cookMesh(imported.mergedMesh, cookCfg);
        if (!cookRes) {
            return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument,
                                                  "Cyprisme failed to cook merged glTF mesh");
        }
        auto asset = std::move(cookRes.takeValue().asset);
        auto meshRes = scene.uploadAsset(asset, "GltfMergedMesh");
        if (!meshRes) {
            return meshRes.status();
        }
        const u32 matIdx = pickMaterialIndex(imported.mergedMesh, 0u);
        auto instRes = scene.addInstance(
            {meshRes.value(), options.worldOrigin, cyprisme::Quat::identity(), {1, 1, 1}, matIdx});
        if (!instRes) {
            return instRes.status();
        }
        expandBounds(imported.mergedMesh, cyprisme::Mat4d::identity());
        out.meshes.push_back(meshRes.value());
        out.instances.push_back(instRes.value());
        out.totalTriangles += static_cast<u32>(imported.mergedMesh.indices.size() / 3u);
        for (const auto& p : asset.pages) {
            out.totalMeshlets += static_cast<u32>(p.meshlets.size());
        }
    } else {
        for (usize i = 0; i < imported.meshes.size(); ++i) {
            const auto& gm = imported.meshes[i];
            if (gm.mesh.positions.empty() || gm.mesh.indices.empty()) {
                continue;
            }
            auto cookRes = cyprisme::cookMesh(gm.mesh, cookCfg);
            if (!cookRes) {
                return Result<LoadedGltfScene>::error(
                    StatusCode::InvalidArgument,
                    "Cyprisme failed to cook glTF mesh '" + gm.name + "'");
            }
            auto asset = std::move(cookRes.takeValue().asset);
            const std::string debugName =
                gm.name.empty() ? ("GltfMesh_" + std::to_string(i)) : gm.name;
            auto meshRes = scene.uploadAsset(asset, debugName);
            if (!meshRes) {
                return meshRes.status();
            }

            cyprisme::WorldPos localPos{};
            cyprisme::Quat rot{};
            cyprisme::Vec3 scale{1.0f, 1.0f, 1.0f};
            decomposeMat4d(gm.worldTransform, localPos, rot, scale);
            const cyprisme::WorldPos finalPos{
                options.worldOrigin.x + localPos.x,
                options.worldOrigin.y + localPos.y,
                options.worldOrigin.z + localPos.z,
            };

            const u32 matIdx = pickMaterialIndex(gm.mesh, i);
            auto instRes = scene.addInstance({meshRes.value(), finalPos, rot, scale, matIdx});
            if (!instRes) {
                return instRes.status();
            }

            expandBounds(gm.mesh, gm.worldTransform);
            out.meshes.push_back(meshRes.value());
            out.instances.push_back(instRes.value());
            out.totalTriangles += static_cast<u32>(gm.mesh.indices.size() / 3u);
            for (const auto& p : asset.pages) {
                out.totalMeshlets += static_cast<u32>(p.meshlets.size());
            }
        }
    }

    if (out.instances.empty()) {
        return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument,
                                              "glTF contained no renderable mesh instances");
    }

    if (hasBounds) {
        out.boundsMin = bMin;
        out.boundsMax = bMax;
        out.boundsCenter = {
            0.5 * (bMin.x + bMax.x),
            0.5 * (bMin.y + bMax.y),
            0.5 * (bMin.z + bMax.z),
        };
        const cyprisme::Vec3d half{
            0.5 * (bMax.x - bMin.x),
            0.5 * (bMax.y - bMin.y),
            0.5 * (bMax.z - bMin.z),
        };
        out.boundsRadius = std::max(0.1, cyprisme::length(half));
    }
    return out;
}

} // namespace

Result<LoadedGltfScene> GltfSceneLoader::loadFromFile(const std::filesystem::path& path,
                                                      GpuScene& scene,
                                                      const GltfLoadOptions& options) {
    cyprisme::GltfImportOptions importOpts{};
    importOpts.mergeMeshes = options.mergeMeshes;
    importOpts.applyNodeTransforms = options.mergeMeshes;

    auto imp = cyprisme::importGltfFromFile(path.string(), importOpts);
    if (!imp) {
        return Result<LoadedGltfScene>::error(StatusCode::IoError,
                                              "Cyprisme::Gltf failed to import file: " +
                                                  path.string());
    }
    return cookAndUploadGltf(imp.value(), scene, options);
}

Result<LoadedGltfScene> GltfSceneLoader::loadFromMemory(std::span<const u8> glbOrGltfBytes,
                                                        GpuScene& scene,
                                                        const GltfLoadOptions& options) {
    if (glbOrGltfBytes.empty()) {
        return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument, "Empty glTF buffer");
    }
    cyprisme::GltfImportOptions importOpts{};
    importOpts.mergeMeshes = options.mergeMeshes;
    importOpts.applyNodeTransforms = options.mergeMeshes;

    const cyprisme::ByteSpan span{glbOrGltfBytes.data(), glbOrGltfBytes.size()};
    auto imp = cyprisme::importGltfFromMemory(span, importOpts);
    if (!imp) {
        return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument,
                                              "Cyprisme::Gltf failed to parse glTF/GLB memory");
    }
    return cookAndUploadGltf(imp.value(), scene, options);
}

} // namespace cyveyl::scene
