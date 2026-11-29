#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/scene/GpuScene.h"
#include "cyveyl/scene/TextureManager.h"

#include <cyprisme/core/Types.h>

#include <filesystem>
#include <span>
#include <vector>

namespace cyveyl::scene {

struct GltfLoadOptions {
    // When false (default), each glTF node mesh becomes its own GPU instance (preserving
    // double-precision world positions and per-object GPU picking IDs).
    bool mergeMeshes = false;
    bool buildClusterDag = true;
    bool buildRtMetadata = true;
    cyprisme::WorldPos worldOrigin{0.0, 0.0, 0.0};
    // If set to a valid material index (< scene.materials().size()), all loaded instances use it;
    // otherwise one OpenPBR material is created per glTF material (shared by every instance using
    // it) from its metallic-roughness factors (baseColorFactor, metallicFactor, roughnessFactor,
    // emissiveFactor + KHR_materials_emissive_strength / ior / transmission / clearcoat / sheen),
    // alpha mode / cutoff and double-sidedness. Each instance uses the material of its dominant
    // primitive. glTF textures are not loaded (PNG/JPEG decoding is not available in Cyveyl).
    u32 overrideMaterialIndex = kInvalidBindlessIndex;
    // Reserved (textures are not decoded yet, see above).
    TextureManager* textureManager = nullptr;
};

struct LoadedGltfScene {
    std::vector<MeshHandle> meshes;
    std::vector<InstanceHandle> instances;
    std::vector<u32> materials;
    cyprisme::WorldPos boundsMin{0.0, 0.0, 0.0};
    cyprisme::WorldPos boundsMax{0.0, 0.0, 0.0};
    cyprisme::WorldPos boundsCenter{0.0, 0.0, 0.0};
    f64 boundsRadius = 1.0;
    u32 totalTriangles = 0u;
    u32 totalMeshlets = 0u;
};

// Optional glTF 2.0 (.gltf / .glb) scene loader built strictly on top of Cyprisme::Gltf + Cyprisme::Cook
// (exported in target Cyveyl::Gltf so Cyveyl::Core remains linked strictly to Cyprisme::Runtime).
// A failed load leaves `scene` unchanged: meshes, instances and materials created by the load are
// rolled back (GpuScene::checkpoint() / rollbackTo()).
class GltfSceneLoader {
public:
    [[nodiscard]] static Result<LoadedGltfScene> loadFromFile(const std::filesystem::path& path,
                                                              GpuScene& scene,
                                                              const GltfLoadOptions& options = {});

    [[nodiscard]] static Result<LoadedGltfScene> loadFromMemory(
        std::span<const u8> glbOrGltfBytes, GpuScene& scene, const GltfLoadOptions& options = {});
};

} // namespace cyveyl::scene
