#ifndef CYVEYL_COMMON_SCENE_DATA_SLANG
#define CYVEYL_COMMON_SCENE_DATA_SLANG

#include "cyprisme/CyprismeShared.slang"

import cyveyl.common.Camera;

// A cluster is drawn where its own error is small enough on screen and that of the coarser
// clusters that replace it is not (cyprisme::gpu::GpuDagNode, in the order of the meshlets).
struct GpuClusterLod {
    float4 sphere;       // of the group that made the cluster: the same for all it made
    float4 parentSphere; // of the group that simplifies it
    float error;
    float parentError;
    uint lodLevel;
    uint pad0;
};

struct GpuMeshHeader {
    cyprisme::gpu::GpuMeshlet* meshlets;
    uint* meshletVertices;
    uint* meshletTriangles;
    uint64_t positionsAddr;
    cyprisme::gpu::GpuVertexAttribQuantized* attributes;
    cyprisme::gpu::GpuDagNode* dagNodes;
    float4 quantOriginPad; // xyz = origin, w = positionMode (0=Float32, 1=Unorm16, 2=Unorm21)
    float4 quantScalePad;  // xyz = scale, w = local bounding sphere radius
    uint meshletCount;
    uint vertexCount;
    uint dagNodeCount;
    uint maxLodLevel;
    // GPU-deformed streams bound by SkeletalRefitPipeline (nullptr = not deformed: the rest-pose
    // attributes / current positions are used).
    float4* deformedNormals;   // xyz = deformed local normal
    uint* deformedTangents;    // deformed local tangent, octahedral SNORM16x2 (tangentOctPacked)
    float4* prevPositions;     // deformed local positions of the previous evaluation
    // Per meshlet, when to draw it (ClusterLod.slang); nullptr: the levels are not chosen
    // per cluster. Also what makes the header 128 bytes in every layout (GpuScene.h static_assert).
    GpuClusterLod* clusterLods;
};

struct GpuInstanceData {
    Mat4Col modelMatrix;
    Mat4Col prevModelMatrix;
    Mat4Col invModelMatrix;
    float4 boundingSphere;
    uint meshIndex;
    uint materialIndex;
    uint flags;
    uint firstClusterTask;
    uint clusterTaskCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GpuClusterTask {
    uint instanceIndex;
    uint meshIndex;
    uint meshletIndex;
    uint lodLevel;
};

// The number of cluster tasks, at most `bound`, the number the CPU knows. The list may have
// been written by the GPU (ClusterLod.slang): its count is in the 16 bytes before its first task.
uint clusterTaskCount(GpuClusterTask* tasks, uint bound) {
    return min(bound, *(uint*)((uint64_t)tasks - 16ull));
}

// An instance of a massive batch in the shadow maps (geometry/MassiveInstancing.slang)
struct GpuShadowInstance {
    Mat4Col modelMatrix;
    uint meshIndex;
    uint materialIndex;
    uint pad0;
    uint pad1;
};

struct GpuVisibleCluster {
    uint instanceIndex;
    uint meshIndex;
    uint meshletIndex;
    uint lodLevel;
};

struct VkDrawIndirectCommandGpu {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

struct VkDrawMeshTasksIndirectCommandGpu {
    uint groupCountX;
    uint groupCountY;
    uint groupCountZ;
};

uint readMeshletTriangleLocalVertex(uint* triBytes, uint byteIndex) {
    return (triBytes[byteIndex >> 2u] >> ((byteIndex & 3u) * 8u)) & 0xFFu;
}

float3 decodeMeshVertexPosition(GpuMeshHeader mesh, uint vertexIndex) {
    uint mode = uint(mesh.quantOriginPad.w + 0.5);
    if (mode == 0u) {
        cyprisme::gpu::GpuPositionFloat4* ptr =
            reinterpret<cyprisme::gpu::GpuPositionFloat4*>(mesh.positionsAddr);
        cyprisme::gpu::GpuPositionFloat4 p = ptr[vertexIndex];
        return float3(p.x, p.y, p.z);
    } else if (mode == 2u) {
        cyprisme::gpu::GpuPositionQuantized21* ptr =
            reinterpret<cyprisme::gpu::GpuPositionQuantized21*>(mesh.positionsAddr);
        return cyprisme::gpu::decodePositionQuantized21(
            ptr[vertexIndex], mesh.quantOriginPad.xyz, mesh.quantScalePad.xyz);
    } else {
        cyprisme::gpu::GpuPositionQuantized* ptr =
            reinterpret<cyprisme::gpu::GpuPositionQuantized*>(mesh.positionsAddr);
        return cyprisme::gpu::decodePositionQuantized16(
            ptr[vertexIndex], mesh.quantOriginPad.xyz, mesh.quantScalePad.xyz);
    }
}

// Local-space position of the previous deformation (skinned meshes) for motion vectors; the
// current position when the mesh is not deformed or did not change since the previous frame.
float3 decodeMeshVertexPrevPosition(GpuMeshHeader mesh, uint vertexIndex) {
    if (mesh.prevPositions != nullptr) {
        return mesh.prevPositions[vertexIndex].xyz;
    }
    return decodeMeshVertexPosition(mesh, vertexIndex);
}

float3 decodeMeshVertexNormal(GpuMeshHeader mesh, uint vertexIndex) {
    if (mesh.deformedNormals != nullptr) {
        return mesh.deformedNormals[vertexIndex].xyz;
    }
    cyprisme::gpu::GpuVertexAttribQuantized a = mesh.attributes[vertexIndex];
    return cyprisme::gpu::decodeOctahedralSnorm16(a.normalOctPacked);
}

// Raw packed octahedral tangent (Cyprisme GpuVertexAttribQuantized::tangentOctPacked, or the
// skinned tangent re-encoded identically, kCyprismeNoTangentPacked preserved).
// The bitangent sign lives in the optional GpuVertexAttribExtra stream which is not exposed in
// GpuMeshHeader: handedness is reconstructed per triangle from the UV orientation instead.
uint decodeMeshVertexTangentPacked(GpuMeshHeader mesh, uint vertexIndex) {
    if (mesh.deformedTangents != nullptr) {
        return mesh.deformedTangents[vertexIndex];
    }
    return mesh.attributes[vertexIndex].tangentOctPacked;
}

float2 decodeMeshVertexUv0(GpuMeshHeader mesh, uint vertexIndex) {
    cyprisme::gpu::GpuVertexAttribQuantized a = mesh.attributes[vertexIndex];
    float u = f16tof32(a.uv0Packed & 0xFFFFu);
    float v = f16tof32((a.uv0Packed >> 16u) & 0xFFFFu);
    return float2(u, v);
}

float3 hashColorFromId(uint id) {
    uint h = id * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float r = float((h >> 0u) & 0xFFu) / 255.0;
    float g = float((h >> 8u) & 0xFFu) / 255.0;
    float b = float((h >> 16u) & 0xFFu) / 255.0;
    return 0.25 + 0.75 * float3(r, g, b);
}

#endif // CYVEYL_COMMON_SCENE_DATA_SLANG
