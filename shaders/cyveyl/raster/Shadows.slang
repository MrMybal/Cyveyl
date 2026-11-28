import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"

struct ShadowPushConstants {
    Mat4Col lightViewProj;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    uint taskCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<ShadowPushConstants> shadowPc;

// Vertex-less shadow depth pass rendering all meshlet triangles into directional shadow map
[shader("vertex")]
float4 vsShadowDepth(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation)
    : SV_Position {
    GpuClusterTask task = shadowPc.tasks[instanceId];
    GpuInstanceData inst = shadowPc.instances[task.instanceIndex];
    GpuMeshHeader mesh = shadowPc.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;
    if (localTriIdx >= m.triangleCount) {
        return float4(0.0, 0.0, -2.0, 1.0);
    }

    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + triCorner);
    uint globalVert = mesh.meshletVertices[m.vertexOffset + localVert];

    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 camRelPos = mulMat4Point(inst.modelMatrix, localPos);
    return mulMat4(shadowPc.lightViewProj, float4(camRelPos, 1.0));
}

[shader("fragment")]
void fsShadowDepth() {}
