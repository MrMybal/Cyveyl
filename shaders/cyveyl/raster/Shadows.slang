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

// Coarse per-cluster rejection against the light frustum. Only applied to orthographic
// (directional / CSM) projections where clip.w == 1: the bounding sphere is tested against the
// [-1, 1] XY box and the Reversed-Z [0, 1] depth slab. Perspective (local light) projections are
// left to hardware clipping.
bool isClusterOutsideOrthoLightFrustum(float3 centerCamRel, float radius) {
    Mat4Col vp = shadowPc.lightViewProj;
    bool isOrtho = abs(vp.c0.w) < 1e-6 && abs(vp.c1.w) < 1e-6 && abs(vp.c2.w) < 1e-6 &&
                   abs(vp.c3.w - 1.0) < 1e-6;
    if (!isOrtho) {
        return false;
    }
    float4 c = mulMat4(vp, float4(centerCamRel, 1.0));
    float sx = length(float3(vp.c0.x, vp.c1.x, vp.c2.x));
    float sy = length(float3(vp.c0.y, vp.c1.y, vp.c2.y));
    float sz = length(float3(vp.c0.z, vp.c1.z, vp.c2.z));
    float rx = radius * sx;
    float ry = radius * sy;
    float rz = radius * sz;
    return abs(c.x) > 1.0 + rx || abs(c.y) > 1.0 + ry || c.z < -rz || c.z > 1.0 + rz;
}

// Vertex-less shadow depth pass rendering all meshlet triangles into a shadow map tile.
// Issued as ONE instanced draw per cascade / local light: draw(124 * 3, taskCount, 0, 0), the
// instance index selects the cluster task (firstInstance must be 0).
[shader("vertex")]
float4 vsShadowDepth(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
    : SV_Position {
    if (instanceId >= shadowPc.taskCount) {
        return float4(0.0, 0.0, -2.0, 1.0);
    }
    GpuClusterTask task = shadowPc.tasks[instanceId];
    GpuInstanceData inst = shadowPc.instances[task.instanceIndex];
    GpuMeshHeader mesh = shadowPc.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;
    if (localTriIdx >= m.triangleCount) {
        return float4(0.0, 0.0, -2.0, 1.0);
    }

    float3 centerCamRel = mulMat4Point(inst.modelMatrix, m.boundingSphere.xyz);
    float maxScale = max(length(inst.modelMatrix.c0.xyz),
                         max(length(inst.modelMatrix.c1.xyz), length(inst.modelMatrix.c2.xyz)));
    if (isClusterOutsideOrthoLightFrustum(centerCamRel, m.boundingSphere.w * maxScale)) {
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
