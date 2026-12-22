import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
#include "cyveyl/common/SceneData.slang"

struct ShadowPushConstants {
    Mat4Col lightViewProj;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    uint taskCount;
    uint casters; // kCasters...
    GpuMaterial* materials;
};

static const uint kCastersWhole = 0u;  // materials that need no test per pixel
static const uint kCastersTested = 1u; // the others: vsShadowDepthTested, fsShadowDepthTested
static const uint kCastersAll = 2u;    // both, not tested (the pipeline of the tests is missing)
static const uint kCastersMassive = 4u; // bit: `instances` holds GpuShadowInstance, not GpuInstanceData

[[vk::push_constant]]
ConstantBuffer<ShadowPushConstants> shadowPc;

// Coarse per-cluster classification against the light frustum. Only applied to orthographic
// (directional / CSM) projections where clip.w == 1: the bounding sphere is tested against the
// [-1, 1] XY box and the far plane of the Reversed-Z [0, 1] depth slab. Perspective (local light)
// projections are left to hardware clipping.
static const uint kClusterInside = 0u;
static const uint kClusterOutside = 1u;
// Entirely in front of the light near plane (depth > 1): still an occluder for the whole slab.
// Without depth clamp it would be clipped away, so its vertices are flattened onto the near
// plane ("pancaking"). Exact because the whole cluster is in front: a cluster that only crosses
// the plane is left to the clipper, a per-vertex clamp would bend its triangles (a ground quad
// larger than the caster range would get a wrong depth everywhere).
static const uint kClusterPancake = 2u;

uint classifyClusterInOrthoLightFrustum(float3 centerCamRel, float radius) {
    Mat4Col vp = shadowPc.lightViewProj;
    bool isOrtho = abs(vp.c0.w) < 1e-6 && abs(vp.c1.w) < 1e-6 && abs(vp.c2.w) < 1e-6 &&
                   abs(vp.c3.w - 1.0) < 1e-6;
    if (!isOrtho) {
        return kClusterInside;
    }
    float4 c = mulMat4(vp, float4(centerCamRel, 1.0));
    float sx = length(float3(vp.c0.x, vp.c1.x, vp.c2.x));
    float sy = length(float3(vp.c0.y, vp.c1.y, vp.c2.y));
    float sz = length(float3(vp.c0.z, vp.c1.z, vp.c2.z));
    float rx = radius * sx;
    float ry = radius * sy;
    float rz = radius * sz;
    if (abs(c.x) > 1.0 + rx || abs(c.y) > 1.0 + ry || c.z < -rz) {
        return kClusterOutside;
    }
    return (c.z - rz > 1.0) ? kClusterPancake : kClusterInside;
}

static const float4 kShadowNoTriangle = float4(0.0, 0.0, -2.0, 1.0);

// Vertex-less shadow depth pass rendering all meshlet triangles into a shadow map tile.
// Issued as ONE instanced draw per cascade / local light: draw(124 * 3, taskCount, 0, 0), the
// instance index selects the cluster task (firstInstance must be 0).
float4 shadowVertex(uint vertexId, uint instanceId, out GpuMeshHeader mesh, out uint globalVert,
                    out uint materialIndex) {
    mesh = (GpuMeshHeader)0;
    globalVert = 0u;
    materialIndex = 0u;
    if (instanceId >= shadowPc.taskCount) {
        return kShadowNoTriangle;
    }
    GpuClusterTask task = shadowPc.tasks[instanceId];
    Mat4Col modelMatrix;
    if ((shadowPc.casters & kCastersMassive) != 0u) {
        GpuShadowInstance* massive = (GpuShadowInstance*)shadowPc.instances;
        modelMatrix = massive[task.instanceIndex].modelMatrix;
        materialIndex = massive[task.instanceIndex].materialIndex;
    } else {
        modelMatrix = shadowPc.instances[task.instanceIndex].modelMatrix;
        materialIndex = shadowPc.instances[task.instanceIndex].materialIndex;
    }
    uint casters = shadowPc.casters & ~kCastersMassive;
    uint caster = materialShadowCaster(shadowPc.materials + materialIndex);
    if (caster == kShadowCasterNone ||
        (casters != kCastersAll && (caster == kShadowCasterTested) != (casters == kCastersTested))) {
        return kShadowNoTriangle;
    }
    mesh = shadowPc.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;
    if (localTriIdx >= m.triangleCount) {
        return kShadowNoTriangle;
    }

    float3 centerCamRel = mulMat4Point(modelMatrix, m.boundingSphere.xyz);
    float maxScale = max(length(modelMatrix.c0.xyz),
                         max(length(modelMatrix.c1.xyz), length(modelMatrix.c2.xyz)));
    uint clusterClass =
        classifyClusterInOrthoLightFrustum(centerCamRel, m.boundingSphere.w * maxScale);
    if (clusterClass == kClusterOutside) {
        return kShadowNoTriangle;
    }

    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + triCorner);
    globalVert = mesh.meshletVertices[m.vertexOffset + localVert];

    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 camRelPos = mulMat4Point(modelMatrix, localPos);
    float4 clip = mulMat4(shadowPc.lightViewProj, float4(camRelPos, 1.0));
    if (clusterClass == kClusterPancake) {
        clip.z = clip.w; // on the near plane (reversed-Z depth 1)
    }
    return clip;
}

[shader("vertex")]
float4 vsShadowDepth(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
    : SV_Position {
    GpuMeshHeader mesh;
    uint globalVert;
    uint materialIndex;
    return shadowVertex(vertexId, instanceId, mesh, globalVert, materialIndex);
}

[shader("fragment")]
void fsShadowDepth() {}

struct ShadowTestedVsOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint materialIndex : TEXCOORD1;
};

[shader("vertex")]
ShadowTestedVsOut vsShadowDepthTested(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID) {
    ShadowTestedVsOut o;
    GpuMeshHeader mesh;
    uint globalVert;
    o.position = shadowVertex(vertexId, instanceId, mesh, globalVert, o.materialIndex);
    o.uv = (o.position.z < -1.0) ? float2(0.0) : decodeMeshVertexUv0(mesh, globalVert);
    return o;
}

[shader("fragment")]
void fsShadowDepthTested(ShadowTestedVsOut input) {
    if (!materialShadowsAt(shadowPc.materials + input.materialIndex, input.uv)) {
        discard;
    }
}
