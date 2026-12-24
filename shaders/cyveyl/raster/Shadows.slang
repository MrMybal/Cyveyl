import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
#include "cyveyl/common/SceneData.slang"

#include "cyveyl/raster/ShadowCasters.slang"

// Everything a vertex reads, here rather than in ShadowCasterParams: 128 bytes, the guaranteed size.
struct ShadowDrawPush {
    Mat4Col lightViewProj;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuMaterial* materials;
    GpuShadowInstance* massiveInstances;
    GpuClusterTask* massiveTasks;
    uint* list;   // region of the view; null: no list, the vertex shader sorts
    uint first;   // entry of the first instance: the tested casters go down from there
    uint casters; // kCasters...
};

static const uint kCastersWhole = 0u;  // drawn without a test per pixel
static const uint kCastersTested = 1u; // vsShadowDepthTested, fsShadowDepthTested
static const uint kCastersAll = 2u;    // no list and no pipeline for the tests: all, not tested

[[vk::push_constant]]
ConstantBuffer<ShadowDrawPush> shadowPc;

static const float4 kShadowNoTriangle = float4(0.0, 0.0, -2.0, 1.0);

// The entry of one instance of the draw. Without lists (the culling pipeline is missing) the draw
// has one instance per cluster task and view: those that are not for it draw nothing.
bool shadowEntry(uint instanceId, out uint entry) {
    bool tested = shadowPc.casters == kCastersTested;
    if (shadowPc.list != nullptr) {
        entry = shadowPc.list[tested ? shadowPc.first - instanceId : shadowPc.first + instanceId];
        return true;
    }
    entry = instanceId;
    if (instanceId >= clusterTaskCount(shadowPc.tasks, 0xFFFFFFFFu)) {
        return false; // the draw is sized on what the CPU knows
    }
    GpuClusterTask task = shadowPc.tasks[instanceId];
    GpuInstanceData* instance = shadowPc.instances + task.instanceIndex;
    uint caster = materialShadowCaster(shadowPc.materials + instance.materialIndex);
    if (caster == kShadowCasterNone || (shadowPc.casters != kCastersAll &&
                                        (caster == kShadowCasterTested) != tested)) {
        return false;
    }
    uint flags;
    float4 sphere = shadowClusterSphere(
        instance.modelMatrix, shadowPc.meshes[task.meshIndex].meshlets[task.meshletIndex]);
    bool taken = shadowViewTakesCluster(shadowPc.lightViewProj, sphere, flags);
    entry |= flags;
    return taken;
}

// Vertex-less shadow depth pass rendering all meshlet triangles into a shadow map tile.
// Issued as ONE instanced draw per cascade / local light, 124 * 3 vertices per cluster.
float4 shadowVertex(uint vertexId, uint instanceId, out GpuMeshHeader mesh, out uint globalVert,
                    out uint materialIndex) {
    mesh = (GpuMeshHeader)0;
    globalVert = 0u;
    materialIndex = 0u;
    uint entry;
    if (!shadowEntry(instanceId, entry)) {
        return kShadowNoTriangle;
    }
    uint taskIndex = entry & kCasterTaskMask;
    GpuClusterTask task;
    Mat4Col modelMatrix;
    if ((entry & kCasterMassive) != 0u) {
        task = shadowPc.massiveTasks[taskIndex];
        modelMatrix = shadowPc.massiveInstances[task.instanceIndex].modelMatrix;
        materialIndex = shadowPc.massiveInstances[task.instanceIndex].materialIndex;
    } else {
        task = shadowPc.tasks[taskIndex];
        modelMatrix = shadowPc.instances[task.instanceIndex].modelMatrix;
        materialIndex = shadowPc.instances[task.instanceIndex].materialIndex;
    }
    mesh = shadowPc.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;
    if (localTriIdx >= m.triangleCount) {
        return kShadowNoTriangle;
    }
    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + triCorner);
    globalVert = mesh.meshletVertices[m.vertexOffset + localVert];

    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 camRelPos = mulMat4Point(modelMatrix, localPos);
    float4 clip = mulMat4(shadowPc.lightViewProj, float4(camRelPos, 1.0));
    if ((entry & kCasterPancake) != 0u) {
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
