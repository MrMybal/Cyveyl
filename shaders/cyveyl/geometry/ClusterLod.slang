// Chooses the level of detail of every cluster, on the GPU, before anything reads the cluster
// tasks. The list it writes takes the place of the CPU's for the main view and for every shadow map: a
// surface and its shadow are the same triangles.
//
// The cut is the one of cyprisme::selectDagCut: a cluster is drawn where its own error, projected, is at
// most the tolerance and that of the clusters that replace it is above. All the clusters a group made
// carry the same sphere and error as the ones it replaces, so both sides of every border take the same
// decision: no crack, no hole, no overlap.
#include "cyveyl/common/SceneData.slang"

// Up to 64 meshlets of one instance, or 64 tasks of the CPU's list to keep as they are.
struct GpuClusterChunk {
    uint instanceIndex; // 0xFFFFFFFF: tasks of the CPU's list
    uint first;         // first meshlet of the mesh, or first task
    uint count;
    uint slots; // material slots: own (0xFFFF: all) | also from this one on (0xFFFF: none) << 16
};

struct ClusterLodPush {
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterChunk* chunks;
    GpuClusterTask* cpuTasks;
    GpuClusterTask* outTasks; // the count is 16 bytes before
    uint chunkCount;
    uint groupStride; // groups of the dispatch: group g handles chunks g, g + stride, ...
    uint capacity;    // of outTasks
    float errorScale; // projection scale / tolerance in pixels
};

[[vk::push_constant]]
ConstantBuffer<ClusterLodPush> pc;

// In tolerances: above 1, the error shows. The nearest distance is that of cyprisme::DagViewParams.
float projectedError(Mat4Col modelMatrix, float maxScale, float4 sphere, float error) {
    if (error <= 0.0) {
        return 0.0;
    }
    if (error >= 1.0e30) {
        return 1.0e30; // nothing coarser
    }
    float dist = length(mulMat4Point(modelMatrix, sphere.xyz)) - sphere.w * maxScale;
    return error * maxScale / max(dist, 5.0) * pc.errorScale;
}

void appendTask(GpuClusterTask task) {
    uint* count = (uint*)((uint64_t)pc.outTasks - 16ull);
    uint index = 0u;
    InterlockedAdd(count[0], 1u, index);
    if (index < pc.capacity) {
        pc.outTasks[index] = task;
    }
}

void selectCluster(GpuClusterChunk chunk, uint offset) {
    if (offset >= chunk.count) {
        return;
    }
    uint index = chunk.first + offset;
    if (chunk.instanceIndex == 0xFFFFFFFFu) {
        appendTask(pc.cpuTasks[index]);
        return;
    }
    GpuInstanceData* instance = pc.instances + chunk.instanceIndex;
    GpuMeshHeader* mesh = pc.meshes + instance.meshIndex;
    uint own = chunk.slots & 0xFFFFu;
    if (own != 0xFFFFu) {
        uint from = chunk.slots >> 16u;
        uint slot = mesh.meshlets[index].materialIndex;
        if (slot != own && (from == 0xFFFFu || slot < from)) {
            return;
        }
    }
    GpuClusterLod lod = mesh.clusterLods[index];
    Mat4Col modelMatrix = instance.modelMatrix;
    float maxScale = max(length(modelMatrix.c0.xyz),
                         max(length(modelMatrix.c1.xyz), length(modelMatrix.c2.xyz)));
    if (!(projectedError(modelMatrix, maxScale, lod.parentSphere, lod.parentError) > 1.0) ||
        !(projectedError(modelMatrix, maxScale, lod.sphere, lod.error) <= 1.0)) {
        return;
    }
    GpuClusterTask task;
    task.instanceIndex = chunk.instanceIndex;
    task.meshIndex = instance.meshIndex;
    task.meshletIndex = index;
    task.lodLevel = lod.lodLevel;
    appendTask(task);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterLod(uint3 gid : SV_GroupID, uint3 local : SV_GroupThreadID) {
    for (uint c = gid.x; c < pc.chunkCount; c += pc.groupStride) {
        selectCluster(pc.chunks[c], local.x);
    }
}
