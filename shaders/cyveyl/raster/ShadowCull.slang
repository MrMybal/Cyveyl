// Lists the cluster tasks of the scene in the shadow maps they can shadow (ShadowCasters.slang).
import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"
#include "cyveyl/raster/ShadowCasters.slang"

struct ShadowCullPush {
    ShadowCasterParams* params;
};

[[vk::push_constant]]
ConstantBuffer<ShadowCullPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csShadowCull(uint3 tid : SV_DispatchThreadID) {
    ShadowCasterParams* p = pc.params;
    uint taskCount = clusterTaskCount(p.tasks, p.taskCount); // known by the GPU only
    for (uint t = tid.x; t < taskCount; t += p.taskStride) {
        GpuClusterTask task = p.tasks[t];
        uint caster =
            materialShadowCaster(p.materials + p.instances[task.instanceIndex].materialIndex);
        if (caster == kShadowCasterNone) {
            continue;
        }
        cyprisme::gpu::GpuMeshlet m = p.meshes[task.meshIndex].meshlets[task.meshletIndex];
        listShadowCluster(p, p.drawnViews, t,
                          shadowClusterSphere(p.instances[task.instanceIndex].modelMatrix, m),
                          p.testCutouts != 0u && caster == kShadowCasterTested);
    }
}
