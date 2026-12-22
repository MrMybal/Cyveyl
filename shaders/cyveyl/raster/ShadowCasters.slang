#ifndef CYVEYL_RASTER_SHADOW_CASTERS_SLANG
#define CYVEYL_RASTER_SHADOW_CASTERS_SLANG

// The clusters of each shadow map of the frame. A compute pass (ShadowCull.slang for the cluster
// tasks of the scene, csMassiveShadowCull for the massive batches) tests every cluster once
// against every light view and lists it in those it can shadow; the maps draw their list with one
// indirect draw (Shadows.slang).
// Functions take a pointer to the parameters: a copy would load the eight matrices.
#include "cyveyl/common/SceneData.slang"
import cyveyl.raster.ShadowCommon;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;

static const uint kMaxShadowViews = 8u; // 4 cascades, then 4 local lights

struct ShadowCasterParams {
    Mat4Col views[kMaxShadowViews];
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    GpuMaterial* materials;
    GpuShadowInstance* massiveInstances;
    GpuClusterTask* massiveTasks;
    // One region of listStride entries per drawn view: the casters drawn whole from its start, those
    // tested per pixel from its end. A cluster is once in a region, which therefore never overflows.
    uint* list;
    VkDrawIndirectCommandGpu* draws; // [2 * view + (tested ? 1 : 0)]
    uint taskCount;
    uint taskStride; // threads of the dispatch: thread t handles tasks t, t + stride, ...
    uint listStride;
    uint drawnViews;   // bit per view: the maps drawn from the lists
    uint massiveViews; // bit per view: the maps that have the massive batches
    uint testCutouts;  // 0: the casters tested per pixel are drawn whole
};

// Entry of a list: the cluster task and two flags
static const uint kCasterMassive = 0x80000000u;
// Entirely in front of the light near plane (depth > 1): still an occluder for the whole slab.
// Without depth clamp it would be clipped away, so its vertices are flattened onto the near
// plane ("pancaking"). Exact because the whole cluster is in front: a cluster that only crosses
// the plane is left to the clipper, a per-vertex clamp would bend its triangles (a ground quad
// larger than the caster range would get a wrong depth everywhere).
static const uint kCasterPancake = 0x40000000u;
static const uint kCasterTaskMask = 0x3FFFFFFFu;

uint shadowListRegion(ShadowCasterParams* p, uint view) {
    return countbits(p.drawnViews & ((1u << view) - 1u)) * p.listStride;
}

// Bounding sphere of a cluster: camera-relative centre, radius
float4 shadowClusterSphere(Mat4Col modelMatrix, cyprisme::gpu::GpuMeshlet m) {
    float maxScale = max(length(modelMatrix.c0.xyz),
                         max(length(modelMatrix.c1.xyz), length(modelMatrix.c2.xyz)));
    return float4(mulMat4Point(modelMatrix, m.boundingSphere.xyz), m.boundingSphere.w * maxScale);
}

bool shadowViewIsOrtho(Mat4Col vp) {
    return abs(vp.c0.w) < 1e-6 && abs(vp.c1.w) < 1e-6 && abs(vp.c2.w) < 1e-6 &&
           abs(vp.c3.w - 1.0) < 1e-6;
}

// Whether a cluster goes in the map of a view, and with which flag. The perspective views of the
// local lights have no pancaking: in front of their near plane is behind the light.
bool shadowViewTakesCluster(Mat4Col vp, float4 sphere, out uint flags) {
    flags = 0u;
    if (!shadowViewTouchesSphere(vp, sphere.xyz, sphere.w)) {
        return false;
    }
    if (shadowViewIsOrtho(vp)) {
        float z = mulMat4(vp, float4(sphere.xyz, 1.0)).z;
        flags = (z - sphere.w * orthoShadowDepthScale(vp) > 1.0) ? kCasterPancake : 0u;
    }
    return true;
}

// Lists a cluster in the views of `viewMask` that take it. `task`: its index, with kCasterMassive.
void listShadowCluster(ShadowCasterParams* p, uint viewMask, uint task, float4 sphere, bool tested) {
    for (uint v = 0u; v < kMaxShadowViews; ++v) {
        uint flags;
        if ((viewMask & (1u << v)) == 0u || !shadowViewTakesCluster(p.views[v], sphere, flags)) {
            continue;
        }
        uint slot;
        InterlockedAdd(p.draws[2u * v + (tested ? 1u : 0u)].instanceCount, 1u, slot);
        uint region = shadowListRegion(p, v);
        p.list[region + (tested ? p.listStride - 1u - slot : slot)] = task | flags;
    }
}

#endif // CYVEYL_RASTER_SHADOW_CASTERS_SLANG
