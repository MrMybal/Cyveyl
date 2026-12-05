import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"

struct DagCutParams {
    cyprisme::gpu::GpuDagNode* dagNodes;
    cyprisme::gpu::GpuClusterGroup* dagGroups;
    uint* residentPageMask;       // 1 = resident, 0 = not resident
    uint* outSelectedGroupIds;    // output: DAG node (= cluster) indices of the cut
    uint* outSelectedCount;       // atomic counter of selected clusters
    uint* outRequestedPageFlags;  // per-page atomic flag requesting non-resident pages
    float4 cameraLocalAndScale;   // xyz = camera position in mesh-local space, w = projectionScale
    float maxErrorPixels;
    float nearDistance;
    uint dagNodeCount;
    uint pageCount;
};

struct DagCutPush {
    DagCutParams* params;
};

[[vk::push_constant]]
ConstantBuffer<DagCutPush> pc;

// Same value as cyprisme::gpu::computeProjectedErrorPixelsGpu (CyprismeCulling.slang) and the
// CPU computeProjectedErrorPixels (DagSelector.cpp).
float computeNodeProjectedError(float4 sphere, float error, float3 camLocal, float projScale,
                                float nearDist) {
    if (error <= 0.0) {
        return 0.0;
    }
    if (error >= 1.0e30) {
        return 1.0e30;
    }
    float dist = max(length(sphere.xyz - camLocal) - sphere.w, nearDist);
    return (error / dist) * projScale;
}

// GPU Virtualized Cluster DAG Cut Selection (crack-free LOD cut + streaming page feedback).
// A Cyprisme DAG node IS a cluster (childOffset = its meshlet in its page, childCount = 1): there
// are no child nodes to walk. The hierarchy only lives in the node's two error bounds, and the
// cut is the flat predicate of cyprisme::gpu::isDagNodeInCut / visitDagNode, evaluated on every
// node exactly like the CPU selectDagCut: own error acceptable AND parent error too high.
[shader("compute")]
[numthreads(64, 1, 1)]
void csDagCutSelect(uint3 tid : SV_DispatchThreadID) {
    DagCutParams p = pc.params[0];
    uint nodeIdx = tid.x;
    if (nodeIdx >= p.dagNodeCount) {
        return;
    }

    cyprisme::gpu::GpuDagNode node = p.dagNodes[nodeIdx];
    float3 camLocal = p.cameraLocalAndScale.xyz;
    float projScale = p.cameraLocalAndScale.w;

    float nodeErrPx = computeNodeProjectedError(node.boundingSphere, node.error, camLocal,
                                                projScale, p.nearDistance);
    if (!(nodeErrPx <= p.maxErrorPixels)) {
        return; // too coarse: its finer clusters carry the cut
    }
    float parentErrPx = computeNodeProjectedError(node.parentBoundingSphere, node.parentError,
                                                  camLocal, projScale, p.nearDistance);
    if (!(parentErrPx > p.maxErrorPixels)) {
        return; // a coarser cluster is already fine enough
    }

    // In the cut: emit it when its page is resident, request the page otherwise (as on the CPU,
    // no coarser cluster is emitted in its place).
    if (node.pageIndex >= p.pageCount) {
        return; // outside the residency mask: not resident, nothing to request
    }
    if (p.residentPageMask[node.pageIndex] == 0u) {
        uint prev = 0u;
        InterlockedMax(p.outRequestedPageFlags[node.pageIndex], 1u, prev);
        return;
    }

    uint outIdx = 0u;
    InterlockedAdd(p.outSelectedCount[0], 1u, outIdx);
    p.outSelectedGroupIds[outIdx] = nodeIdx;
}
