import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"

struct DagCutParams {
    cyprisme::gpu::GpuDagNode* dagNodes;
    uint* nodeCreatedByGroup;     // per node: the group that made it from finer clusters
    uint* openableGroupBits;      // 1 bit per group: cyprisme::computeOpenableGroups
    uint* residentPageMask;       // 1 = resident, 0 = not resident
    uint* outSelectedGroupIds;    // output: DAG node (= cluster) indices of the cut
    uint* outSelectedCount;       // atomic counter of selected clusters
    uint* outRequestedPageFlags;  // per-page atomic flag requesting non-resident pages
    uint dagGroupCount;
    uint reserved;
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
// are no child nodes to walk. The cut is the flat predicate of cyprisme::gpu::isDagNodeInResidentCut,
// evaluated on every node, the same clusters as the CPU selectDagCut: a group is opened when it is too
// coarse AND every page it takes is in memory; otherwise its coarse clusters stay (no hole).
bool isGroupOpenable(DagCutParams p, uint group) {
    return (p.openableGroupBits[group >> 5u] & (1u << (group & 31u))) != 0u;
}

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

    float parentErrPx = computeNodeProjectedError(node.parentBoundingSphere, node.parentError,
                                                  camLocal, projScale, p.nearDistance);
    if (!(parentErrPx > p.maxErrorPixels)) {
        return; // a coarser cluster is already fine enough
    }

    // The view needs this cluster, or the finer ones it leads to: its page is requested if it is missing.
    if (node.pageIndex >= p.pageCount) {
        return; // outside the residency mask: not resident, nothing to request
    }
    bool resident = p.residentPageMask[node.pageIndex] != 0u;
    if (!resident) {
        uint prev = 0u;
        InterlockedMax(p.outRequestedPageFlags[node.pageIndex], 1u, prev);
    }

    bool aboveOpenable = node.groupIndex >= p.dagGroupCount || isGroupOpenable(p, node.groupIndex);
    if (!aboveOpenable || !resident) {
        return; // a coarser cluster stands for it
    }
    uint below = p.nodeCreatedByGroup[nodeIdx];
    float nodeErrPx = computeNodeProjectedError(node.boundingSphere, node.error, camLocal,
                                                projScale, p.nearDistance);
    if (!(nodeErrPx <= p.maxErrorPixels) && below < p.dagGroupCount && isGroupOpenable(p, below)) {
        return; // too coarse: its finer clusters carry the cut
    }

    uint outIdx = 0u;
    InterlockedAdd(p.outSelectedCount[0], 1u, outIdx);
    p.outSelectedGroupIds[outIdx] = nodeIdx;
}
