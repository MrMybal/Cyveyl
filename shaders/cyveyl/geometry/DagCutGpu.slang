import cyveyl.common.Bindless;
import cyveyl.common.Camera;
#include "cyveyl/common/SceneData.slang"

struct DagCutParams {
    cyprisme::gpu::GpuDagNode* dagNodes;
    cyprisme::gpu::GpuClusterGroup* dagGroups;
    uint* residentPageMask;       // 1 = resident, 0 = not resident
    uint* outSelectedGroupIds;    // output selected cluster group indices
    uint* outSelectedCount;       // atomic counter of selected groups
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

float computeNodeProjectedError(float4 sphere, float error, float3 camLocal, float projScale,
                                float nearDist) {
    if (error <= 0.0) {
        return 0.0;
    }
    float dist = max(length(sphere.xyz - camLocal) - sphere.w, nearDist);
    return (error / dist) * projScale;
}

// GPU Virtualized Cluster DAG Cut Selection (crack-free LOD cut + streaming page feedback)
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
    float nodeErrPx = computeNodeProjectedError(node.boundingSphere, node.error, camLocal,
                                                projScale, p.nearDistance);

    // A node's group is on the cut if its parent error exceeds threshold AND its own error is within threshold
    bool parentTooCoarse = (node.parentError >= 1e30) || (parentErrPx > p.maxErrorPixels);
    bool selfFineEnough = (node.childCount == 0u) || (nodeErrPx <= p.maxErrorPixels);

    if (!parentTooCoarse) {
        return;
    }

    bool pageResident = (node.pageIndex < p.pageCount) ? (p.residentPageMask[node.pageIndex] != 0u)
                                                       : true;
    if (!pageResident) {
        if (node.pageIndex < p.pageCount) {
            uint prev = 0u;
            InterlockedMax(p.outRequestedPageFlags[node.pageIndex], 1u, prev);
        }
        return;
    }

    // Check if children want to be expanded but are not yet resident -> keep this node as fallback
    bool childrenNeedFallback = false;
    if (!selfFineEnough && node.childCount > 0u) {
        for (uint c = 0u; c < node.childCount; ++c) {
            uint childIdx = node.childOffset + c;
            if (childIdx < p.dagNodeCount) {
                uint cPage = p.dagNodes[childIdx].pageIndex;
                if (cPage < p.pageCount && p.residentPageMask[cPage] == 0u) {
                    childrenNeedFallback = true;
                    uint prev = 0u;
                    InterlockedMax(p.outRequestedPageFlags[cPage], 1u, prev);
                }
            }
        }
    }

    if (selfFineEnough || childrenNeedFallback) {
        uint outIdx = 0u;
        InterlockedAdd(p.outSelectedCount[0], 1u, outIdx);
        p.outSelectedGroupIds[outIdx] = node.groupIndex;
    }
}
