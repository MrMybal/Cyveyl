import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Units;
#include "cyveyl/common/SceneData.slang"
#include "cyveyl/geometry/ClusterCullCommon.slang"
#include "cyveyl/raster/ShadowCasters.slang"

// 32-byte compact instance record (100,000 instances = 3.2 MB uploaded ONCE to GPU VRAM!)
struct CompactInstanceData {
    float3 posOffset;      // offset from batch double-precision LWC origin (cm)
    float scale;
    float yawRad;
    float pitchRad;
    uint materialOverride; // 0xFFFFFFFF = use batch default material
    uint seed;             // per-instance phase for GPU wind sway
};

// 96-byte per-batch GPU descriptor updated once per frame (O(batchCount) CPU cost!)
struct GpuMassiveBatchHeader {
    CompactInstanceData* instances;
    uint instanceCount;
    uint meshIndex;
    float4 batchOriginCamRelAndRadius; // xyz = batch origin (cam-rel), w = mesh local bounding radius (cm)
    float4 prevBatchOriginCamRelAndLod1; // xyz = prev batch origin (cam-rel), w = lod1Distance (cm)
    float4 windAndDist; // x = maxDrawDist (cm), y = windStrength (rad), z = windFreq, w = timeSec
    uint defaultMaterialIndex;
    uint lod0FirstMeshlet;
    uint lod0MeshletCount;
    uint lod1FirstMeshlet;
    uint lod1MeshletCount;
    float prevTimeSec; // time of the previous frame
    uint* lodMeshlets; // meshlet indices: lod0FirstMeshlet and lod1FirstMeshlet are places in it
};

struct MassiveCullPushConstants {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuMassiveBatchHeader* batch;
    GpuInstanceData* outInstances;
    GpuVisibleCluster* outVisibleClusters;
    VkDrawIndirectCommandGpu* outDrawArgs;
    VkDrawMeshTasksIndirectCommandGpu* outMeshArgs;
    uint* outVisibleClusterCount; // [0] = visible clusters (never left above the capacity), [1] = dropped
    uint* outMassiveStats; // kMassiveStat...
    uint baseInstanceOffset;
    uint maxMassiveVisibleInstances;
    uint maxVisibleClusters;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit0=frustum, bit1=normalCone, bit2=hiz
    uint firstInstance; // first batch instance of this dispatch (a batch may need several)
    uint meshGridWidth; // mesh-task grid width (see growMeshTaskGrid)
    // Two-pass culling: where the instances hidden by the previous pyramid go for
    // csMassiveInstanceRetest (null: they stay hidden). [0] = their number, [1..3] =
    // VkDispatchIndirectCommand of the re-test (y = z = 1), then two uints for each: the batch and
    // the instance in it. Every instance of the scene fits.
    uint* hidden;
    uint batchIndex;
    uint retestMaxGroups;
};

[[vk::push_constant]]
ConstantBuffer<MassiveCullPushConstants> pc;

static const uint kHiddenFirst = 4u; // of the list `hidden`

static const uint kMassiveStatProcessed = 0u;
static const uint kMassiveStatVisible = 1u; // drawn, never left above the capacity
static const uint kMassiveStatFrustumOrDistance = 2u;
static const uint kMassiveStatHiz = 3u;
static const uint kMassiveStatDropped = 4u; // visible, beyond the capacity
static const uint kMassiveStatShadow = 5u;
static const uint kMassiveStatShadowDropped = 6u;

bool isMassiveSphereInFrustum(float3 center, float radius, GpuCameraData cam) {
    [unroll]
    for (int i = 0; i < 6; ++i) {
        float4 p = cam.frustumPlanes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

// Instance rotation. Authoring convention (unchanged values): R = Ry(yaw) * Rx(pitch) * Rz(swayZ)
// in the former Y-up axes (yaw about the vertical axis, pitch about the instance right axis,
// sway about the instance forward/back axis). It is built in those axes and conjugated into
// Cyngine axes, R' = M R M^-1 with M: (x, y, z) -> (-z, x, y), so a converted instance keeps
// exactly the same physical orientation. In Cyngine terms yaw rotates about +Z (up) and a
// positive yaw turns forward (+X) toward LEFT (-Y), i.e. counter-clockwise seen from above (the
// former right-handed sense); a positive pitch raises the forward axis.
// Columns: R' e_x = M R (-e_z), R' e_y = M R e_x, R' e_z = M R e_y.
void buildInstanceRotation(float yaw, float pitch, float swayZ, out float3 c0, out float3 c1,
                           out float3 c2) {
    // Cyngine's sense: a positive yaw turns +X (forward) toward +Y (right), seen from above that
    // is clockwise, the opposite of the former right-handed yaw: hence sin(-yaw).
    float cy = cos(yaw);
    float sy = -sin(yaw);
    float cp = cos(pitch);
    float sp = sin(pitch);
    float cs = cos(swayZ);
    float ss = sin(swayZ);

    // Former Y-up columns of Ry(yaw) * Rx(pitch) * Rz(swayZ)
    float3 r0 = float3(cy * cs + sy * sp * ss, cp * ss, -sy * cs + cy * sp * ss);
    float3 r1 = float3(-cy * ss + sy * sp * cs, cp * cs, sy * ss + cy * sp * cs);
    float3 r2 = float3(sy * cp, -sp, cy * cp);

    c0 = -yUpToCyngine(r2);
    c1 = yUpToCyngine(r0);
    c2 = yUpToCyngine(r1);
}

// Build column-major TRS matrix (rotation above, uniform scale, translation)
Mat4Col buildInstanceMat4(float3 pos, float scale, float yaw, float pitch, float swayZ) {
    float3 r0;
    float3 r1;
    float3 r2;
    buildInstanceRotation(yaw, pitch, swayZ, r0, r1, r2);

    Mat4Col m;
    m.c0 = float4(r0 * scale, 0.0);
    m.c1 = float4(r1 * scale, 0.0);
    m.c2 = float4(r2 * scale, 0.0);
    m.c3 = float4(pos, 1.0);
    return m;
}

Mat4Col buildInvInstanceMat4(float3 pos, float scale, float yaw, float pitch, float swayZ) {
    // buildInstanceMat4 applies the SIGNED scale, so must its inverse: abs() mirrored the
    // camera position of a negatively scaled instance (inverted cone culling, flipped normals).
    float invS = 1.0 / (abs(scale) >= 1e-5 ? scale : (scale < 0.0 ? -1e-5 : 1e-5));
    float3 r0;
    float3 r1;
    float3 r2;
    buildInstanceRotation(yaw, pitch, swayZ, r0, r1, r2);

    // Inverse of T * R * S is S^-1 * R^T * T^-1
    float3 it = float3(-dot(r0, pos), -dot(r1, pos), -dot(r2, pos)) * invS;

    Mat4Col inv;
    inv.c0 = float4(r0.x * invS, r1.x * invS, r2.x * invS, 0.0);
    inv.c1 = float4(r0.y * invS, r1.y * invS, r2.y * invS, 0.0);
    inv.c2 = float4(r0.z * invS, r1.z * invS, r2.z * invS, 0.0);
    inv.c3 = float4(it, 1.0);
    return inv;
}

// Wind sway of an instance at a time: (sway, pitch), deterministic from its seed and its place.
// Same phase as before: former horizontal offsets (x, z) in metres = (y, -x) * kMetresPerUnit
float2 massiveInstanceWind(GpuMassiveBatchHeader b, CompactInstanceData ci, float time) {
    float phase = float(ci.seed & 0xFFFFu) * 0.0173 + ci.posOffset.y * (0.37 * kMetresPerUnit) -
                  ci.posOffset.x * (0.29 * kMetresPerUnit);
    float windAmp = b.windAndDist.y;
    float windFreq = b.windAndDist.z;
    return float2(windAmp * sin(time * windFreq + phase),
                  ci.pitchRad + windAmp * 0.5 * cos(time * windFreq * 0.83 + phase));
}

bool massiveUsesLod1(GpuMassiveBatchHeader b, float dist) {
    return (dist >= b.prevBatchOriginCamRelAndLod1.w) && (b.lod1MeshletCount > 0u);
}

uint massiveMaterial(GpuMassiveBatchHeader b, CompactInstanceData ci) {
    return (ci.materialOverride != 0xFFFFFFFFu) ? ci.materialOverride : b.defaultMaterialIndex;
}

float massiveInstanceRadius(GpuMassiveBatchHeader b, CompactInstanceData ci) {
    return max(b.batchOriginCamRelAndRadius.w * abs(ci.scale), 0.05 * kUnitsPerMetre);
}

// Wave-aggregated atomic add: one global atomic per wave instead of one per thread.
uint waveAtomicAdd(uint* counter, uint value) {
    uint total = WaveActiveSum(value);
    uint prefix = WavePrefixSum(value);
    uint base = 0u;
    if (total > 0u && WaveIsFirstLane()) {
        InterlockedAdd(counter[0], total, base);
    }
    return WaveReadLaneFirst(base) + prefix;
}

// Reserves `value` consecutive slots of a list per lane with ONE atomic per wave and returns the
// lane's first slot (`waveEnd` = end of the wave's range, 0 when empty). What exceeds `maxSlots` is
// given back, so the counter is never left above the capacity (it is a draw count and a mesh-task
// count), and is counted in `dropped`.
uint waveReserve(uint* counter, uint* dropped, uint value, uint maxSlots, out uint waveEnd) {
    uint total = WaveActiveSum(value);
    uint prefix = WavePrefixSum(value);
    uint base = 0u;
    if (total > 0u && WaveIsFirstLane()) {
        InterlockedAdd(counter[0], total, base);
        if (base + total > maxSlots) {
            uint over = min(total, base + total - maxSlots);
            InterlockedAdd(counter[0], 0u - over);
            InterlockedAdd(dropped[0], over);
        }
    }
    base = WaveReadLaneFirst(base);
    waveEnd = (total > 0u) ? (base + total) : 0u;
    return base + prefix;
}

// What the frame draws of an instance: its data, and its meshlets, places of b.lodMeshlets.
struct MassiveInstanceDraw {
    GpuInstanceData data;
    uint firstMeshlet;
    uint meshletCount;
    uint lodLevel;
};

MassiveInstanceDraw makeMassiveInstanceDraw(GpuMassiveBatchHeader b, CompactInstanceData ci) {
    float3 posCamRel = b.batchOriginCamRelAndRadius.xyz + ci.posOffset;
    // GPU wind sway (continuous motion from the previous frame)
    float2 windNow = massiveInstanceWind(b, ci, b.windAndDist.w);
    float2 windPrev = massiveInstanceWind(b, ci, b.prevTimeSec);
    float3 prevPosCamRel = b.prevBatchOriginCamRelAndLod1.xyz + ci.posOffset;

    MassiveInstanceDraw d;
    bool useLod1 = massiveUsesLod1(b, length(posCamRel));
    d.firstMeshlet = useLod1 ? b.lod1FirstMeshlet : b.lod0FirstMeshlet;
    d.meshletCount = useLod1 ? b.lod1MeshletCount : b.lod0MeshletCount;
    d.lodLevel = useLod1 ? 1u : 0u;
    d.data.modelMatrix = buildInstanceMat4(posCamRel, ci.scale, ci.yawRad, windNow.y, windNow.x);
    d.data.prevModelMatrix =
        buildInstanceMat4(prevPosCamRel, ci.scale, ci.yawRad, windPrev.y, windPrev.x);
    d.data.invModelMatrix =
        buildInvInstanceMat4(posCamRel, ci.scale, ci.yawRad, windNow.y, windNow.x);
    d.data.boundingSphere = float4(posCamRel, massiveInstanceRadius(b, ci));
    d.data.meshIndex = b.meshIndex;
    d.data.materialIndex = massiveMaterial(b, ci);
    d.data.flags = 0u;
    d.data.firstClusterTask = 0u;
    d.data.clusterTaskCount = d.meshletCount;
    d.data.pad0 = 0u;
    d.data.pad1 = 0u;
    d.data.pad2 = 0u;
    return d;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csMassiveInstanceCull(uint3 tid : SV_DispatchThreadID) {
    GpuMassiveBatchHeader b = pc.batch[0];
    uint instLocalIdx = pc.firstInstance + tid.x;
    bool active = (instLocalIdx < b.instanceCount);

    // Per-thread culling decisions first, then ONE wave-aggregated atomic per counter.
    // (No early return before the wave operations: all lanes reach them.)
    GpuCameraData cam = pc.camera[0];
    CompactInstanceData ci = b.instances[active ? instLocalIdx : 0u];

    float3 posCamRel = b.batchOriginCamRelAndRadius.xyz + ci.posOffset;
    float radiusWorld = massiveInstanceRadius(b, ci);
    float distSq = dot(posCamRel, posCamRel);
    float maxDist = max(b.windAndDist.x, 1.0 * kUnitsPerMetre);

    bool culledFrustumOrDist = false;
    bool culledOcclusion = false;
    if (active) {
        // 1. Distance Culling, 2. Frustum Culling (6 camera planes)
        if (distSq > maxDist * maxDist) {
            culledFrustumOrDist = true;
        } else if ((pc.cullFlags & 1u) != 0u && !isMassiveSphereInFrustum(posCamRel, radiusWorld, cam)) {
            culledFrustumOrDist = true;
        } else if ((pc.cullFlags & 4u) != 0u && pc.hizSampledIndex != 0xFFFFFFFFu &&
                   isSphereOccludedByPrevHiz(posCamRel, radiusWorld, cam, pc.hizSampledIndex,
                                             pc.hizSamplerIndex)) {
            // 3. Hi-Z Occlusion Culling (previous frame pyramid, in the previous frame's screen
            //    space)
            culledOcclusion = true;
        }
    }
    bool visible = active && !culledFrustumOrDist && !culledOcclusion;

    (void)waveAtomicAdd(pc.outMassiveStats + kMassiveStatProcessed, active ? 1u : 0u);
    (void)waveAtomicAdd(pc.outMassiveStats + kMassiveStatFrustumOrDistance, culledFrustumOrDist ? 1u : 0u);
    (void)waveAtomicAdd(pc.outMassiveStats + kMassiveStatHiz, culledOcclusion ? 1u : 0u);
    if (pc.batchIndex != 0xFFFFFFFFu) {
        uint entry = waveAtomicAdd(pc.hidden, culledOcclusion ? 1u : 0u);
        if (culledOcclusion) {
            pc.hidden[kHiddenFirst + 2u * entry] = pc.batchIndex;
            pc.hidden[kHiddenFirst + 2u * entry + 1u] = instLocalIdx;
        }
        uint groups = WaveActiveMax(culledOcclusion ? entry / 64u + 1u : 0u);
        if (groups > 0u && WaveIsFirstLane()) {
            InterlockedMax(pc.hidden[1], min(groups, pc.retestMaxGroups));
        }
    }
    // 4. Allocate visible instance slot (bounded safely against overflow)
    uint instanceWaveEnd = 0u;
    uint visInstSlot = waveReserve(pc.outMassiveStats + kMassiveStatVisible,
                                   pc.outMassiveStats + kMassiveStatDropped, visible ? 1u : 0u,
                                   pc.maxMassiveVisibleInstances, instanceWaveEnd);
    if (visible && visInstSlot >= pc.maxMassiveVisibleInstances) {
        visible = false;
    }

    uint globalInstIdx = pc.baseInstanceOffset + visInstSlot;
    uint firstM = 0u;
    uint mCount = 0u;
    uint lodLevel = 0u;
    Mat4Col invModel;
    invModel.c0 = float4(1.0, 0.0, 0.0, 0.0);
    invModel.c1 = float4(0.0, 1.0, 0.0, 0.0);
    invModel.c2 = float4(0.0, 0.0, 1.0, 0.0);
    invModel.c3 = float4(0.0, 0.0, 0.0, 1.0);
    GpuMeshHeader mesh = pc.meshes[b.meshIndex];

    if (visible) {
        // 5. Pose, and level of detail from the distance
        MassiveInstanceDraw d = makeMassiveInstanceDraw(b, ci);
        invModel = d.data.invModelMatrix;
        firstM = d.firstMeshlet;
        mCount = d.meshletCount;
        lodLevel = d.lodLevel;
        pc.outInstances[globalInstIdx] = d.data;
    }

    // 6. Emit visible meshlet clusters: count the surviving meshlets per thread, reserve the
    //    whole wave range with ONE atomic, then write (no per-cluster global atomics).
    float3 camLocal = mulMat4Point(invModel, float3(0.0, 0.0, 0.0));
    bool backfaceTest = (pc.cullFlags & 2u) != 0u;
    uint keptCount = 0u;
    for (uint mi = 0u; mi < mCount; ++mi) {
        cyprisme::gpu::GpuMeshlet m = mesh.meshlets[b.lodMeshlets[firstM + mi]];
        if (backfaceTest && m.normalCone.w < 0.999 && cyprisme::gpu::isMeshletBackfaceCulled(m, camLocal)) {
            continue;
        }
        ++keptCount;
    }
    uint waveEnd = 0u;
    uint outBase = waveReserve(pc.outVisibleClusterCount, pc.outVisibleClusterCount + 1, keptCount,
                               pc.maxVisibleClusters, waveEnd);

    uint outIdx = outBase;
    for (uint mi = 0u; mi < mCount; ++mi) {
        uint meshletIdx = b.lodMeshlets[firstM + mi];
        cyprisme::gpu::GpuMeshlet m = mesh.meshlets[meshletIdx];
        if (backfaceTest && m.normalCone.w < 0.999 && cyprisme::gpu::isMeshletBackfaceCulled(m, camLocal)) {
            continue;
        }
        uint slot = outIdx++;
        if (slot >= pc.maxVisibleClusters) {
            continue;
        }

        GpuVisibleCluster vc;
        vc.instanceIndex = globalInstIdx;
        vc.meshIndex = b.meshIndex;
        vc.meshletIndex = meshletIdx;
        vc.lodLevel = lodLevel;
        pc.outVisibleClusters[slot] = vc;

        VkDrawIndirectCommandGpu drawCmd;
        drawCmd.vertexCount = m.triangleCount * 3u;
        drawCmd.instanceCount = 1u;
        drawCmd.firstVertex = 0u;
        drawCmd.firstInstance = slot;
        pc.outDrawArgs[slot] = drawCmd;
    }

    // Mesh-task dispatch covers up to the highest written slot (one update per wave)
    if (waveEnd > 0u && WaveIsFirstLane()) {
        growMeshTaskGrid(pc.outMeshArgs, min(waveEnd, pc.maxVisibleClusters), pc.meshGridWidth);
    }
}

// ---- Second pass of the two-pass culling -------------------------------------------------------
// The instances the previous pyramid hides, against the pyramid of the frame being drawn: those it
// does not hide are drawn in this frame, as the cluster tasks are (ClusterCull.slang).
struct MassiveRetestPush {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuMassiveBatchHeader* batches;
    uint* hidden; // written by csMassiveInstanceCull
    GpuInstanceData* outInstances;
    GpuVisibleCluster* outVisibleClusters;
    VkDrawIndirectCommandGpu* outDrawArgs;     // the draws of the second pass alone
    VkDrawIndirectCommandGpu* outAllDrawArgs;  // one for each visible cluster
    VkDrawMeshTasksIndirectCommandGpu* outMeshArgs;
    uint* outVisibleClusterCount; // [0] = visible clusters, [1] = dropped
    uint* outMassiveStats;        // kMassiveStat...
    uint* pass2Stats;             // [2] = draws of the second pass
    uint baseInstanceOffset;
    uint maxMassiveVisibleInstances;
    uint maxVisibleClusters;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit1=normalCone
    uint retestMaxGroups;
    uint meshGridWidth;
};

[[vk::push_constant]]
ConstantBuffer<MassiveRetestPush> pcRetest;

void retestMassiveInstance(uint batchIndex, uint instanceIndex, GpuCameraData cam) {
    GpuMassiveBatchHeader b = pcRetest.batches[batchIndex];
    CompactInstanceData ci = b.instances[instanceIndex];
    if (isSphereOccludedByCurrentHiz(b.batchOriginCamRelAndRadius.xyz + ci.posOffset,
                                     massiveInstanceRadius(b, ci), cam, pcRetest.hizSampledIndex,
                                     pcRetest.hizSamplerIndex)) {
        return;
    }
    InterlockedAdd(pcRetest.outMassiveStats[kMassiveStatHiz], 0xFFFFFFFFu); // -1
    // What does not fit is given back, and only that (see waveReserve)
    uint slot;
    InterlockedAdd(pcRetest.outMassiveStats[kMassiveStatVisible], 1u, slot);
    if (slot >= pcRetest.maxMassiveVisibleInstances) {
        InterlockedAdd(pcRetest.outMassiveStats[kMassiveStatVisible], 0xFFFFFFFFu);
        InterlockedAdd(pcRetest.outMassiveStats[kMassiveStatDropped], 1u);
        return;
    }
    MassiveInstanceDraw d = makeMassiveInstanceDraw(b, ci);
    pcRetest.outInstances[pcRetest.baseInstanceOffset + slot] = d.data;

    float3 camLocal = mulMat4Point(d.data.invModelMatrix, float3(0.0, 0.0, 0.0));
    bool backfaceTest = (pcRetest.cullFlags & 2u) != 0u;
    GpuMeshHeader mesh = pcRetest.meshes[b.meshIndex];
    for (uint i = 0u; i < d.meshletCount; ++i) {
        uint meshletIdx = b.lodMeshlets[d.firstMeshlet + i];
        cyprisme::gpu::GpuMeshlet m = mesh.meshlets[meshletIdx];
        if (backfaceTest && m.normalCone.w < 0.999 && cyprisme::gpu::isMeshletBackfaceCulled(m, camLocal)) {
            continue;
        }
        uint cluster;
        if (!reserveVisibleCluster(pcRetest.outVisibleClusterCount, pcRetest.maxVisibleClusters,
                                   cluster)) {
            continue; // counted as dropped
        }
        GpuVisibleCluster vc;
        vc.instanceIndex = pcRetest.baseInstanceOffset + slot;
        vc.meshIndex = b.meshIndex;
        vc.meshletIndex = meshletIdx;
        vc.lodLevel = d.lodLevel;
        pcRetest.outVisibleClusters[cluster] = vc;

        VkDrawIndirectCommandGpu drawCmd;
        drawCmd.vertexCount = m.triangleCount * 3u;
        drawCmd.instanceCount = 1u;
        drawCmd.firstVertex = 0u;
        drawCmd.firstInstance = cluster;
        uint draw;
        InterlockedAdd(pcRetest.pass2Stats[2], 1u, draw);
        pcRetest.outDrawArgs[draw] = drawCmd;
        pcRetest.outAllDrawArgs[cluster] = drawCmd;
        growMeshTaskGrid(pcRetest.outMeshArgs, cluster + 1u, pcRetest.meshGridWidth);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csMassiveInstanceRetest(uint3 tid : SV_DispatchThreadID) {
    uint count = pcRetest.hidden[0];
    if (tid.x >= count) {
        return;
    }
    GpuCameraData cam = pcRetest.camera[0];
    uint stride = max(pcRetest.retestMaxGroups, 1u) * 64u;
    uint entry = tid.x;
    while (true) {
        retestMassiveInstance(pcRetest.hidden[kHiddenFirst + 2u * entry],
                              pcRetest.hidden[kHiddenFirst + 2u * entry + 1u], cam);
        // Bounded, and no 32-bit wrap of the index (see csClusterCullPass2Retest)
        if (count - entry <= stride) {
            break;
        }
        entry += stride;
    }
}

// ---- Shadow maps -------------------------------------------------------------------------------
// The instances of the batches that can shadow in the maps of the frame, whether the camera sees
// them or not, and their clusters in the form of the ordinary cluster tasks. The clusters are then
// listed with those of the scene (ShadowCasters.slang); the virtual shadow map reads them itself.
struct MassiveShadowParams {
    ShadowCasterParams* casters; // massiveInstances and massiveTasks are written here
    GpuMassiveBatchHeader* batches;
    uint* outCounts; // [0] = instances, [1] = cluster tasks
    uint* outStats;  // kMassiveStat...
    uint maxInstances;
    uint maxTasks;
};

struct MassiveShadowPush {
    MassiveShadowParams* params;
    uint batchIndex;
    uint firstInstance;
};

[[vk::push_constant]]
ConstantBuffer<MassiveShadowPush> pcShadow;

[shader("compute")]
[numthreads(64, 1, 1)]
void csMassiveShadowCull(uint3 tid : SV_DispatchThreadID) {
    MassiveShadowParams p = pcShadow.params[0];
    // Not p.casters: a pointer taken from the copy crashes slangc 2026.23.1
    ShadowCasterParams* casters = pcShadow.params.casters;
    GpuMassiveBatchHeader b = p.batches[pcShadow.batchIndex];
    uint index = pcShadow.firstInstance + tid.x;
    if (index >= b.instanceCount) {
        return;
    }
    CompactInstanceData ci = b.instances[index];
    float3 posCamRel = b.batchOriginCamRelAndRadius.xyz + ci.posOffset;
    float radius = massiveInstanceRadius(b, ci);
    float dist = length(posCamRel);
    if (dist > max(b.windAndDist.x, 1.0 * kUnitsPerMetre)) {
        return; // not drawn: no shadow
    }
    uint material = massiveMaterial(b, ci);
    uint caster = materialShadowCaster(casters.materials + material);
    if (caster == kShadowCasterNone) {
        return;
    }
    uint seen = 0u; // bit per view
    for (uint v = 0u; v < kMaxShadowViews; ++v) {
        if ((casters.massiveViews & (1u << v)) != 0u &&
            shadowViewTouchesSphere(casters.views[v], posCamRel, radius)) {
            seen |= 1u << v;
        }
    }
    if (seen == 0u) {
        return;
    }

    // What does not fit is given back, and only that: the counters end at the capacity, and what
    // was reserved before them has no hole (see waveReserve).
    uint slot;
    InterlockedAdd(p.outCounts[0], 1u, slot);
    if (slot >= p.maxInstances) {
        InterlockedAdd(p.outCounts[0], 0xFFFFFFFFu);
        InterlockedAdd(p.outStats[kMassiveStatShadowDropped], 1u);
        return;
    }
    // Same detail and same pose as in the image
    bool useLod1 = massiveUsesLod1(b, dist);
    uint firstMeshlet = useLod1 ? b.lod1FirstMeshlet : b.lod0FirstMeshlet;
    uint meshletCount = useLod1 ? b.lod1MeshletCount : b.lod0MeshletCount;
    float2 wind = massiveInstanceWind(b, ci, b.windAndDist.w);
    GpuShadowInstance inst;
    inst.modelMatrix = buildInstanceMat4(posCamRel, ci.scale, ci.yawRad, wind.y, wind.x);
    inst.meshIndex = b.meshIndex;
    inst.materialIndex = material;
    inst.pad0 = 0u;
    inst.pad1 = 0u;
    casters.massiveInstances[slot] = inst;

    uint firstTask;
    InterlockedAdd(p.outCounts[1], meshletCount, firstTask);
    if (firstTask + meshletCount > p.maxTasks) {
        uint over = min(meshletCount, firstTask + meshletCount - p.maxTasks);
        InterlockedAdd(p.outCounts[1], 0u - over);
        InterlockedAdd(p.outStats[kMassiveStatShadowDropped], 1u);
        meshletCount -= over;
    } else {
        InterlockedAdd(p.outStats[kMassiveStatShadow], 1u);
    }
    for (uint i = 0u; i < meshletCount; ++i) {
        GpuClusterTask task;
        task.instanceIndex = slot;
        task.meshIndex = b.meshIndex;
        task.meshletIndex = b.lodMeshlets[firstMeshlet + i];
        task.lodLevel = useLod1 ? 1u : 0u;
        casters.massiveTasks[firstTask + i] = task;
        listShadowCluster(
            casters, seen & casters.drawnViews, (firstTask + i) | kCasterMassive,
            shadowClusterSphere(inst.modelMatrix,
                                casters.meshes[b.meshIndex].meshlets[task.meshletIndex]),
            casters.testCutouts != 0u && caster == kShadowCasterTested);
    }
}
