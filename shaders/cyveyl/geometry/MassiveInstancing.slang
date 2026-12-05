import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Units;
#include "cyveyl/common/SceneData.slang"
#include "cyveyl/geometry/ClusterCullCommon.slang"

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
    uint pad0;
    uint pad1;
    uint pad2;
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
    uint* outMassiveStats; // [0]=processed, [1]=visibleInstances, [2]=frustumDistCulled, [3]=hizCulled
    uint baseInstanceOffset;
    uint maxMassiveVisibleInstances;
    uint maxVisibleClusters;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit0=frustum, bit1=normalCone, bit2=hiz
    uint firstInstance; // first batch instance of this dispatch (a batch may need several)
    uint meshGridWidth; // mesh-task grid width (see growMeshTaskGrid)
};

[[vk::push_constant]]
ConstantBuffer<MassiveCullPushConstants> pc;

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

// Reserves `value` consecutive slots of the visible-cluster list per lane with ONE atomic per
// wave and returns the lane's first slot (`waveEnd` = end of the wave's range, 0 when empty).
// What exceeds `maxSlots` is given back, so the counter is never left above the capacity (it is
// a draw count and a mesh-task count), and is counted as dropped in counter[1].
uint waveReserveClusters(uint* counter, uint value, uint maxSlots, out uint waveEnd) {
    uint total = WaveActiveSum(value);
    uint prefix = WavePrefixSum(value);
    uint base = 0u;
    if (total > 0u && WaveIsFirstLane()) {
        InterlockedAdd(counter[0], total, base);
        if (base + total > maxSlots) {
            uint over = min(total, base + total - maxSlots);
            InterlockedAdd(counter[0], 0u - over);
            InterlockedAdd(counter[1], over);
        }
    }
    base = WaveReadLaneFirst(base);
    waveEnd = (total > 0u) ? (base + total) : 0u;
    return base + prefix;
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
    float radiusWorld = max(b.batchOriginCamRelAndRadius.w * abs(ci.scale), 0.05 * kUnitsPerMetre);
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
            //    space). Never re-tested, even with two-pass culling of the cluster tasks.
            culledOcclusion = true;
        }
    }
    bool visible = active && !culledFrustumOrDist && !culledOcclusion;

    (void)waveAtomicAdd(pc.outMassiveStats + 0, active ? 1u : 0u);
    (void)waveAtomicAdd(pc.outMassiveStats + 2, culledFrustumOrDist ? 1u : 0u);
    (void)waveAtomicAdd(pc.outMassiveStats + 3, culledOcclusion ? 1u : 0u);
    // 4. Allocate visible instance slot (bounded safely against overflow)
    uint visInstSlot = waveAtomicAdd(pc.outMassiveStats + 1, visible ? 1u : 0u);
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
        // 5. GPU Wind Sway Animation (deterministic per-instance phase, continuous prev-frame motion!)
        // Same phase as before: former horizontal offsets (x, z) in metres = (y, -x) * kMetresPerUnit
        float phase = float(ci.seed & 0xFFFFu) * 0.0173 + ci.posOffset.y * (0.37 * kMetresPerUnit) -
                      ci.posOffset.x * (0.29 * kMetresPerUnit);
        float windAmp = b.windAndDist.y;
        float windFreq = b.windAndDist.z;
        float timeNow = b.windAndDist.w;
        float timePrev = max(0.0, timeNow - (1.0 / 60.0));
        float swayNow = windAmp * sin(timeNow * windFreq + phase);
        float swayPrev = windAmp * sin(timePrev * windFreq + phase);
        float pitchNow = ci.pitchRad + windAmp * 0.5 * cos(timeNow * windFreq * 0.83 + phase);
        float pitchPrev = ci.pitchRad + windAmp * 0.5 * cos(timePrev * windFreq * 0.83 + phase);

        float3 prevPosCamRel = b.prevBatchOriginCamRelAndLod1.xyz + ci.posOffset;
        Mat4Col model = buildInstanceMat4(posCamRel, ci.scale, ci.yawRad, pitchNow, swayNow);
        Mat4Col prevModel = buildInstanceMat4(prevPosCamRel, ci.scale, ci.yawRad, pitchPrev, swayPrev);
        invModel = buildInvInstanceMat4(posCamRel, ci.scale, ci.yawRad, pitchNow, swayNow);

        // 6. Select LOD meshlet range based on distance
        float dist = sqrt(distSq);
        bool useLod1 = (dist >= b.prevBatchOriginCamRelAndLod1.w) && (b.lod1MeshletCount > 0u);
        firstM = useLod1 ? b.lod1FirstMeshlet : b.lod0FirstMeshlet;
        mCount = useLod1 ? b.lod1MeshletCount : b.lod0MeshletCount;
        lodLevel = useLod1 ? 1u : 0u;

        GpuInstanceData gi;
        gi.modelMatrix = model;
        gi.prevModelMatrix = prevModel;
        gi.invModelMatrix = invModel;
        gi.boundingSphere = float4(posCamRel, radiusWorld);
        gi.meshIndex = b.meshIndex;
        gi.materialIndex = (ci.materialOverride != 0xFFFFFFFFu) ? ci.materialOverride : b.defaultMaterialIndex;
        gi.flags = 0u;
        gi.firstClusterTask = 0u;
        gi.clusterTaskCount = mCount;
        gi.pad0 = 0u;
        gi.pad1 = 0u;
        gi.pad2 = 0u;
        pc.outInstances[globalInstIdx] = gi;
    }

    // 7. Emit visible meshlet clusters: count the surviving meshlets per thread, reserve the
    //    whole wave range with ONE atomic, then write (no per-cluster global atomics).
    float3 camLocal = mulMat4Point(invModel, float3(0.0, 0.0, 0.0));
    bool backfaceTest = (pc.cullFlags & 2u) != 0u;
    uint keptCount = 0u;
    for (uint mi = 0u; mi < mCount; ++mi) {
        cyprisme::gpu::GpuMeshlet m = mesh.meshlets[firstM + mi];
        if (backfaceTest && m.normalCone.w < 0.999 && cyprisme::gpu::isMeshletBackfaceCulled(m, camLocal)) {
            continue;
        }
        ++keptCount;
    }
    uint waveEnd = 0u;
    uint outBase = waveReserveClusters(pc.outVisibleClusterCount, keptCount, pc.maxVisibleClusters,
                                       waveEnd);

    uint outIdx = outBase;
    for (uint mi = 0u; mi < mCount; ++mi) {
        uint meshletIdx = firstM + mi;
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
