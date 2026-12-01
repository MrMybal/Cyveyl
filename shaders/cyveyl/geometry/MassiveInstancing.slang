import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Units;
#include "cyveyl/common/SceneData.slang"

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
    uint* outVisibleClusterCount;
    uint* outMassiveStats; // [0]=processed, [1]=visibleInstances, [2]=frustumDistCulled, [3]=hizCulled
    uint baseInstanceOffset;
    uint maxMassiveVisibleInstances;
    uint maxVisibleClusters;
    uint hizSampledIndex;
    uint hizSamplerIndex;
    uint cullFlags; // bit0=frustum, bit1=normalCone, bit2=hiz
    uint pad0;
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

bool isMassiveSphereOccludedByHiz(float3 centerCamRel, float radius, GpuCameraData cam,
                                  uint hizSampledIdx, uint hizSamplerIdx) {
    float3 viewPos = mulMat4Point(cam.view, centerCamRel);
    float distToCam = viewPos.x; // view +X = linear depth
    if (distToCam - radius <= cam.cameraDeltaAndNear.w * 1.05) {
        return false;
    }

    float nearZ = max(distToCam - radius, cam.cameraDeltaAndNear.w);
    float sphereMaxDepth = cam.cameraDeltaAndNear.w / nearZ;

    float3 bmin = viewPos - float3(radius, radius, radius);
    float3 bmax = viewPos + float3(radius, radius, radius);
    bmin.x = max(bmin.x, cam.cameraDeltaAndNear.w); // keep the box in front of the near plane

    float2 uvMin = float2(1.0, 1.0);
    float2 uvMax = float2(0.0, 0.0);
    [unroll]
    for (int i = 0; i < 8; ++i) {
        float3 corner = float3(
            (i & 1) != 0 ? bmax.x : bmin.x,
            (i & 2) != 0 ? bmax.y : bmin.y,
            (i & 4) != 0 ? bmax.z : bmin.z);
        float4 clip = mulMat4(cam.proj, float4(corner, 1.0));
        float2 ndc = clip.xy / max(abs(clip.w), 1e-6);
        float2 uv = ndc * 0.5 + 0.5;
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
    }

    uvMin = clamp(uvMin, float2(0.0, 0.0), float2(1.0, 1.0));
    uvMax = clamp(uvMax, float2(0.0, 0.0), float2(1.0, 1.0));
    if (uvMin.x >= uvMax.x || uvMin.y >= uvMax.y) {
        return false;
    }

    float2 rectPx = (uvMax - uvMin) * cam.viewportAndInv.xy;
    float maxDim = max(rectPx.x, rectPx.y);
    float mip = clamp(ceil(log2(max(maxDim, 1.0))), 0.0, float(max(cam.hizMipCount, 1u) - 1u));

    Texture2D<float4> hizTex = gSampledTextures[NonUniformResourceIndex(hizSampledIdx)];
    SamplerState hizSamp = gSamplers[NonUniformResourceIndex(hizSamplerIdx)];
    float d0 = hizTex.SampleLevel(hizSamp, float2(uvMin.x, uvMin.y), mip).x;
    float d1 = hizTex.SampleLevel(hizSamp, float2(uvMax.x, uvMin.y), mip).x;
    float d2 = hizTex.SampleLevel(hizSamp, float2(uvMin.x, uvMax.y), mip).x;
    float d3 = hizTex.SampleLevel(hizSamp, float2(uvMax.x, uvMax.y), mip).x;
    float d4 = hizTex.SampleLevel(hizSamp, 0.5 * (uvMin + uvMax), mip).x;
    float hizMinDepth = min(min(min(d0, d1), min(d2, d3)), d4);
    return sphereMaxDepth < hizMinDepth - 1e-4;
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
    float invS = 1.0 / max(abs(scale), 1e-5);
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

[shader("compute")]
[numthreads(64, 1, 1)]
void csMassiveInstanceCull(uint3 tid : SV_DispatchThreadID) {
    GpuMassiveBatchHeader b = pc.batch[0];
    uint instLocalIdx = tid.x;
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
                   isMassiveSphereOccludedByHiz(posCamRel, radiusWorld, cam, pc.hizSampledIndex,
                                                pc.hizSamplerIndex)) {
            // 3. Hi-Z Occlusion Culling (previous frame pyramid)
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
    uint outBase = waveAtomicAdd(pc.outVisibleClusterCount, keptCount);
    uint waveEnd = WaveActiveMax(keptCount > 0u ? (outBase + keptCount) : 0u);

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

    // Mesh-task group count = highest written slot + 1 (one InterlockedMax per wave)
    if (waveEnd > 0u && WaveIsFirstLane()) {
        uint prevMax = 0u;
        InterlockedMax(pc.outMeshArgs[0].groupCountX, min(waveEnd, pc.maxVisibleClusters), prevMax);
        pc.outMeshArgs[0].groupCountY = 1u;
        pc.outMeshArgs[0].groupCountZ = 1u;
    }
}
