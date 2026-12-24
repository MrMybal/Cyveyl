import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.raster.ShadowCommon;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
#include "cyveyl/common/SceneData.slang"

// Virtual Shadow Maps (VSM) — 4 Clipmaps x 8x8 Virtual Pages (256 virtual pages @ 256x256 px =
// 2048x2048 virtual resolution per clipmap), backed by a 2048x2048 (8x8 = 64 tiles) Physical Pool!
static const uint kVsmClipmaps = 4u;
static const uint kVsmVirtualGrid = 8u;
static const uint kVsmPagesPerClipmap = 64u;
static const uint kVsmTotalVirtualPages = 256u;
static const uint kVsmPhysicalGrid = 8u;
static const uint kVsmMaxPhysicalPages = 64u;
static const uint kVsmPageValidBit = 0x80000000u;
static const float kVsmVirtualRes = 2048.0;
// uv margin of the samplers' box test (OpaqueShading / VolumetricFog): 2 virtual texels
static const float kVsmSampleMarginUv = 2.0 / kVsmVirtualRes;
// uv reach of the receiver's normal offset around its unoffset position (+ half a texel)
static const float kVsmFootprintUv = (kShadowNormalOffsetTexels + 0.5) / kVsmVirtualRes;

struct VsmActivePageDesc {
    Mat4Col pageViewProj; // Zoomed orthographic light ViewProj for this virtual page's sub-frustum
    uint physTileX;
    uint physTileY;
    uint clipmapIdx;
    uint virtualPageIdx;
};

struct VsmDrawItem {
    uint activePageSlot;
    uint taskIndex;
    uint testedMaterial; // material whose texture decides per pixel, kNoTest: none
    uint massive; // 1: taskIndex is in massiveTasks
};
static const uint kNoTest = 0xFFFFFFFFu;

struct VsmParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuClusterTask* tasks;
    uint* pageRequests;           // 256 u32
    uint* pageTable;              // 256 u32: bit31=valid | (physY << 8) | physX
    VsmActivePageDesc* activePages; // 64 VsmActivePageDesc
    VsmDrawItem* drawItems;       // up to maxDraws
    VkDrawIndirectCommandGpu* drawArgs; // up to maxDraws
    uint* drawCount;              // 1 u32 for vkCmdDrawIndirectCount
    uint* vsmStats;               // [0]=requestedPages, [1]=allocatedPhysicalPages, [2]=emittedDraws, [3]=droppedDraws
    GpuMaterial* materials;
    Mat4Col clipmapViewProj[4];
    float4 clipmapSplits; // informative: the clipmap is selected by box containment
    uint depthSampledIndex;
    uint width;
    uint height;
    uint taskCount;
    uint maxDraws;
    uint taskStride; // csVsmBuildDraws: grid-stride over cluster tasks (= dispatchX * 64)
    uint massiveClipmaps; // clipmaps that have the instances of the massive batches, the finest ones
    uint pad2;
    GpuShadowInstance* massiveInstances;
    GpuClusterTask* massiveTasks;
    uint* massiveCounts; // [1] = tasks
    uint64_t padPtr;
};

struct VsmCaster {
    Mat4Col modelMatrix;
    uint materialIndex;
    GpuClusterTask task;
};

VsmCaster vsmLoadCaster(VsmParams p, uint taskIndex, bool massive) {
    VsmCaster c;
    if (massive) {
        c.task = p.massiveTasks[taskIndex];
        c.modelMatrix = p.massiveInstances[c.task.instanceIndex].modelMatrix;
        c.materialIndex = p.massiveInstances[c.task.instanceIndex].materialIndex;
    } else {
        c.task = p.tasks[taskIndex];
        c.modelMatrix = p.instances[c.task.instanceIndex].modelMatrix;
        c.materialIndex = p.instances[c.task.instanceIndex].materialIndex;
    }
    return c;
}

struct VsmPushConstants {
    VsmParams* params;
    uint massive; // csVsmBuildDraws: the clusters of the massive batches, after those of the scene
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<VsmPushConstants> pc;

// Pass 1: Walk visible screen depth and atomically mark required virtual shadow pages
[shader("compute")]
[numthreads(8, 8, 1)]
void csVsmMarkPages(uint3 tid : SV_DispatchThreadID) {
    VsmParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(p.depthSampledIndex)];
    float ndcZ = depthTex.Load(int3(int(tid.x), int(tid.y), 0)).x;
    if (ndcZ <= 1e-6) {
        return; // Sky pixel
    }

    GpuCameraData cam = p.camera[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    float3 posCamRel = reconstructCameraRelativePos(uv, ndcZ, cam);

    // Finest clipmap whose box contains the receiver, like the samplers (ShadowCommon). They
    // offset the receiver along its normal, which is unknown here: request every page the
    // offset position can land on, in the finest clipmap holding that whole footprint. The
    // samplers may still select a finer clipmap; if its page is unmapped they fall back here.
    for (uint c = 0u; c < kVsmClipmaps; ++c) {
        Mat4Col vp = p.clipmapViewProj[c];
        float3 lNdc;
        float zSlack = (kShadowNormalOffsetTexels + 0.5) *
                       orthoShadowTexelWorld(vp, kVsmVirtualRes) * orthoShadowDepthScale(vp);
        if (!projectToShadowCascade(vp, posCamRel, kVsmSampleMarginUv + kVsmFootprintUv, lNdc) ||
            lNdc.z <= zSlack || lNdc.z >= 1.0 - zSlack) {
            continue;
        }
        float2 lUv = lNdc.xy * 0.5 + 0.5;
        float grid = float(kVsmVirtualGrid);
        uint2 p0 = min(uint2((lUv - kVsmFootprintUv) * grid), kVsmVirtualGrid - 1u);
        uint2 p1 = min(uint2((lUv + kVsmFootprintUv) * grid), kVsmVirtualGrid - 1u);
        for (uint py = p0.y; py <= p1.y; ++py) {
            for (uint px = p0.x; px <= p1.x; ++px) {
                uint oldVal = 0u;
                InterlockedOr(p.pageRequests[c * kVsmPagesPerClipmap + py * kVsmVirtualGrid + px],
                              1u, oldVal);
            }
        }
        return;
    }
}

// Compute zoomed orthographic projection matrix for virtual tile (px, py) inside an 8x8 clipmap
Mat4Col buildVirtualPageViewProj(Mat4Col clipVP, uint px, uint py) {
    float scale = float(kVsmVirtualGrid);
    // Map tile [px/8 .. (px+1)/8] in UV [0,1] -> NDC [-1,1]:
    // tileNdc = clipNdc * scale + (scale - 1 - 2*tileIdx)
    float offX = scale - 1.0 - 2.0 * float(px);
    float offY = scale - 1.0 - 2.0 * float(py);

    Mat4Col m;
    // Left-multiply clipVP by scale-and-translate matrix T(offX, offY) * S(scale, scale, 1)
    m.c0 = float4(clipVP.c0.x * scale + clipVP.c0.w * offX,
                  clipVP.c0.y * scale + clipVP.c0.w * offY,
                  clipVP.c0.z, clipVP.c0.w);
    m.c1 = float4(clipVP.c1.x * scale + clipVP.c1.w * offX,
                  clipVP.c1.y * scale + clipVP.c1.w * offY,
                  clipVP.c1.z, clipVP.c1.w);
    m.c2 = float4(clipVP.c2.x * scale + clipVP.c2.w * offX,
                  clipVP.c2.y * scale + clipVP.c2.w * offY,
                  clipVP.c2.z, clipVP.c2.w);
    m.c3 = float4(clipVP.c3.x * scale + clipVP.c3.w * offX,
                  clipVP.c3.y * scale + clipVP.c3.w * offY,
                  clipVP.c3.z, clipVP.c3.w);
    return m;
}

// Distance of a virtual page to the clipmap centre (the camera), in rings of pages: 0..3
uint vsmPageRing(uint localIdx) {
    int px = int(localIdx % kVsmVirtualGrid);
    int py = int(localIdx / kVsmVirtualGrid);
    return uint(max(abs(2 * px - 7), abs(2 * py - 7)) - 1) / 2u;
}

// Pass 2: maps the requested virtual pages to the 8x8 Physical Page Pool. ONE invocation walks
// the 256 requests, so the mapping never depends on thread scheduling.
// When more pages are requested than the pool holds, the finest clipmaps are demoted: their
// requests are forwarded to the pages of the next clipmap covering the same area, until
// everything fits. Every receiver then keeps a (coarser) shadow, where a first-come allocation
// left random unshadowed blocks. The tiles left over go back to the demoted clipmaps, closest
// pages to the camera first.
[shader("compute")]
[numthreads(1, 1, 1)]
void csVsmAllocatePages(uint3 tid : SV_DispatchThreadID) {
    VsmParams p = pc.params[0];
    if (tid.x != 0u || tid.y != 0u || tid.z != 0u) {
        return;
    }

    uint want[kVsmTotalVirtualPages];
    uint perClipmap[kVsmClipmaps];
    for (uint c = 0u; c < kVsmClipmaps; ++c) {
        perClipmap[c] = 0u;
    }
    uint requested = 0u;
    for (uint i = 0u; i < kVsmTotalVirtualPages; ++i) {
        want[i] = (p.pageRequests[i] != 0u) ? 1u : 0u;
        perClipmap[i / kVsmPagesPerClipmap] += want[i];
        requested += want[i];
    }

    // Finest clipmap mapped in full
    uint base = 0u;
    uint total = requested;
    while (total > kVsmMaxPhysicalPages && base + 1u < kVsmClipmaps) {
        // Clipmaps share their lateral axes: uv(next) = (uv(base) - 0.5) * ratio + 0.5 + offset
        Mat4Col a = p.clipmapViewProj[base];
        Mat4Col b = p.clipmapViewProj[base + 1u];
        float2 scaleA = float2(length(float3(a.c0.x, a.c1.x, a.c2.x)),
                               length(float3(a.c0.y, a.c1.y, a.c2.y)));
        float2 scaleB = float2(length(float3(b.c0.x, b.c1.x, b.c2.x)),
                               length(float3(b.c0.y, b.c1.y, b.c2.y)));
        float2 ratio = scaleB / max(scaleA, float2(1e-20));
        float2 offset = (b.c3.xy - a.c3.xy * ratio) * 0.5;
        for (uint i = 0u; i < kVsmPagesPerClipmap; ++i) {
            if (want[base * kVsmPagesPerClipmap + i] == 0u) {
                continue;
            }
            float2 page = float2(float(i % kVsmVirtualGrid), float(i / kVsmVirtualGrid));
            // Widened by the reach of the receiver's normal offset in the coarser clipmap
            float2 uv0 = (page / float(kVsmVirtualGrid) - 0.5) * ratio + 0.5 + offset -
                         kVsmFootprintUv;
            float2 uv1 = ((page + 1.0) / float(kVsmVirtualGrid) - 0.5) * ratio + 0.5 + offset +
                         kVsmFootprintUv;
            uint2 q0 = min(uint2(max(uv0, 0.0) * float(kVsmVirtualGrid)), kVsmVirtualGrid - 1u);
            uint2 q1 = min(uint2(max(uv1, 0.0) * float(kVsmVirtualGrid)), kVsmVirtualGrid - 1u);
            for (uint qy = q0.y; qy <= q1.y; ++qy) {
                for (uint qx = q0.x; qx <= q1.x; ++qx) {
                    uint idx = (base + 1u) * kVsmPagesPerClipmap + qy * kVsmVirtualGrid + qx;
                    perClipmap[base + 1u] += 1u - want[idx];
                    want[idx] = 1u;
                }
            }
        }
        ++base;
        total = 0u;
        for (uint c = base; c < kVsmClipmaps; ++c) {
            total += perClipmap[c];
        }
    }

    uint slotOf[kVsmTotalVirtualPages];
    for (uint i = 0u; i < kVsmTotalVirtualPages; ++i) {
        slotOf[i] = 0xFFFFFFFFu;
    }
    uint slotCount = 0u;
    for (uint i = base * kVsmPagesPerClipmap; i < kVsmTotalVirtualPages; ++i) {
        if (want[i] != 0u && slotCount < kVsmMaxPhysicalPages) {
            slotOf[i] = slotCount++;
        }
    }
    // Left-over tiles: demoted clipmaps, finest first, whole rings around the camera
    bool poolFull = false;
    for (uint c = 0u; c < base && !poolFull; ++c) {
        for (uint ring = 0u; ring < kVsmVirtualGrid / 2u && !poolFull; ++ring) {
            uint ringPages = 0u;
            for (uint i = 0u; i < kVsmPagesPerClipmap; ++i) {
                ringPages += (vsmPageRing(i) == ring) ? want[c * kVsmPagesPerClipmap + i] : 0u;
            }
            if (slotCount + ringPages > kVsmMaxPhysicalPages) {
                poolFull = true;
                break;
            }
            for (uint i = 0u; i < kVsmPagesPerClipmap; ++i) {
                uint idx = c * kVsmPagesPerClipmap + i;
                if (vsmPageRing(i) == ring && want[idx] != 0u) {
                    slotOf[idx] = slotCount++;
                }
            }
        }
    }

    for (uint vpIdx = 0u; vpIdx < kVsmTotalVirtualPages; ++vpIdx) {
        uint physSlot = slotOf[vpIdx];
        if (physSlot == 0xFFFFFFFFu) {
            p.pageTable[vpIdx] = 0u;
            continue;
        }
        uint clipIdx = vpIdx / kVsmPagesPerClipmap;
        uint localIdx = vpIdx % kVsmPagesPerClipmap;
        uint physX = physSlot % kVsmPhysicalGrid;
        uint physY = physSlot / kVsmPhysicalGrid;
        p.pageTable[vpIdx] = kVsmPageValidBit | (physY << 8u) | physX;

        VsmActivePageDesc desc;
        desc.pageViewProj = buildVirtualPageViewProj(p.clipmapViewProj[clipIdx],
                                                     localIdx % kVsmVirtualGrid,
                                                     localIdx / kVsmVirtualGrid);
        desc.physTileX = physX;
        desc.physTileY = physY;
        desc.clipmapIdx = clipIdx;
        desc.virtualPageIdx = vpIdx;
        p.activePages[physSlot] = desc;
    }
    p.vsmStats[0] = requested;  // pages requested by the visible receivers (may exceed the pool)
    p.vsmStats[1] = slotCount;  // mapped pages, never more than the pool capacity
}

// Pass 3: GPU-driven indirect draw builder.
// 2D dispatch: Y = active physical page slot (0..kVsmMaxPhysicalPages-1), X = cluster tasks with a
// grid-stride loop (taskStride = dispatchX * 64) so the X group count never exceeds
// maxComputeWorkGroupCount[0] regardless of the scene's cluster task count.
void vsmEmitDrawForPair(VsmParams p, uint pageSlot, uint taskIdx, bool massive) {
    VsmActivePageDesc page = p.activePages[pageSlot];
    VsmCaster inst = vsmLoadCaster(p, taskIdx, massive);
    GpuClusterTask task = inst.task;
    uint caster = materialShadowCaster(p.materials + inst.materialIndex);
    if (caster == kShadowCasterNone) {
        return;
    }
    GpuMeshHeader mesh = p.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    // Coarse bounding sphere cull in virtual page clip space (orthographic)
    float3 centerCamRel = mulMat4Point(inst.modelMatrix, m.boundingSphere.xyz);
    float sx = length(inst.modelMatrix.c0.xyz);
    float sy = length(inst.modelMatrix.c1.xyz);
    float sz = length(inst.modelMatrix.c2.xyz);
    float radiusWorld = m.boundingSphere.w * max(sx, max(sy, sz));

    float4 lCenter = mulMat4(page.pageViewProj, float4(centerCamRel, 1.0));
    float scaleX = length(float3(page.pageViewProj.c0.x, page.pageViewProj.c1.x, page.pageViewProj.c2.x));
    float scaleY = length(float3(page.pageViewProj.c0.y, page.pageViewProj.c1.y, page.pageViewProj.c2.y));
    float rNdc = radiusWorld * max(scaleX, scaleY) + 0.05;
    if (abs(lCenter.x) > 1.0 + rNdc || abs(lCenter.y) > 1.0 + rNdc) {
        return;
    }

    uint drawIdx = 0u;
    InterlockedAdd(p.drawCount[0], 1u, drawIdx);
    uint dummyStat = 0u;
    if (drawIdx >= p.maxDraws) {
        InterlockedAdd(p.vsmStats[3], 1u, dummyStat);
        return;
    }
    InterlockedAdd(p.vsmStats[2], 1u, dummyStat);

    VsmDrawItem item;
    item.activePageSlot = pageSlot;
    item.taskIndex = taskIdx;
    item.testedMaterial = (caster == kShadowCasterTested) ? inst.materialIndex : kNoTest;
    item.massive = massive ? 1u : 0u;
    p.drawItems[drawIdx] = item;

    VkDrawIndirectCommandGpu cmd;
    cmd.vertexCount = m.triangleCount * 3u;
    cmd.instanceCount = 1u;
    cmd.firstVertex = 0u;
    cmd.firstInstance = drawIdx;
    p.drawArgs[drawIdx] = cmd;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csVsmBuildDraws(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    VsmParams p = pc.params[0];
    uint allocPages = min(p.vsmStats[1], kVsmMaxPhysicalPages);
    uint pageSlot = gid.y;
    if (pageSlot >= allocPages) {
        return;
    }
    bool massive = pc.massive != 0u;
    uint count = clusterTaskCount(p.tasks, p.taskCount); // known by the GPU only
    if (massive) {
        count = (p.activePages[pageSlot].clipmapIdx < p.massiveClipmaps)
                    ? p.massiveCounts[1]
                    : 0u;
    }
    uint stride = max(p.taskStride, 64u);
    for (uint taskIdx = tid.x; taskIdx < count; taskIdx += stride) {
        vsmEmitDrawForPair(p, pageSlot, taskIdx, massive);
    }
}

// Pass 4: Single-pass GPU-indirect depth rasterizer into the 8x8 Physical Page Pool
struct VsmVsOut {
    float4 position : SV_Position;
    float2 tileUv : TEXCOORD0;
    float2 uv : TEXCOORD1;
    nointerpolation uint testedMaterial : TEXCOORD2;
};

[shader("vertex")]
VsmVsOut vsVsmShadowDepth(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation) {
    VsmVsOut o;
    o.position = float4(0.0, 0.0, -2.0, 1.0);
    o.tileUv = float2(-1.0, -1.0);
    o.uv = float2(0.0, 0.0);
    o.testedMaterial = kNoTest;

    VsmParams p = pc.params[0];
    VsmDrawItem item = p.drawItems[instanceId];
    VsmActivePageDesc page = p.activePages[item.activePageSlot];
    VsmCaster inst = vsmLoadCaster(p, item.taskIndex, item.massive != 0u);
    GpuClusterTask task = inst.task;
    GpuMeshHeader mesh = p.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];

    uint localTri = vertexId / 3u;
    if (localTri >= m.triangleCount) {
        return o;
    }
    uint corner = vertexId % 3u;
    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTri * 3u + corner);
    uint globalVert = mesh.meshletVertices[m.vertexOffset + localVert];
    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 camRelPos = mulMat4Point(inst.modelMatrix, localPos);

    float4 pageClip = mulMat4(page.pageViewProj, float4(camRelPos, 1.0));
    // Pancaking, as in Shadows.slang: a cluster entirely in front of the light near plane would
    // be clipped away although it shadows the whole slab; flatten it onto the near plane.
    float3 centerCamRel = mulMat4Point(inst.modelMatrix, m.boundingSphere.xyz);
    float radiusWorld = m.boundingSphere.w *
                        max(length(inst.modelMatrix.c0.xyz),
                            max(length(inst.modelMatrix.c1.xyz), length(inst.modelMatrix.c2.xyz)));
    float centerZ = mulMat4(page.pageViewProj, float4(centerCamRel, 1.0)).z;
    if (centerZ - radiusWorld * orthoShadowDepthScale(page.pageViewProj) > 1.0) {
        pageClip.z = pageClip.w;
    }
    float2 tileUv = (pageClip.xy / max(abs(pageClip.w), 1e-6)) * 0.5 + 0.5;
    float2 atlasUv = (float2(float(page.physTileX), float(page.physTileY)) + tileUv) /
                     float(kVsmPhysicalGrid);
    float2 atlasNdc = atlasUv * 2.0 - 1.0;

    o.position = float4(atlasNdc * pageClip.w, pageClip.z, pageClip.w);
    o.tileUv = tileUv;
    o.testedMaterial = item.testedMaterial;
    if (item.testedMaterial != kNoTest) {
        o.uv = decodeMeshVertexUv0(mesh, globalVert);
    }
    return o;
}

[shader("fragment")]
void fsVsmShadowDepth(VsmVsOut input) {
    if (input.tileUv.x < 0.0 || input.tileUv.x > 1.0 || input.tileUv.y < 0.0 ||
        input.tileUv.y > 1.0) {
        discard;
    }
    if (input.testedMaterial != kNoTest &&
        !materialShadowsAt(pc.params[0].materials + input.testedMaterial, input.uv)) {
        discard;
    }
}
