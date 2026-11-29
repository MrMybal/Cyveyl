import cyveyl.common.Bindless;
import cyveyl.common.Camera;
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
    uint pad0;
    uint pad1;
};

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
    uint* vsmStats;               // [0]=requestedPages, [1]=allocatedPhysicalPages, [2]=emittedDraws
    uint64_t padPtr;              // 16-byte alignment before Mat4Col[4]
    Mat4Col clipmapViewProj[4];
    float4 clipmapSplits;
    uint depthSampledIndex;
    uint width;
    uint height;
    uint taskCount;
    uint maxDraws;
    uint taskStride; // csVsmBuildDraws: grid-stride over cluster tasks (= dispatchX * 64)
    uint pad1;
    uint pad2;
};

struct VsmPushConstants {
    VsmParams* params;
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
    float linearDepth = length(posCamRel);

    uint c = 3u;
    if (linearDepth < p.clipmapSplits.x) c = 0u;
    else if (linearDepth < p.clipmapSplits.y) c = 1u;
    else if (linearDepth < p.clipmapSplits.z) c = 2u;

    float4 lClip = mulMat4(p.clipmapViewProj[c], float4(posCamRel, 1.0));
    float3 lNdc = lClip.xyz / max(abs(lClip.w), 1e-6);
    float2 lUv = lNdc.xy * 0.5 + 0.5;
    if (lUv.x < 0.0 || lUv.x >= 1.0 || lUv.y < 0.0 || lUv.y >= 1.0) {
        return;
    }

    uint px = min(uint(lUv.x * float(kVsmVirtualGrid)), kVsmVirtualGrid - 1u);
    uint py = min(uint(lUv.y * float(kVsmVirtualGrid)), kVsmVirtualGrid - 1u);
    uint vpIdx = c * kVsmPagesPerClipmap + py * kVsmVirtualGrid + px;
    uint oldVal = 0u;
    InterlockedOr(p.pageRequests[vpIdx], 1u, oldVal);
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

// Pass 2: Allocate physical tiles in the 8x8 Physical Page Pool for every requested virtual page
[shader("compute")]
[numthreads(64, 1, 1)]
void csVsmAllocatePages(uint3 tid : SV_DispatchThreadID) {
    VsmParams p = pc.params[0];
    uint vpIdx = tid.x;
    if (vpIdx >= kVsmTotalVirtualPages) {
        return;
    }

    if (p.pageRequests[vpIdx] == 0u) {
        p.pageTable[vpIdx] = 0u;
        return;
    }

    uint dummyReq = 0u;
    InterlockedAdd(p.vsmStats[0], 1u, dummyReq);

    uint physSlot = 0u;
    InterlockedAdd(p.vsmStats[1], 1u, physSlot);
    if (physSlot >= kVsmMaxPhysicalPages) {
        p.pageTable[vpIdx] = 0u;
        return;
    }

    uint clipIdx = vpIdx / kVsmPagesPerClipmap;
    uint localIdx = vpIdx % kVsmPagesPerClipmap;
    uint vpx = localIdx % kVsmVirtualGrid;
    uint vpy = localIdx / kVsmVirtualGrid;

    uint physX = physSlot % kVsmPhysicalGrid;
    uint physY = physSlot / kVsmPhysicalGrid;

    p.pageTable[vpIdx] = kVsmPageValidBit | (physY << 8u) | physX;

    VsmActivePageDesc desc;
    desc.pageViewProj = buildVirtualPageViewProj(p.clipmapViewProj[clipIdx], vpx, vpy);
    desc.physTileX = physX;
    desc.physTileY = physY;
    desc.clipmapIdx = clipIdx;
    desc.virtualPageIdx = vpIdx;
    p.activePages[physSlot] = desc;
}

// Pass 3: GPU-driven indirect draw builder.
// 2D dispatch: Y = active physical page slot (0..kVsmMaxPhysicalPages-1), X = cluster tasks with a
// grid-stride loop (taskStride = dispatchX * 64) so the X group count never exceeds
// maxComputeWorkGroupCount[0] regardless of the scene's cluster task count.
void vsmEmitDrawForPair(VsmParams p, uint pageSlot, uint taskIdx) {
    VsmActivePageDesc page = p.activePages[pageSlot];
    GpuClusterTask task = p.tasks[taskIdx];
    GpuInstanceData inst = p.instances[task.instanceIndex];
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
    if (drawIdx >= p.maxDraws) {
        return;
    }
    uint dummyStat = 0u;
    InterlockedAdd(p.vsmStats[2], 1u, dummyStat);

    VsmDrawItem item;
    item.activePageSlot = pageSlot;
    item.taskIndex = taskIdx;
    item.pad0 = 0u;
    item.pad1 = 0u;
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
    if (pageSlot >= allocPages || p.taskCount == 0u) {
        return;
    }
    uint stride = max(p.taskStride, 64u);
    for (uint taskIdx = tid.x; taskIdx < p.taskCount; taskIdx += stride) {
        vsmEmitDrawForPair(p, pageSlot, taskIdx);
    }
}

// Pass 4: Single-pass GPU-indirect depth rasterizer into the 8x8 Physical Page Pool
struct VsmVsOut {
    float4 position : SV_Position;
    float2 tileUv : TEXCOORD0;
};

[shader("vertex")]
VsmVsOut vsVsmShadowDepth(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation) {
    VsmVsOut o;
    o.position = float4(0.0, 0.0, -2.0, 1.0);
    o.tileUv = float2(-1.0, -1.0);

    VsmParams p = pc.params[0];
    VsmDrawItem item = p.drawItems[instanceId];
    VsmActivePageDesc page = p.activePages[item.activePageSlot];
    GpuClusterTask task = p.tasks[item.taskIndex];
    GpuInstanceData inst = p.instances[task.instanceIndex];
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
    float2 tileUv = (pageClip.xy / max(abs(pageClip.w), 1e-6)) * 0.5 + 0.5;
    float2 atlasUv = (float2(float(page.physTileX), float(page.physTileY)) + tileUv) /
                     float(kVsmPhysicalGrid);
    float2 atlasNdc = atlasUv * 2.0 - 1.0;

    o.position = float4(atlasNdc * pageClip.w, pageClip.z, pageClip.w);
    o.tileUv = tileUv;
    return o;
}

[shader("fragment")]
void fsVsmShadowDepth(VsmVsOut input) {
    if (input.tileUv.x < 0.0 || input.tileUv.x > 1.0 || input.tileUv.y < 0.0 ||
        input.tileUv.y > 1.0) {
        discard;
    }
}
