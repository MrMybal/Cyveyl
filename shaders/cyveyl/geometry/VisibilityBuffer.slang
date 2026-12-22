import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Units;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
#include "cyveyl/material/MaterialEval.slang"
#include "cyveyl/geometry/ClusterCullCommon.slang"

struct VisBufferPushConstants {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    uint passMode; // 0 = all, 1 = opaque only, 2 = translucent/transmissive only
    uint opaqueDepthSampledIndex; // passMode 2: opaque reversed-Z depth (bindless sampled index)
    // Mesh-shader path only: the visible clusters are dispatched as a grid of meshGridWidth
    // columns (one dimension of a mesh-task dispatch is only guaranteed 65535 groups), so the
    // last row may hold groups beyond visibleCount[0].
    uint* visibleCount;
    // The clusters of one class (csClassDraws), visibleCount[0] of them; null: every visible cluster
    VkDrawIndirectCommandGpu* classDraws;
    uint meshGridWidth;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<VisBufferPushConstants> pc;

// The visible clusters by what their pixels cost. The plain ones go to a fragment shader that only
// writes the id: nothing to read, and with no discard the depth test comes first.
static const uint kDrawAll = 0u;
static const uint kDrawPlain = 1u;
static const uint kDrawTested = 2u;      // alpha test
static const uint kDrawTranslucent = 3u; // left out by passMode 1, alone in passMode 2

bool isTransmissive(GpuMaterial* mat) {
    return mat.diffuseAndSubsurface.y > 0.01 || (mat.surfaceFlags & kMaterialFlagTranslucent) != 0u;
}

uint drawClassOf(GpuMaterial* mat, uint passMode) {
    if (passMode != 0u && isTransmissive(mat)) {
        return kDrawTranslucent;
    }
    return materialHasAlphaTest(mat) ? kDrawTested : kDrawPlain;
}

struct VisVsOut {
    float4 position : SV_Position;
    nointerpolation uint visId : TEXCOORD0;
    float2 uv : TEXCOORD1;
    nointerpolation uint materialIndex : TEXCOORD2;
};

// Fallback Compute/Indirect path (runs on ALL Vulkan 1.3+ GPUs without Mesh Shaders)
[shader("vertex")]
VisVsOut vsVisBuffer(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation) {
    uint clusterIdx = instanceId;
    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;

    GpuCameraData cam = pc.camera[0];
    GpuVisibleCluster vc = pc.visibleClusters[clusterIdx];
    GpuInstanceData inst = pc.instances[vc.instanceIndex];
    GpuMeshHeader mesh = pc.meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    uint localVert = readMeshletTriangleLocalVertex(
        mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + triCorner);
    uint globalVert = mesh.meshletVertices[m.vertexOffset + localVert];

    float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
    float3 camRelPos = mulMat4Point(inst.modelMatrix, localPos);
    float4 clipPos = mulMat4(cam.viewProj, float4(camRelPos, 1.0));

    VisVsOut o;
    o.position = clipPos;
    // Packed Visibility ID: 0 = sky/empty, non-zero = ((clusterIdx << 8) | localTriIdx) + 1
    o.visId = ((clusterIdx << 8u) | (localTriIdx & 0xFFu)) + 1u;
    o.uv = decodeMeshVertexUv0(mesh, globalVert);
    o.materialIndex = inst.materialIndex;
    return o;
}

// The cluster of a mesh shader group; false for the padding groups of the last grid row.
bool meshGroupCluster(uint3 groupId, out uint clusterIdx) {
    clusterIdx = groupId.y * pc.meshGridWidth + groupId.x;
    if (clusterIdx >= pc.visibleCount[0]) {
        return false;
    }
    if (pc.classDraws != nullptr) {
        clusterIdx = pc.classDraws[clusterIdx].firstInstance;
    }
    return true;
}

struct VisMeshVertOut {
    float4 position : SV_Position;
    nointerpolation uint clusterIdx : TEXCOORD0;
    float2 uv : TEXCOORD1;
    nointerpolation uint materialIndex : TEXCOORD2;
};

struct VisMeshPrimOut {
    uint primId : SV_PrimitiveID;
};

// Hardware Mesh Shader path (VK_EXT_mesh_shader)
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(64, 1, 1)]
void msVisBuffer(
    uint3 groupId : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    OutputVertices<VisMeshVertOut, 64> verts,
    OutputIndices<uint3, 124> tris,
    OutputPrimitives<VisMeshPrimOut, 124> prims)
{
    uint clusterIdx;
    if (!meshGroupCluster(groupId, clusterIdx)) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }
    GpuVisibleCluster vc = pc.visibleClusters[clusterIdx];
    GpuInstanceData inst = pc.instances[vc.instanceIndex];
    GpuCameraData cam = pc.camera[0];
    GpuMeshHeader mesh = pc.meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    uint vertCount = min(m.vertexCount, 64u);
    uint triCount = min(m.triangleCount, 124u);
    SetMeshOutputCounts(vertCount, triCount);

    if (gtid < vertCount) {
        uint globalVert = mesh.meshletVertices[m.vertexOffset + gtid];
        float3 localPos = decodeMeshVertexPosition(mesh, globalVert);
        float3 camRelPos = mulMat4Point(inst.modelMatrix, localPos);
        verts[gtid].position = mulMat4(cam.viewProj, float4(camRelPos, 1.0));
        verts[gtid].clusterIdx = clusterIdx;
        verts[gtid].uv = decodeMeshVertexUv0(mesh, globalVert);
        verts[gtid].materialIndex = inst.materialIndex;
    }

    for (uint t = gtid; t < triCount; t += 64u) {
        uint i0 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + t * 3u + 0u);
        uint i1 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + t * 3u + 1u);
        uint i2 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + t * 3u + 2u);
        tris[t] = uint3(i0, i1, i2);
        prims[t].primId = t;
    }
}

// Translucent pass: its own depth buffer keeps the nearest translucent fragment; fragments behind
// the opaque surface (reversed Z: a smaller depth is farther) are rejected here.
void discardIfBehindOpaque(float4 fragPos) {
    if (pc.passMode != 2u) {
        return;
    }
    Texture2D<float4> opaqueDepth = gSampledTextures[NonUniformResourceIndex(pc.opaqueDepthSampledIndex)];
    float opaqueZ = opaqueDepth.Load(int3(int(fragPos.x), int(fragPos.y), 0)).x;
    if (fragPos.z < opaqueZ) {
        discard;
    }
}

void discardIfAlphaMasked(uint materialIndex, float2 uv) {
    GpuMaterial mat = pc.materials[materialIndex];
    bool transmissive = isTransmissive(&pc.materials[materialIndex]);
    if (pc.passMode == 1u && transmissive) {
        discard;
    }
    if (pc.passMode == 2u && !transmissive) {
        discard;
    }
    // Shared alpha test (MaterialSampling): identical to RayQuery traversal and HW any-hit
    if (!materialAlphaTestPasses(mat, uv, 0.0)) {
        discard;
    }
}

[shader("fragment")]
uint fsVisBuffer(VisVsOut input) : SV_Target0 {
    discardIfBehindOpaque(input.position);
    discardIfAlphaMasked(input.materialIndex, input.uv);
    return input.visId;
}

[shader("fragment")]
uint fsVisBufferMesh(VisMeshVertOut vIn, uint primId : SV_PrimitiveID) : SV_Target0 {
    discardIfBehindOpaque(vIn.position);
    discardIfAlphaMasked(vIn.materialIndex, vIn.uv);
    return ((vIn.clusterIdx << 8u) | (primId & 0xFFu)) + 1u;
}

// ---- Plain clusters (kDrawPlain) ----------------------------------------------------------------
struct PlainVsOut {
    float4 position : SV_Position;
    nointerpolation uint visId : TEXCOORD0;
};

[shader("vertex")]
PlainVsOut vsVisBufferPlain(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation) {
    VisVsOut full = vsVisBuffer(vertexId, instanceId);
    PlainVsOut o;
    o.position = full.position;
    o.visId = full.visId;
    return o;
}

[shader("fragment")]
uint fsVisBufferPlain(PlainVsOut input) : SV_Target0 {
    return input.visId;
}

struct PlainMeshVertOut {
    float4 position : SV_Position;
    nointerpolation uint clusterIdx : TEXCOORD0;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(64, 1, 1)]
void msVisBufferPlain(
    uint3 groupId : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    OutputVertices<PlainMeshVertOut, 64> verts,
    OutputIndices<uint3, 124> tris,
    OutputPrimitives<VisMeshPrimOut, 124> prims)
{
    uint clusterIdx;
    if (!meshGroupCluster(groupId, clusterIdx)) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }
    GpuVisibleCluster vc = pc.visibleClusters[clusterIdx];
    GpuInstanceData inst = pc.instances[vc.instanceIndex];
    GpuCameraData cam = pc.camera[0];
    GpuMeshHeader mesh = pc.meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    uint vertCount = min(m.vertexCount, 64u);
    uint triCount = min(m.triangleCount, 124u);
    SetMeshOutputCounts(vertCount, triCount);
    if (gtid < vertCount) {
        float3 localPos = decodeMeshVertexPosition(mesh, mesh.meshletVertices[m.vertexOffset + gtid]);
        verts[gtid].position =
            mulMat4(cam.viewProj, float4(mulMat4Point(inst.modelMatrix, localPos), 1.0));
        verts[gtid].clusterIdx = clusterIdx;
    }
    for (uint t = gtid; t < triCount; t += 64u) {
        uint first = m.triangleOffset + t * 3u;
        tris[t] = uint3(readMeshletTriangleLocalVertex(mesh.meshletTriangles, first),
                        readMeshletTriangleLocalVertex(mesh.meshletTriangles, first + 1u),
                        readMeshletTriangleLocalVertex(mesh.meshletTriangles, first + 2u));
        prims[t].primId = t;
    }
}

[shader("fragment")]
uint fsVisBufferPlainMesh(PlainMeshVertOut vIn, uint primId : SV_PrimitiveID) : SV_Target0 {
    return ((vIn.clusterIdx << 8u) | (primId & 0xFFu)) + 1u;
}

// ---- The draws of one or two classes ------------------------------------------------------------
// Copies the draws of the visible clusters into one list per class, each `capacity` long, with its
// count and its mesh-task dispatch: a pass goes through the clusters of its class and no other.
struct ClassDrawCounts {
    uint draws[2];
    uint pad[2];
    VkDrawMeshTasksIndirectCommandGpu meshArgs[2];
};
struct ClassDrawsPushConstants {
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    VkDrawIndirectCommandGpu* draws;
    uint* visibleCount;
    VkDrawIndirectCommandGpu* outDraws;
    ClassDrawCounts* outCounts;
    uint passMode;
    uint capacity;
    uint first;    // first cluster of this dispatch
    uint class0;   // class of each list (kDrawAll: no such list)
    uint class1;
    uint meshGridWidth;
};

[[vk::push_constant]]
ConstantBuffer<ClassDrawsPushConstants> classPc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csClassDraws(uint3 tid : SV_DispatchThreadID) {
    uint i = classPc.first + tid.x;
    if (i >= min(classPc.visibleCount[0], classPc.capacity)) {
        return;
    }
    uint material = classPc.instances[classPc.visibleClusters[i].instanceIndex].materialIndex;
    uint drawClass = drawClassOf(&classPc.materials[material], classPc.passMode);
    uint list = drawClass == classPc.class0 ? 0u : (drawClass == classPc.class1 ? 1u : 2u);
    if (list == 2u) {
        return;
    }
    uint slot;
    InterlockedAdd(classPc.outCounts.draws[list], 1u, slot);
    classPc.outDraws[list * classPc.capacity + slot] = classPc.draws[i];
    growMeshTaskGrid(&classPc.outCounts.meshArgs[list], slot + 1u, classPc.meshGridWidth);
}

// Debug visualization compute pass (MeshletId, DagLodLevel, NormalCone, WorldNormal, DepthLinear)
struct DebugVisPushConstants {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    uint visBufferSampledIndex;
    uint depthSampledIndex;
    uint outColorStorageIndex;
    uint debugMode;
    uint width;
    uint height;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<DebugVisPushConstants> dbgPc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csDebugVisualize(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dbgPc.width || tid.y >= dbgPc.height) {
        return;
    }

    Texture2D<uint> visTex =
        gSampledTexturesUint[NonUniformResourceIndex(dbgPc.visBufferSampledIndex)];
    Texture2D<float4> depthTex =
        gSampledTextures[NonUniformResourceIndex(dbgPc.depthSampledIndex)];
    RWTexture2D<float4> outTex =
        gStorageTextures[NonUniformResourceIndex(dbgPc.outColorStorageIndex)];

    // The image may be larger than the visibility buffer (RenderSettings::renderScale)
    uint2 visSize;
    visTex.GetDimensions(visSize.x, visSize.y);
    uint2 outSize = uint2(dbgPc.width, dbgPc.height);
    int3 px = int3(int2((2u * tid.xy + 1u) * visSize / (2u * outSize)), 0);
    uint rawVis = visTex.Load(px);
    float ndcDepth = depthTex.Load(px).x;

    if (rawVis == 0u) {
        outTex[tid.xy] = float4(0.02, 0.03, 0.05, 1.0);
        return;
    }

    uint packed = rawVis - 1u;
    uint clusterIdx = packed >> 8u;
    uint localTriIdx = packed & 0xFFu;

    GpuCameraData cam = dbgPc.camera[0];
    GpuVisibleCluster vc = dbgPc.visibleClusters[clusterIdx];
    GpuInstanceData inst = dbgPc.instances[vc.instanceIndex];
    GpuMeshHeader mesh = dbgPc.meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    float3 outColor = float3(1.0, 0.0, 1.0);

    if (dbgPc.debugMode == 1u) {
        // MeshletId unique deterministic hash color
        outColor = hashColorFromId(vc.instanceIndex * 16777619u ^ vc.meshletIndex * 2654435761u);
    } else if (dbgPc.debugMode == 2u) {
        // DagLodLevel heat palette
        static const float3 lodPalette[6] = {
            float3(0.15, 0.85, 0.25),
            float3(0.95, 0.85, 0.15),
            float3(0.95, 0.45, 0.10),
            float3(0.90, 0.15, 0.20),
            float3(0.65, 0.20, 0.90),
            float3(0.20, 0.70, 0.95),
        };
        outColor = lodPalette[min(vc.lodLevel, 5u)];
    } else if (dbgPc.debugMode == 3u) {
        // Normal Cone axis visualization
        float3 axisWorld = normalize(mulMat4Dir(inst.modelMatrix, m.normalCone.xyz));
        outColor = axisWorld * 0.5 + 0.5;
    } else if (dbgPc.debugMode == 4u) {
        // Decoded geometric / vertex normal from triangle vertices
        uint i0 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 0u);
        uint i1 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 1u);
        uint i2 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 2u);
        uint v0 = mesh.meshletVertices[m.vertexOffset + i0];
        uint v1 = mesh.meshletVertices[m.vertexOffset + i1];
        uint v2 = mesh.meshletVertices[m.vertexOffset + i2];
        float3 n0 = decodeMeshVertexNormal(mesh, v0);
        float3 n1 = decodeMeshVertexNormal(mesh, v1);
        float3 n2 = decodeMeshVertexNormal(mesh, v2);
        float3 nWorld = transformNormalInvTranspose(inst.invModelMatrix, normalize(n0 + n1 + n2));
        outColor = nWorld * 0.5 + 0.5;
    } else if (dbgPc.debugMode == 5u) {
        // Linearized Reversed-Z depth
        float linD = linearizeReversedZ(ndcDepth, cam.cameraDeltaAndNear.w);
        float v = 1.0 / (1.0 + linD * (0.15 * kMetresPerUnit)); // same ramp as with metres
        outColor = float3(v, v, v);
    } else {
        outColor = hashColorFromId(vc.meshletIndex);
    }

    outTex[tid.xy] = float4(outColor, 1.0);
}

// ---------------------------------------------------------------------------
// GPU Visibility Buffer Pixel Picking (1-thread compute pass, 48-byte readback)
// ---------------------------------------------------------------------------
struct GpuPickResult {
    float4 posCamRelAndDepth; // xyz = camera-relative world pos, w = distance (cm, 0 if sky/miss)
    uint hit;                 // 1 = geometry hit, 0 = sky/miss
    uint instanceIndex;
    uint meshIndex;
    uint meshletIndex;
    uint triangleIndex;
    uint materialIndex;
    uint pad0;
    uint pad1;
};

struct PickPushConstants {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuPickResult* outResult;
    uint visBufferSampledIndex;
    uint pixelX;
    uint pixelY;
    uint width;
    uint height;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<PickPushConstants> pickPc;

[shader("compute")]
[numthreads(1, 1, 1)]
void csPickPixel(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u || tid.y != 0u || tid.z != 0u) {
        return;
    }

    GpuPickResult res;
    res.posCamRelAndDepth = float4(0.0, 0.0, 0.0, 0.0);
    res.hit = 0u;
    res.instanceIndex = 0xFFFFFFFFu;
    res.meshIndex = 0xFFFFFFFFu;
    res.meshletIndex = 0xFFFFFFFFu;
    res.triangleIndex = 0xFFFFFFFFu;
    res.materialIndex = 0xFFFFFFFFu;
    res.pad0 = 0u;
    res.pad1 = 0u;

    if (pickPc.pixelX >= pickPc.width || pickPc.pixelY >= pickPc.height) {
        pickPc.outResult[0] = res;
        return;
    }

    Texture2D<uint> visTex =
        gSampledTexturesUint[NonUniformResourceIndex(pickPc.visBufferSampledIndex)];
    uint rawVis = visTex.Load(int3(int(pickPc.pixelX), int(pickPc.pixelY), 0));
    if (rawVis == 0u) {
        pickPc.outResult[0] = res;
        return;
    }

    uint packed = rawVis - 1u;
    uint clusterIdx = packed >> 8u;
    uint localTriIdx = packed & 0xFFu;
    GpuVisibleCluster vc = pickPc.visibleClusters[clusterIdx];
    GpuCameraData cam = pickPc.camera[0];
    float2 uv = (float2(float(pickPc.pixelX), float(pickPc.pixelY)) + 0.5) * cam.viewportAndInv.zw;

    SurfaceHit hit = decodeVisibilitySurface(rawVis, uv, cam, pickPc.meshes, pickPc.instances,
                                             pickPc.visibleClusters);

    res.posCamRelAndDepth = float4(hit.posCamRel, length(hit.posCamRel));
    res.hit = 1u;
    res.instanceIndex = vc.instanceIndex;
    res.meshIndex = vc.meshIndex;
    res.meshletIndex = vc.meshletIndex;
    res.triangleIndex = localTriIdx;
    res.materialIndex = hit.materialIndex;
    pickPc.outResult[0] = res;
}
