// Forward+ (RenderMode::RasterForward)
//
// The visibility pass of the frame is the depth prepass: it culls the meshlets (frustum, cone,
// Hi-Z) and fills the visibility buffer and the depth buffer. This file then
//   1. sorts the lights: directional lights first (scene order), then local lights by the view
//      depth of their centre (rank sort, no CPU work);
//   2. builds 1D depth bins over the view depth: each bin keeps the first and last sorted local
//      light whose influence sphere overlaps it (Drobot, "Improved Culling for Tiled and
//      Clustered Rendering", SIGGRAPH 2017);
//   3. builds one bitmask of local lights per 16 x 16 pixel tile, tested against the tile's
//      side planes and, without MSAA, against the depth range of the prepass inside the tile;
//   4. shades the opaque geometry while it is rasterized: the light loop walks the words of the
//      tile bitmask restricted to the depth-bin range, made uniform across the wave
//      (WaveActiveMin / WaveActiveMax / WaveActiveBitOr) so the light data is loaded once per
//      wave. A light outside a pixel's own lists adds exactly zero (the range window is zero
//      beyond the light's range), so the scalarized loop gives the per-pixel result.
//
// Without MSAA each visible triangle is shaded once per pixel: a fragment is kept only when the
// prepass visibility buffer holds its triangle (no overdraw, no depth invariance needed). With
// MSAA the pass keeps its own multisampled depth and applies the prepass rules itself (opaque
// only when the translucent passes run, alpha test).
//
// The surface reconstruction, materials, decals, shadows, GTAO, DDGI and ambient terms are the
// ones of the visibility-buffer resolve (raster/OpaqueShading.slang).
#include "cyveyl/raster/OpaqueShading.slang"

static const uint kForwardVisIdTest = 1u;   // 1x: shade only the prepass visible triangle
static const uint kForwardDepthBounds = 2u; // tile culling uses the prepass depth range
static const uint kForwardOpaqueOnly = 4u;  // MSAA: skip transmissive materials (WBOIT/refraction)

struct ForwardLightBound {
    float4 sphereView; // xyz = light centre in view space (x = depth), w = influence radius
};

struct ForwardPlusParams {
    ResolveScenePointers* resolve;
    uint* sortedLights;              // [lightCount] light index: directional first, then local by depth
    ForwardLightBound* sortedBounds; // [lightCount]
    uint* zBins;                     // [binCount] local range: first | (last << 16), empty = 0x0000FFFF
    uint* tileMasks;                 // [viewCount * tilesX * tilesY * wordCount]
    GpuClusterTask* stereoTasks;     // stereo: every cluster task of the scene (no prepass)
    GpuCameraData* eyeCameras;       // stereo: [0] = left (reference) eye, [1] = right eye
    uint64_t padPtr;
    float4 eyeOffset[2]; // stereo: xyz = reference camera position - eye position
    uint lightCount;
    uint directionalCount;
    uint localCount;
    uint wordCount;
    uint tilesX;
    uint tilesY;
    uint tileSize;
    uint binCount;
    float binNear;  // view depth of the first bin edge (cm)
    float binScale; // bins per log2 unit of view depth
    uint flags;
    uint taskCount; // stereo: cluster task count
};

struct ForwardPlusPush {
    ForwardPlusParams* params;
};

[[vk::push_constant]]
ConstantBuffer<ForwardPlusPush> pcF;

float lightViewDepth(GpuLight l, GpuCameraData cam) {
    return mulMat4(cam.view, float4(l.posOrDirAndType.xyz, 1.0)).x; // view +X = depth
}

// Light index of sorted entry i. Both indices are clamped to their arrays (the scene light array
// and an absent sorted list always hold one entry): a driver may run the uniform load of a loop
// iteration it then skips (llvmpipe does, past the last bit of a light mask or in an empty loop).
uint forwardSortedLight(ForwardPlusParams fp, uint i) {
    uint last = max(fp.lightCount, 1u) - 1u;
    return min(fp.sortedLights[min(i, last)], last);
}

uint forwardDepthBin(float viewZ, ForwardPlusParams fp) {
    float t = log2(max(viewZ, fp.binNear) / fp.binNear) * fp.binScale;
    return min(uint(max(t, 0.0)), fp.binCount - 1u);
}

// ---------------------------------------------------------------------------------------------
// 1. Light sort (rank sort over the light array, tiled through group shared memory)
// ---------------------------------------------------------------------------------------------
groupshared float gsSortKey[64];
groupshared uint gsSortKind[64]; // 0 = local, 1 = directional, 2 = none

[shader("compute")]
[numthreads(64, 1, 1)]
void csForwardLightSort(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    GpuCameraData cam = p.camera[0];

    uint i = tid.x;
    bool active = i < fp.lightCount;
    bool myDirectional = true;
    float myKey = 0.0;
    float3 myCentre = float3(0.0);
    float myRange = 0.0;
    if (active) {
        GpuLight myLight = p.lights[i];
        myDirectional = (lightType(myLight) == kLightDirectional);
        myKey = lightViewDepth(myLight, cam);
        myCentre = myLight.posOrDirAndType.xyz;
        myRange = myLight.radiusAndRange.y;
    }

    uint rank = 0u;
    for (uint base = 0u; base < fp.lightCount; base += 64u) {
        uint j = base + gi;
        if (j < fp.lightCount) {
            GpuLight l = p.lights[j];
            gsSortKind[gi] = (lightType(l) == kLightDirectional) ? 1u : 0u;
            gsSortKey[gi] = lightViewDepth(l, cam);
        } else {
            gsSortKind[gi] = 2u;
            gsSortKey[gi] = 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            for (uint t = 0u; t < 64u; ++t) {
                uint jj = base + t;
                uint kind = gsSortKind[t];
                if (myDirectional) {
                    rank += (kind == 1u && jj < i) ? 1u : 0u;
                } else if (kind == 1u) {
                    ++rank;
                } else if (kind == 0u) {
                    float k = gsSortKey[t];
                    rank += (k < myKey || (k == myKey && jj < i)) ? 1u : 0u;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active) {
        fp.sortedLights[rank] = i;
        float3 centreView = mulMat4(cam.view, float4(myCentre, 1.0)).xyz;
        // lightRangeWindow() is exactly 0 beyond max(range, 10 cm) from the light centre (all
        // types, rect included): same conservative bound as the clustered light culling
        float radius = myDirectional ? -1.0 : max(myRange, 0.25 * kUnitsPerMetre);
        ForwardLightBound b;
        b.sphereView = float4(centreView, radius);
        fp.sortedBounds[rank] = b;
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Depth bins (first / last sorted local light overlapping each bin)
// ---------------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(64, 1, 1)]
void csForwardDepthBins(uint3 tid : SV_DispatchThreadID) {
    ForwardPlusParams fp = pcF.params[0];
    uint b = tid.x;
    if (b >= fp.binCount) {
        return;
    }
    float zLo = (b == 0u) ? -3.0e38 : fp.binNear * exp2(float(b) / fp.binScale);
    float zHi = (b + 1u >= fp.binCount) ? 3.0e38 : fp.binNear * exp2(float(b + 1u) / fp.binScale);
    uint first = 0xFFFFu;
    uint last = 0u;
    for (uint k = 0u; k < fp.localCount; ++k) {
        float4 s = fp.sortedBounds[fp.directionalCount + k].sphereView;
        if (s.x + s.w >= zLo && s.x - s.w <= zHi) {
            first = min(first, k);
            last = max(last, k);
        }
    }
    fp.zBins[b] = first | (last << 16u);
}

// ---------------------------------------------------------------------------------------------
// 3. Tile bitmasks (one group per 16 x 16 tile)
// ---------------------------------------------------------------------------------------------
groupshared uint gsTileMinZ;
groupshared uint gsTileMaxZ;

float3 tileRayView(float2 pixel, GpuCameraData cam) {
    float2 uv = pixel * cam.viewportAndInv.zw;
    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
    float4 v = mulMat4(cam.view, float4(farPt, 1.0));
    return v.xyz / max(v.x, 1e-5); // unit view depth
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csForwardTileCull(uint3 groupId : SV_GroupID, uint gi : SV_GroupIndex) {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    GpuCameraData cam = p.camera[0];
    uint2 tile = groupId.xy;
    if (tile.x >= fp.tilesX || tile.y >= fp.tilesY) {
        return;
    }

    if (gi == 0u) {
        gsTileMinZ = 0x7F7FFFFFu; // FLT_MAX
        gsTileMaxZ = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool useDepth = (fp.flags & kForwardDepthBounds) != 0u;
    if (useDepth) {
        Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(p.depthSampledIndex)];
        float nearPlane = cam.cameraDeltaAndNear.w;
        for (uint s = gi; s < fp.tileSize * fp.tileSize; s += 64u) {
            uint2 px = tile * fp.tileSize + uint2(s % fp.tileSize, s / fp.tileSize);
            if (px.x < p.width && px.y < p.height) {
                float d = depthTex.Load(int3(int(px.x), int(px.y), 0)).x;
                if (d > 0.0) { // reversed Z: 0 = nothing drawn
                    uint z = asuint(linearizeReversedZ(d, nearPlane));
                    InterlockedMin(gsTileMinZ, z);
                    InterlockedMax(gsTileMaxZ, z);
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool empty = useDepth && gsTileMaxZ == 0u;
    float zMin = useDepth ? asfloat(gsTileMinZ) : -3.0e38;
    float zMax = useDepth ? asfloat(gsTileMaxZ) : 3.0e38;

    // Side planes through the eye (view space), normals pointing into the tile
    float2 pMin = float2(tile * fp.tileSize);
    float2 pMax = min(float2((tile + 1u) * fp.tileSize), float2(float(p.width), float(p.height)));
    float3 r00 = tileRayView(float2(pMin.x, pMin.y), cam);
    float3 r10 = tileRayView(float2(pMax.x, pMin.y), cam);
    float3 r11 = tileRayView(float2(pMax.x, pMax.y), cam);
    float3 r01 = tileRayView(float2(pMin.x, pMax.y), cam);
    float3 centreRay = r00 + r10 + r11 + r01;
    float3 planes[4];
    planes[0] = normalize(cross(r00, r10));
    planes[1] = normalize(cross(r10, r11));
    planes[2] = normalize(cross(r11, r01));
    planes[3] = normalize(cross(r01, r00));
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        if (dot(planes[k], centreRay) < 0.0) {
            planes[k] = -planes[k];
        }
    }

    uint tileIndex = tile.y * fp.tilesX + tile.x;
    for (uint w = gi; w < fp.wordCount; w += 64u) {
        uint mask = 0u;
        if (!empty) {
            for (uint bit = 0u; bit < 32u; ++bit) {
                uint k = w * 32u + bit;
                if (k >= fp.localCount) {
                    break;
                }
                float4 s = fp.sortedBounds[fp.directionalCount + k].sphereView;
                bool inside = (s.x + s.w >= zMin) && (s.x - s.w <= zMax);
                [unroll]
                for (uint q = 0u; q < 4u; ++q) {
                    inside = inside && (dot(planes[q], s.xyz) >= -s.w);
                }
                mask |= inside ? (1u << bit) : 0u;
            }
        }
        fp.tileMasks[tileIndex * fp.wordCount + w] = mask;
    }
}

// ---------------------------------------------------------------------------------------------
// 4. Forward opaque pass
// ---------------------------------------------------------------------------------------------
struct ForwardVsOut {
    float4 position : SV_Position;
    float3 localPos : TEXCOORD0;
    float3 localNormal : TEXCOORD1;
    float3 localTangent : TEXCOORD2;
    float2 uv : TEXCOORD3;
    nointerpolation uint visId : TEXCOORD4;
    nointerpolation uint instanceIndex : TEXCOORD5;
    nointerpolation uint triFlags : TEXCOORD6; // bit0 = vertex tangents, bit1 = valid UV derivatives
    nointerpolation float3 dpdu : TEXCOORD7;
    nointerpolation float3 dpdv : TEXCOORD8;
    nointerpolation float3 geomLocal : TEXCOORD9;
};

// One corner of a meshlet triangle. The per-triangle terms of decodeVisibilitySurface() (UV
// derivatives, tangent presence, geometric normal) are computed here and passed flat. Returns
// the corner's position relative to the reference camera; position and visId are left to the
// caller.
ForwardVsOut forwardVertex(GpuInstanceData inst, uint instanceIndex, GpuMeshHeader mesh,
                           cyprisme::gpu::GpuMeshlet m, uint localTriIdx, uint triCorner,
                           out float3 camRelPos) {

    uint i0 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 0u);
    uint i1 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 1u);
    uint i2 = readMeshletTriangleLocalVertex(mesh.meshletTriangles, m.triangleOffset + localTriIdx * 3u + 2u);
    uint v0 = mesh.meshletVertices[m.vertexOffset + i0];
    uint v1 = mesh.meshletVertices[m.vertexOffset + i1];
    uint v2 = mesh.meshletVertices[m.vertexOffset + i2];
    uint vc0 = (triCorner == 0u) ? v0 : ((triCorner == 1u) ? v1 : v2);

    float3 lp0 = decodeMeshVertexPosition(mesh, v0);
    float3 lp1 = decodeMeshVertexPosition(mesh, v1);
    float3 lp2 = decodeMeshVertexPosition(mesh, v2);
    float2 uv0 = decodeMeshVertexUv0(mesh, v0);
    float2 uv1 = decodeMeshVertexUv0(mesh, v1);
    float2 uv2 = decodeMeshVertexUv0(mesh, v2);
    uint tp0 = decodeMeshVertexTangentPacked(mesh, v0);
    uint tp1 = decodeMeshVertexTangentPacked(mesh, v1);
    uint tp2 = decodeMeshVertexTangentPacked(mesh, v2);
    bool hasVertexTangent = !(tp0 == kCyprismeNoTangentPacked && tp1 == kCyprismeNoTangentPacked &&
                              tp2 == kCyprismeNoTangentPacked);
    float3 dpdu;
    float3 dpdv;
    bool uvValid = computeTriangleUvDerivatives(lp0, lp1, lp2, uv0, uv1, uv2, dpdu, dpdv);

    float3 localPos = (triCorner == 0u) ? lp0 : ((triCorner == 1u) ? lp1 : lp2);
    uint tpc = (triCorner == 0u) ? tp0 : ((triCorner == 1u) ? tp1 : tp2);
    camRelPos = mulMat4Point(inst.modelMatrix, localPos);

    ForwardVsOut o;
    o.position = float4(0.0, 0.0, 0.0, 0.0);
    o.localPos = localPos;
    o.localNormal = decodeMeshVertexNormal(mesh, vc0);
    o.localTangent = decodeOctahedralSnorm16Packed(tpc);
    o.uv = (triCorner == 0u) ? uv0 : ((triCorner == 1u) ? uv1 : uv2);
    o.visId = 0u;
    o.instanceIndex = instanceIndex;
    o.triFlags = (hasVertexTangent ? 1u : 0u) | (uvValid ? 2u : 0u);
    o.dpdu = dpdu;
    o.dpdv = dpdv;
    o.geomLocal = cross(lp1 - lp0, lp2 - lp0);
    return o;
}

// Same triangle draw as the visibility pass (drawIndirectCount over the visible clusters, the
// instance index selects the cluster)
[shader("vertex")]
ForwardVsOut vsForwardPlus(uint vertexId : SV_VertexID, uint instanceId : SV_StartInstanceLocation) {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    uint clusterIdx = instanceId;
    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;

    GpuCameraData cam = p.camera[0];
    GpuVisibleCluster vc = p.visibleClusters[clusterIdx];
    GpuInstanceData inst = p.instances[vc.instanceIndex];
    GpuMeshHeader mesh = p.meshes[vc.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[vc.meshletIndex];

    float3 camRelPos;
    ForwardVsOut o = forwardVertex(inst, vc.instanceIndex, mesh, m, localTriIdx, triCorner, camRelPos);
    o.position = mulMat4(cam.viewProj, float4(camRelPos, 1.0));
    // Packed visibility ID of the visibility pass: ((clusterIdx << 8) | localTriIdx) + 1
    o.visId = ((clusterIdx << 8u) | (localTriIdx & 0xFFu)) + 1u;
    return o;
}

struct ForwardShadeState {
    ResolveScenePointers p;
    float3 posCamRel;
    float3 V;
    float3 N;
    float3 T;
    float3 B;
    GpuMaterial mat;
    OpenPbrSlab bsdf;
    float ao;
    float linearDepth;
    float viewZ;
    uint2 pixel;
    uint tileBase; // first tile of the view (stereo: eye * tilesX * tilesY)
    float3 radiance;
};

// eyeOffset: reference camera position - shading eye position (stereo; 0 in mono). The surface,
// lights, shadows and decals live in the reference camera-relative frame, only the view vector
// starts at the shading eye.
ForwardShadeState forwardBeginShade(ForwardVsOut input, ForwardPlusParams fp, float3 eyeOffset,
                                    uint tileBase) {
    ForwardShadeState st;
    st.p = fp.resolve[0];
    st.pixel = uint2(input.position.xy);
    st.tileBase = tileBase;
    GpuInstanceData inst = st.p.instances[input.instanceIndex];
    GpuMaterial rawMat = st.p.materials[inst.materialIndex];
    // Before any discard: a discarded neighbour would leave the derivatives undefined
    float gradScale = textureGradientScale(st.p.camera[0]);
    float2 uvDx = ddx(input.uv) * gradScale;
    float2 uvDy = ddy(input.uv) * gradScale;

    if ((fp.flags & kForwardVisIdTest) != 0u) {
        Texture2D<uint> visTex =
            gSampledTexturesUint[NonUniformResourceIndex(st.p.visBufferSampledIndex)];
        if (visTex.Load(int3(int(st.pixel.x), int(st.pixel.y), 0)) != input.visId) {
            discard;
        }
    } else {
        // Multisampled own depth: the rules of the visibility pass fragment shader
        bool isTransmissive =
            (rawMat.diffuseAndSubsurface.y > 0.01) || ((rawMat.surfaceFlags & 4u) != 0u);
        if ((fp.flags & kForwardOpaqueOnly) != 0u && isTransmissive) {
            discard;
        }
        if (!materialAlphaTestPasses(rawMat, input.uv, 0.0)) {
            discard;
        }
    }

    float3 localNormal = input.localNormal;
    if (dot(localNormal, localNormal) < 1e-12) {
        localNormal = input.geomLocal;
    }
    st.posCamRel = mulMat4Point(inst.modelMatrix, input.localPos);
    buildWorldShadingFrame(inst.modelMatrix, inst.invModelMatrix, localNormal, input.localTangent,
                           (input.triFlags & 1u) != 0u, input.dpdu, input.dpdv,
                           (input.triFlags & 2u) != 0u, st.N, st.T, st.B);

    st.V = normalize(-(st.posCamRel + eyeOffset));
    if (dot(st.N, st.V) < 0.0) {
        flipShadingFrame(st.N, st.T, st.B);
    }

    ResolvedSurfaceMaterial rm = resolveMaterialTexturesForViewGrad(
        rawMat, input.uv, uvDx, uvDy, st.N, st.T, st.B, 0.0, st.V);
    st.mat = rm.mat;
    st.N = rm.normal;
    st.T = rm.tangent;
    st.B = rm.bitangent;
    applyProjectedDecals(st.posCamRel, st.p, st.mat);
    st.bsdf.mat = st.mat;

    st.ao = rm.ao;
    if ((st.p.flags & 2u) != 0u && st.p.gtaoSampledIndex != 0xFFFFFFFFu) {
        st.ao *= gSampledTextures[NonUniformResourceIndex(st.p.gtaoSampledIndex)]
                     .Load(int3(int(st.pixel.x), int(st.pixel.y), 0))
                     .x;
    }

    st.radiance = st.bsdf.emission();
    st.linearDepth = length(st.posCamRel);
    GpuCameraData cam = st.p.camera[0];
    st.viewZ = mulMat4(cam.view, float4(st.posCamRel, 1.0)).x;

    for (uint k = 0u; k < fp.directionalCount; ++k) {
        uint li = forwardSortedLight(fp, k);
        evaluateDirectLight(st.p.lights[li], st.posCamRel, st.V, st.N, st.T, st.B,
                            st.linearDepth, st.bsdf, st.p, st.radiance);
    }
    return st;
}

// Bits of word w inside the sorted local range [first, last]
uint forwardRangeMask(uint w, uint first, uint last) {
    uint lo = w * 32u;
    uint hi = lo + 31u;
    if (first > last || first > hi || last < lo) {
        return 0u;
    }
    uint a = max(first, lo) - lo;
    uint b = min(last, hi) - lo;
    return (0xFFFFFFFFu >> (31u - b)) & (0xFFFFFFFFu << a);
}

void forwardShadeLight(inout ForwardShadeState st, ForwardPlusParams fp, uint k) {
    uint li = forwardSortedLight(fp, fp.directionalCount + k);
    evaluateDirectLight(st.p.lights[li], st.posCamRel, st.V, st.N, st.T, st.B,
                        st.linearDepth, st.bsdf, st.p, st.radiance);
}

void forwardLocalLightsWave(inout ForwardShadeState st, ForwardPlusParams fp) {
    if (fp.localCount == 0u) {
        return;
    }
    uint range = fp.zBins[forwardDepthBin(st.viewZ, fp)];
    uint first = range & 0xFFFFu;
    uint last = range >> 16u;
    uint tileIndex =
        st.tileBase + (st.pixel.y / fp.tileSize) * fp.tilesX + (st.pixel.x / fp.tileSize);
    bool any = first <= last;
    uint wFirst = WaveActiveMin(any ? first / 32u : 0xFFFFFFFFu);
    uint wLast = WaveActiveMax(any ? last / 32u : 0u);
    if (wFirst == 0xFFFFFFFFu) {
        return;
    }
    for (uint w = wFirst; w <= wLast; ++w) {
        uint mask = any ? (fp.tileMasks[tileIndex * fp.wordCount + w] &
                           forwardRangeMask(w, first, last))
                        : 0u;
        mask = WaveActiveBitOr(mask); // wave-uniform: one scalar light load per light
        while (mask != 0u) {
            uint bit = firstbitlow(mask);
            mask &= mask - 1u;
            forwardShadeLight(st, fp, w * 32u + bit);
        }
    }
}

void forwardLocalLightsScalar(inout ForwardShadeState st, ForwardPlusParams fp) {
    if (fp.localCount == 0u) {
        return;
    }
    uint range = fp.zBins[forwardDepthBin(st.viewZ, fp)];
    uint first = range & 0xFFFFu;
    uint last = range >> 16u;
    if (first > last) {
        return;
    }
    uint tileIndex =
        st.tileBase + (st.pixel.y / fp.tileSize) * fp.tilesX + (st.pixel.x / fp.tileSize);
    for (uint w = first / 32u; w <= last / 32u; ++w) {
        uint mask = fp.tileMasks[tileIndex * fp.wordCount + w] & forwardRangeMask(w, first, last);
        while (mask != 0u) {
            uint bit = firstbitlow(mask);
            mask &= mask - 1u;
            forwardShadeLight(st, fp, w * 32u + bit);
        }
    }
}

float4 forwardEndShade(ForwardShadeState st) {
    GpuSkyParams sky = st.p.sky[0];
    float cloudCov = ((st.p.flags & 8u) != 0u) ? st.p.cloudCoverage : 0.0;
    float3 radiance = evaluateOpaqueAmbient(st.mat, st.N, st.V, st.posCamRel, st.ao, sky, st.p,
                                            cloudCov, st.radiance);
    return float4(toImageRadiance(radiance), 1.0);
}

[shader("fragment")]
float4 fsForwardPlusWave(ForwardVsOut input) : SV_Target0 {
    ForwardPlusParams fp = pcF.params[0];
    ForwardShadeState st = forwardBeginShade(input, fp, float3(0.0), 0u);
    forwardLocalLightsWave(st, fp);
    return forwardEndShade(st);
}

[shader("fragment")]
float4 fsForwardPlus(ForwardVsOut input) : SV_Target0 {
    ForwardPlusParams fp = pcF.params[0];
    ForwardShadeState st = forwardBeginShade(input, fp, float3(0.0), 0u);
    forwardLocalLightsScalar(st, fp);
    return forwardEndShade(st);
}

// ---------------------------------------------------------------------------------------------
// Sky: full-screen triangle at the far plane (reversed Z: 0) drawn after the opaque geometry.
// With MSAA the depth test keeps the empty samples; without, the prepass visibility buffer does.
// ---------------------------------------------------------------------------------------------
[shader("vertex")]
float4 vsForwardSky(uint vertexId : SV_VertexID) : SV_Position {
    float2 xy = float2(float((vertexId << 1u) & 2u), float(vertexId & 2u));
    return float4(xy * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fsForwardSky(float4 position : SV_Position) : SV_Target0 {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    if ((fp.flags & kForwardVisIdTest) != 0u) {
        Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
        if (visTex.Load(int3(int(position.x), int(position.y), 0)) != 0u) {
            discard;
        }
    }
    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float2 uv = position.xy * cam.viewportAndInv.zw; // pixel centre, as the resolve
    float cloudCov = ((p.flags & 8u) != 0u) ? p.cloudCoverage : 0.0;
    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
    float3 skyRad = evaluatePhysicalSkyWithClouds(normalize(farPt), sky, (p.flags & 4u) != 0u,
                                                  cloudCov);
    return float4(skyRad, 1.0);
}

// ---------------------------------------------------------------------------------------------
// 5. Stereo (VK_KHR_multiview: Renderer::renderStereoFrame with RenderMode::RasterForward)
//
// No prepass: every cluster task is drawn once for both views (draw i = {372, 1, 0, i}, the
// instance index selects the task) against the pass's own depth. The lights are sorted and
// binned along the view depth of the reference (left) eye, which bounds them for any shaded
// point; each eye has its own tile bitmasks (side planes only). Shading happens in the
// reference camera-relative frame (shadows, decals, lights), the view vector starts at the eye.
// ---------------------------------------------------------------------------------------------
float3 tileRayEye(float2 pixel, GpuCameraData cam) {
    return reconstructCameraRelativePos(pixel * cam.viewportAndInv.zw, 0.0001, cam);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csForwardTileCullStereo(uint3 groupId : SV_GroupID, uint gi : SV_GroupIndex) {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    uint eye = min(groupId.z, 1u);
    GpuCameraData cam = fp.eyeCameras[eye];
    uint2 tile = groupId.xy;
    if (tile.x >= fp.tilesX || tile.y >= fp.tilesY) {
        return;
    }

    // Side planes through the eye (eye camera-relative frame), normals pointing into the tile
    float2 pMin = float2(tile * fp.tileSize);
    float2 pMax = min(float2((tile + 1u) * fp.tileSize), float2(float(p.width), float(p.height)));
    float3 r00 = tileRayEye(float2(pMin.x, pMin.y), cam);
    float3 r10 = tileRayEye(float2(pMax.x, pMin.y), cam);
    float3 r11 = tileRayEye(float2(pMax.x, pMax.y), cam);
    float3 r01 = tileRayEye(float2(pMin.x, pMax.y), cam);
    float3 centreRay = r00 + r10 + r11 + r01;
    float3 planes[4];
    planes[0] = normalize(cross(r00, r10));
    planes[1] = normalize(cross(r10, r11));
    planes[2] = normalize(cross(r11, r01));
    planes[3] = normalize(cross(r01, r00));
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        if (dot(planes[k], centreRay) < 0.0) {
            planes[k] = -planes[k];
        }
    }

    float3 shift = fp.eyeOffset[eye].xyz;
    uint tileIndex = (eye * fp.tilesY + tile.y) * fp.tilesX + tile.x;
    for (uint w = gi; w < fp.wordCount; w += 64u) {
        uint mask = 0u;
        for (uint bit = 0u; bit < 32u; ++bit) {
            uint k = w * 32u + bit;
            if (k >= fp.localCount) {
                break;
            }
            uint li = fp.sortedLights[fp.directionalCount + k];
            float3 c = p.lights[li].posOrDirAndType.xyz + shift;
            float r = fp.sortedBounds[fp.directionalCount + k].sphereView.w;
            bool inside = true;
            [unroll]
            for (uint q = 0u; q < 4u; ++q) {
                inside = inside && (dot(planes[q], c) >= -r);
            }
            mask |= inside ? (1u << bit) : 0u;
        }
        fp.tileMasks[tileIndex * fp.wordCount + w] = mask;
    }
}

[shader("vertex")]
ForwardVsOut vsForwardPlusStereo(uint vertexId : SV_VertexID,
                                 uint instanceId : SV_StartInstanceLocation,
                                 uint viewId : SV_ViewID) {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    uint eye = min(viewId, 1u);
    uint localTriIdx = vertexId / 3u;
    uint triCorner = vertexId % 3u;

    bool valid = instanceId < clusterTaskCount(fp.stereoTasks, fp.taskCount);
    GpuClusterTask task = fp.stereoTasks[valid ? instanceId : 0u];
    GpuMeshHeader mesh = p.meshes[task.meshIndex];
    cyprisme::gpu::GpuMeshlet m = mesh.meshlets[task.meshletIndex];
    valid = valid && localTriIdx < m.triangleCount;
    if (!valid) {
        // Degenerate triangle: clipped away (all corners at the same point, w = 0)
        ForwardVsOut o;
        o.position = float4(0.0, 0.0, 0.0, 0.0);
        o.localPos = float3(0.0);
        o.localNormal = float3(0.0);
        o.localTangent = float3(0.0);
        o.uv = float2(0.0);
        o.visId = 0u;
        o.instanceIndex = 0u;
        o.triFlags = 0u;
        o.dpdu = float3(0.0);
        o.dpdv = float3(0.0);
        o.geomLocal = float3(0.0);
        return o;
    }

    GpuInstanceData inst = p.instances[task.instanceIndex];
    float3 camRelPos;
    ForwardVsOut o = forwardVertex(inst, task.instanceIndex, mesh, m, localTriIdx, triCorner, camRelPos);
    GpuCameraData cam = fp.eyeCameras[eye];
    o.position = mulMat4(cam.viewProj, float4(camRelPos + fp.eyeOffset[eye].xyz, 1.0));
    return o;
}

ForwardShadeState forwardBeginShadeStereo(ForwardVsOut input, ForwardPlusParams fp, uint viewId) {
    uint eye = min(viewId, 1u);
    return forwardBeginShade(input, fp, fp.eyeOffset[eye].xyz, eye * fp.tilesX * fp.tilesY);
}

[shader("fragment")]
float4 fsForwardPlusStereoWave(ForwardVsOut input, uint viewId : SV_ViewID) : SV_Target0 {
    ForwardPlusParams fp = pcF.params[0];
    ForwardShadeState st = forwardBeginShadeStereo(input, fp, viewId);
    forwardLocalLightsWave(st, fp);
    return forwardEndShade(st);
}

[shader("fragment")]
float4 fsForwardPlusStereo(ForwardVsOut input, uint viewId : SV_ViewID) : SV_Target0 {
    ForwardPlusParams fp = pcF.params[0];
    ForwardShadeState st = forwardBeginShadeStereo(input, fp, viewId);
    forwardLocalLightsScalar(st, fp);
    return forwardEndShade(st);
}

// Sky of each eye (vsForwardSky: full-screen triangle at the far plane, depth tested)
[shader("fragment")]
float4 fsForwardSkyStereo(float4 position : SV_Position, uint viewId : SV_ViewID) : SV_Target0 {
    ForwardPlusParams fp = pcF.params[0];
    ResolveScenePointers p = fp.resolve[0];
    GpuCameraData cam = fp.eyeCameras[min(viewId, 1u)];
    GpuSkyParams sky = p.sky[0];
    float2 uv = position.xy * cam.viewportAndInv.zw;
    float cloudCov = ((p.flags & 8u) != 0u) ? p.cloudCoverage : 0.0;
    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
    float3 skyRad = evaluatePhysicalSkyWithClouds(normalize(farPt), sky, (p.flags & 4u) != 0u,
                                                  cloudCov);
    return float4(skyRad, 1.0);
}
