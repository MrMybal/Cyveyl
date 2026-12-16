// Host shader hooks of Cyveyl's path tracers (Cyngine neural rendering: radiance cache, path
// guiding, host-evaluated materials). This file is the DEFAULT implementation: every hook does
// nothing.
//
// Build-time replacement (never at run time):
// - The calls are compiled only when the program is built with CYVEYL_PATH_HOOKS defined
//   (CMake: CYVEYL_HOST_SHADER_HOOKS_DIR set, or CYVEYL_PATH_HOOKS=ON for this default module).
//   Without it the hooked programs do not import this module: their SPIR-V and images are
//   unchanged.
// - The host provides <its dir>/cyveyl/hooks/PathHooks.slang, `module PathHooks;`, with the same
//   public declarations; its directory comes BEFORE Cyveyl's shader directory in the include
//   path, so `import cyveyl.hooks.PathHooks;` resolves to it. It may import any Cyveyl module
//   (cyveyl.material.BsdfAdapter, cyveyl.common.Sampling...) and its own modules.
// - CMake CYVEYL_PATH_HOOKS_COOPVEC also builds <name>.coopvec.spv with CYVEYL_COOPVEC defined and
//   the spvCooperativeVectorNV capability; the renderer loads it only when the device enabled
//   VK_NV_cooperative_vector (Renderer::pathTracerCoopVec()).
// - The hooked programs and their entry points are listed in docs/NeuralHostIntegration.md.
//   Program notes (PathHookContext::program):
//     kPathHookOfflineQuery / kPathHookOfflineRtPipe (PathTraceOffline): every vertex from the
//       camera hit (bounce 0) on; sampleIndex = the accumulated sample; pathRadiance is the
//       sample's radiance, accumulated into the pixel by the tracer.
//     kPathHookWavefront (PathTraceRealtime, ReSTIR DI/GI): the secondary path traced from the
//       primary surface; its first vertex is bounce 1 and throughput / pathRadiance are relative
//       to that vertex (the primary BSDF weight is applied by ReSTIR GI). The pixel is written
//       later by ReSTIR GI: a cache answer must be returned inline (no deferred query).
//   ReSTIR PT is not hooked: its shift mappings replay paths and need them to be exactly
//   reproducible from their random numbers.
//
// Host data: PathHookContext::hostData is the device address given to
// Renderer::setPathHookData() (0 when none). It is the reserved range of the host in these
// programs: its buffers (weights, query / training records, atomic counters) are reached through
// it as BDA pointers; its images through the bindless heap.
//
// Conventions: positions camera-relative in centimetres, directions unit vectors in world axes,
// wo towards the previous vertex, radiance in the renderer's linear HDR units.
module PathHooks;

import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.BsdfAdapter;

// PathHookContext::program
public static const uint kPathHookWavefront = 0u;     // PathTraceRealtime ReSTIR DI/GI (WavefrontTrace)
// 1 is reserved (ReSTIR PT, not hooked)
public static const uint kPathHookOfflineQuery = 2u;  // PathTraceOffline, ray query
public static const uint kPathHookOfflineRtPipe = 3u; // PathTraceOffline, ray tracing pipeline

public struct PathHookContext {
    public uint64_t hostData; // Renderer::setPathHookData(), 0 = none
    public uint2 pixel;       // render-resolution pixel of the path
    public uint pixelIndex;   // pixel.y * width + pixel.x
    public uint width;
    public uint frameIndex;   // camera frame index
    public uint sampleIndex;  // PathTraceOffline: accumulated sample index; otherwise 0
    public uint seed;         // per path and bounce random seed (pcg-hashed, never 0 alone)
    public uint program;      // kPathHook*
};

public struct PathVertex {
    public float3 position;       // camera-relative, centimetres
    public float3 normal;         // shading normal (normal map applied)
    public float3 tangent;
    public float3 bitangent;
    public float3 geomNormal;     // geometric normal, facing wo
    public float3 wo;             // towards the previous vertex
    public float roughness;       // OpenPBR specular roughness
    public float3 diffuseAlbedo;  // frameDataAlbedos() of common/FrameData.slang
    public float3 specularAlbedo;
    public float3 throughput;     // path weight from the path origin to this vertex
    // Radiance the path gathered when it reached this vertex (path weighted, like pathRadiance):
    // this vertex's emission included, its light sampling not yet. pathHookTerminate's answer
    // excludes what is already in it, so a host that trains a cache leaves the same things out
    // of its records (otherwise the emission of a vertex is in the record and added by the
    // tracer too). Kept by the default hooks: they do not read it.
    public float3 radiance;
    public uint materialIndex;
    public uint hostMaterialId;   // GpuMaterial::surfaceFlags bits 16..31; 0 = Cyveyl's material
    public uint bounce;           // vertex index along the path (see the program notes)
    public bool frontFace;
};

// ---- Host-evaluated materials (CyNM) ----
// Called right after the texture resolve of a vertex whose material carries a host material id
// (hostMaterialFromFlags(mat.surfaceFlags) != 0). The host may rewrite every OpenPBR parameter of
// `mat` (decoded parameters); the vertex is then shaded with Cyveyl's BSDF from `mat`.
public void pathHookResolveMaterial(PathHookContext ctx, uint hostMaterialId, float2 uv,
                                   float3 normal, float3 tangent, float3 bitangent, float3 wo,
                                   inout GpuMaterial mat) {}

// ---- Radiance cache (CyNRC) ----
// Called at each vertex after its emission, BEFORE its light sampling. Return true to end the
// path here: the tracer adds throughput x cachedRadiance (radiance scattered towards wo by this
// vertex, direct and indirect, emission excluded) and does no light sampling at this vertex.
// The answer is needed here (inline evaluation, e.g. cynrcEvalInlineFp16): the programs do not
// support queries resolved by a later pass, since the pixel is accumulated (PathTraceOffline) or
// resampled (ReSTIR GI) before any host pass runs. Queries and training records may still be
// written through hostData for the host's training passes.
public bool pathHookTerminate(PathHookContext ctx, PathVertex v, out float3 cachedRadiance) {
    cachedRadiance = float3(0.0);
    return false;
}

// ---- Path guiding (CyNPG) ----
// Called at each non-terminated vertex instead of the BSDF sampling. Return true with `s` to use
// the host's direction (weight = f |cos| / pdf of the host's mixture, pdf = that density; a delta
// direction keeps isDelta); false lets Cyveyl sample `bsdf` with (u, uLobe) (`s` is ignored).
public bool pathHookSampleDirection(PathHookContext ctx, PathVertex v, CyveylBsdf bsdf, float2 u,
                                    float uLobe, out BsdfSample s) {
    s = makeInvalidBsdfSample(v.normal);
    return false;
}

// Density with which the host's sampling (pathHookSampleDirection) draws `wi` at this vertex,
// given Cyveyl's BSDF density bsdfPdf of that direction. Used by the multiple importance
// sampling of light sampling against direction sampling (PathTraceOffline). Must match the
// host's sampling: return bsdfPdf when the host does not guide this vertex.
public float pathHookDirectionPdf(PathHookContext ctx, PathVertex v, CyveylBsdf bsdf, float3 wi,
                                  float bsdfPdf) {
    return bsdfPdf;
}

// ---- Training records (CyNRC, CyNPG) ----
// Called at each vertex once its continuation is chosen. radianceSoFar = radiance gathered along
// the path up to and including this vertex's emission and light sampling (path weighted).
// The incident radiance along s.wi is known at the end of the path:
//   Li = (pathRadiance - radianceSoFar) / (v.throughput * s.weight)  (per channel)
public void pathHookRecordVertex(PathHookContext ctx, PathVertex v, BsdfSample s,
                                 float3 radianceSoFar) {}

// Called once per path when it ends (miss, absorption, roulette, termination, bounce limit) with
// the total path radiance and the number of vertices recorded by pathHookRecordVertex.
public void pathHookEndPath(PathHookContext ctx, float3 pathRadiance, uint recordedVertices) {}
