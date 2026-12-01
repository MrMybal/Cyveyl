import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Units;

struct ExtParticleState {
    float4 posCamRelAndHalfSize; // xyz = camera-relative center, w = half size (meters)
    float4 hdrColorAndAlpha;     // rgb = emissive HDR color, a = alpha
};

struct ExtSimPush {
    GpuCameraData* camera;
    ExtParticleState* outParticle;
    float4 targetPosAndSize;
    float4 colorAndAlpha;
    float deltaTime;
    uint frameIndex;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<ExtSimPush> pcSim;

// PreCullCompute pass: simulates/updates external VFX particle state directly on GPU
[shader("compute")]
[numthreads(1, 1, 1)]
void csExtParticleSim(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) {
        return;
    }
    // Validate we can read Cyveyl's shared GpuCameraData over BDA
    GpuCameraData cam = pcSim.camera[0];
    float nearCheck = max(cam.cameraDeltaAndNear.w, 0.001 * kUnitsPerMetre);
    float dtScale = (pcSim.deltaTime > 0.0 && nearCheck > 0.0) ? 1.0 : 0.0;

    ExtParticleState st;
    st.posCamRelAndHalfSize = pcSim.targetPosAndSize;
    st.hdrColorAndAlpha = float4(pcSim.colorAndAlpha.rgb * dtScale, pcSim.colorAndAlpha.a);
    pcSim.outParticle[0] = st;
}

struct ExtQuadPush {
    GpuCameraData* camera;
    ExtParticleState* particle;
};

[[vk::push_constant]]
ConstantBuffer<ExtQuadPush> pcQuad;

struct ExtQuadVsOut {
    float4 position : SV_Position;
    float4 colorAlpha : TEXCOORD0;
};

// TransparentAndVolumetric graphics pass: draws the simulated particle quad into HDR with depth test
[shader("vertex")]
ExtQuadVsOut vsExtParticleQuad(uint vertexId : SV_VertexID) {
    static const float2 kCorners[6] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2( 1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0,  1.0),
        float2(-1.0,  1.0),
    };
    GpuCameraData cam = pcQuad.camera[0];
    ExtParticleState st = pcQuad.particle[0];
    float2 c = kCorners[vertexId % 6u] * st.posCamRelAndHalfSize.w;
    // Quad in the world (right, up) = (Y, Z) plane: faces a camera looking along +X
    float3 worldPos = st.posCamRelAndHalfSize.xyz + float3(0.0, c.x, c.y);

    ExtQuadVsOut o;
    o.position = mulMat4(cam.viewProj, float4(worldPos, 1.0));
    o.colorAlpha = st.hdrColorAndAlpha;
    return o;
}

[shader("fragment")]
float4 fsExtParticleQuad(ExtQuadVsOut input) : SV_Target0 {
    return input.colorAlpha;
}
