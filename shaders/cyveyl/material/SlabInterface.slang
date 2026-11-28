module SlabInterface;

import cyveyl.common.Sampling;

// Modular Substrate-style Slab BSDF interface (zero virtual overhead via Slang generics)

public struct BsdfEval {
    public float3 f;   // BSDF value f(wo, wi) (without cos(theta_i))
    public float pdf;  // Sampling PDF p(wi | wo)
};

public struct BsdfSample {
    public float3 wi;     // Sampled world-space outgoing/light direction
    public float3 weight; // Monte Carlo throughput f * |N.wi| / pdf
    public float pdf;
    public bool isTransmission;
};

public interface ISlab {
    BsdfEval eval(float3 wo, float3 wi, float3 N, float3 T, float3 B);
    BsdfSample sample(float3 wo, float3 N, float3 T, float3 B, float2 u, float uLobe);
    float3 directionalAlbedo(float NdotV);
    float3 emission();
};

// Physically conservative vertical layering: TopSlab sits over BottomSlab.
// BottomSlab is attenuated by the complement of TopSlab's directional reflectance (transmittance).
public struct VerticalLayer<TopSlab : ISlab, BottomSlab : ISlab> : ISlab {
    public TopSlab top;
    public BottomSlab bottom;
    public float3 transmittanceTint;

    public BsdfEval eval(float3 wo, float3 wi, float3 N, float3 T, float3 B) {
        float NdotV = max(dot(N, wo), 1e-4);
        float NdotL = max(dot(N, wi), 1e-4);
        float3 E_o = clamp(top.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        float3 E_i = clamp(top.directionalAlbedo(NdotL), float3(0.0), float3(1.0));
        float3 atten = (1.0 - max(E_o, E_i)) * transmittanceTint;

        BsdfEval eTop = top.eval(wo, wi, N, T, B);
        BsdfEval eBot = bottom.eval(wo, wi, N, T, B);

        float pTop = clamp(max(E_o.x, max(E_o.y, E_o.z)), 0.05, 0.95);
        BsdfEval outEval;
        outEval.f = eTop.f + atten * eBot.f;
        outEval.pdf = lerp(eBot.pdf, eTop.pdf, pTop);
        return outEval;
    }

    public BsdfSample sample(float3 wo, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        float NdotV = max(dot(N, wo), 1e-4);
        float3 E_o = clamp(top.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        float pTop = clamp(max(E_o.x, max(E_o.y, E_o.z)), 0.05, 0.95);

        BsdfSample s;
        if (uLobe < pTop) {
            float subU = uLobe / pTop;
            s = top.sample(wo, N, T, B, u, subU);
            if (s.pdf <= 1e-7) {
                s.weight = float3(0.0);
                return s;
            }
            BsdfEval combined = eval(wo, s.wi, N, T, B);
            float cosTheta = abs(dot(N, s.wi));
            s.pdf = combined.pdf;
            s.weight = (combined.pdf > 1e-7) ? (combined.f * cosTheta / combined.pdf) : float3(0.0);
        } else {
            float subU = (uLobe - pTop) / max(1.0 - pTop, 1e-5);
            s = bottom.sample(wo, N, T, B, u, subU);
            if (s.pdf <= 1e-7) {
                s.weight = float3(0.0);
                return s;
            }
            BsdfEval combined = eval(wo, s.wi, N, T, B);
            float cosTheta = abs(dot(N, s.wi));
            s.pdf = combined.pdf;
            s.weight = (combined.pdf > 1e-7) ? (combined.f * cosTheta / combined.pdf) : float3(0.0);
        }
        return s;
    }

    public float3 directionalAlbedo(float NdotV) {
        float3 E_top = clamp(top.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        float3 E_bot = clamp(bottom.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        return E_top + (1.0 - E_top) * transmittanceTint * E_bot;
    }

    public float3 emission() {
        return top.emission() + bottom.emission();
    }
};

// Horizontal linear mixture of two slabs (e.g. material blending, mask transitions).
public struct HorizontalMix<SlabA : ISlab, SlabB : ISlab> : ISlab {
    public SlabA slabA;
    public SlabB slabB;
    public float mixFactor; // 0 = 100% A, 1 = 100% B

    public BsdfEval eval(float3 wo, float3 wi, float3 N, float3 T, float3 B) {
        float w = clamp(mixFactor, 0.0, 1.0);
        BsdfEval a = slabA.eval(wo, wi, N, T, B);
        BsdfEval b = slabB.eval(wo, wi, N, T, B);
        BsdfEval res;
        res.f = lerp(a.f, b.f, w);
        res.pdf = lerp(a.pdf, b.pdf, w);
        return res;
    }

    public BsdfSample sample(float3 wo, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        float w = clamp(mixFactor, 0.0, 1.0);
        BsdfSample s;
        if (uLobe < (1.0 - w)) {
            s = slabA.sample(wo, N, T, B, u, uLobe / max(1.0 - w, 1e-5));
        } else {
            s = slabB.sample(wo, N, T, B, u, (uLobe - (1.0 - w)) / max(w, 1e-5));
        }
        BsdfEval combined = eval(wo, s.wi, N, T, B);
        float cosTheta = abs(dot(N, s.wi));
        s.pdf = combined.pdf;
        s.weight = (combined.pdf > 1e-7) ? (combined.f * cosTheta / combined.pdf) : float3(0.0);
        return s;
    }

    public float3 directionalAlbedo(float NdotV) {
        return lerp(slabA.directionalAlbedo(NdotV), slabB.directionalAlbedo(NdotV),
                    clamp(mixFactor, 0.0, 1.0));
    }

    public float3 emission() {
        return lerp(slabA.emission(), slabB.emission(), clamp(mixFactor, 0.0, 1.0));
    }
};
