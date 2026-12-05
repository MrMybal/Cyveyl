// Cyveyl's BSDF seen from a host shader module (cyveyl/hooks/PathHooks.slang): the OpenPBR slab
// of a path vertex with its shading frame, in world space. Directions are unit vectors in world
// axes; `wo` points towards the previous vertex (the viewer), `wi` away from the surface.
//
//   sample(wo, u, uLobe) : one direction from the lobe mixture. weight = f |cos| / pdf. For the
//                          Dirac refraction of a smooth dielectric, isDelta = true and pdf is the
//                          DISCRETE lobe probability (never a density).
//   pdf(wo, wi)          : solid-angle density of the non-delta lobe mixture (what sample() uses).
//   eval(wo, wi)         : f (without |cos|) of the non-delta lobes, its pdf, and fDiffuse.
// Delta lobes are never returned by eval() / pdf(): they only come from sample().
module BsdfAdapter;

import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;

public struct CyveylBsdf {
    public OpenPbrSlab slab;
    public float3 N; // shading normal
    public float3 T;
    public float3 B;
    public bool frontFace; // the incoming ray hit the outside of the object (IOR side)

    public __init(OpenPbrSlab s, float3 n, float3 t, float3 b, bool front) {
        slab = s;
        N = n;
        T = t;
        B = b;
        frontFace = front;
    }

    public BsdfSample sample(float3 wo, float2 u, float uLobe) {
        return slab.sampleWithSide(wo, N, T, B, u, uLobe, frontFace);
    }

    public float pdf(float3 wo, float3 wi) {
        return slab.pdfWithSide(wo, wi, N, T, B, frontFace);
    }

    public BsdfEval eval(float3 wo, float3 wi) {
        return slab.evalWithSide(wo, wi, N, T, B, frontFace);
    }
};
