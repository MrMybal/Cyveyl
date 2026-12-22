module Units;

// ===========================================================================================
// World frame and units shared by every Cyveyl shader (Cyngine conventions).
//
//   World / camera-relative space : LEFT-handed, +X forward, +Y right, +Z up.
//   View space                    : the camera's own frame with the same axes (+X forward =
//                                   linear view depth, +Y right, +Z up).
//   Lengths                       : 1 world unit = 1 centimetre.
//
// Every hard-coded world-space length in the shaders is written in metres times
// kUnitsPerMetre so the physical value stays readable (e.g. 0.05 * kUnitsPerMetre = 5 cm).
// Photometry stays in SI: the inverse-square falloff of point / spot lights (intensity in cd)
// divides by d^2 in square METRES (d2 * kSquareMetresPerSquareUnit).
// ===========================================================================================

public static const float kUnitsPerMetre = 100.0;
public static const float kMetresPerUnit = 0.01;
public static const float kUnitsPerMillimetre = 0.1;
public static const float kKilometresPerUnit = 1.0e-5;
public static const float kSquareMetresPerSquareUnit = 1.0e-4;
public static const float kSquareUnitsPerSquareMetre = 1.0e4;

// The images hold half floats: above 65504 the value written is not defined.
public static const float kMaxImageRadiance = 65000.0;

// Radiance as an image can hold it. No other limit: an emitter keeps its brightness.
public float3 toImageRadiance(float3 radiance) {
    return min(max(radiance, float3(0.0)), float3(kMaxImageRadiance));
}

// Bound of what one frame of the ray-traced modes estimates for a pixel, in units of the images
// (GpuScene::setLuminanceUnit): a rare bright path would leave a spot for many frames.
public static const float kFireflyGuard = 64.0;

// World up axis.
public static const float3 kWorldUp = float3(0.0, 0.0, 1.0);

// Conversions between Cyngine directions (forward, right, up) and the right-handed Y-up frame
// (+X right, +Y up, -Z forward) in which latitude-longitude environment images are authored
// (and in which some legacy conventions, such as the rect-light roll reference, are defined).
// Both are pure axis permutations with sign: lengths and angles are preserved.
public float3 cyngineToYUp(float3 d) {
    return float3(d.y, d.z, -d.x);
}

public float3 yUpToCyngine(float3 v) {
    return float3(-v.z, v.x, v.y);
}
