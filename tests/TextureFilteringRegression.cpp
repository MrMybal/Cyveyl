// Texture filtering: the mip level a surface is drawn with, and the mips TextureManager makes.
//  * Rendu B4: the raster passes (visibility resolve, Forward+, Hybrid, WBOIT, refraction, stereo)
//    and the primary hit of PathTraceRealtime take the mip of the pixel's UV derivatives. The
//    finest mip of the test texture is red and every other one green: near the camera the surface
//    is red, far from it green. At a lower render resolution (upscaler), the mip stays the one of
//    the display resolution.
//  * RHI B4: the mips createTextureRgba8() makes of an sRGB image are averages of light, not of
//    sRGB bytes: a black and white checkerboard is half as bright as white from far away. Alpha
//    and UNORM images are averaged as they are.
#include "RenderFixture.h"

using namespace cyveyl;
using cyveyl::test::HdrPixel;
using renderer::RenderMode;

namespace {

constexpr u32 kW = 320u;
constexpr u32 kH = 240u;
constexpr f32 kNits = 40.0f; // emitted by the test surface, well above the sky's reflection

// size x size RGBA8 texture, every mip: `fine` in the finest one, `coarse` in the others
scene::Ktx2ImageData twoColourTexture(u32 size, std::array<u8, 4> fine, std::array<u8, 4> coarse) {
    scene::Ktx2ImageData img{};
    img.format = rhi::Format::RGBA8_UNORM;
    img.width = size;
    img.height = size;
    img.mipLevels = 0u;
    for (u32 s = size; s >= 1u; s >>= 1u) {
        const std::array<u8, 4>& c = s == size ? fine : coarse;
        std::vector<u8> mip(static_cast<usize>(s) * s * 4u);
        for (usize i = 0u; i < mip.size(); ++i) {
            mip[i] = c[i % 4u];
        }
        img.mips.push_back(std::move(mip));
        ++img.mipLevels;
    }
    return img;
}

// Layer 0 of an RGBA8 texture array in TransferSrc
std::vector<u8> readLayer(test::RenderFixture& fx, rhi::TextureHandle tex, u32 layer) {
    rhi::BufferDesc bd{};
    bd.size = static_cast<u64>(kW) * kH * 4ull;
    bd.usage = rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuToCpu;
    bd.registerBindless = false;
    bd.debugName = "TextureFiltering.Readback";
    const auto rb = fx.device().createBuffer(bd).takeValue();
    auto cmd = fx.device().beginCommandList().takeValue();
    rhi::BufferTextureCopyRegion reg{};
    reg.baseArrayLayer = layer;
    reg.layerCount = 1u;
    reg.textureExtent = {kW, kH, 1u};
    cmd->copyTextureToBuffer(tex, rhi::TextureLayout::TransferSrc, rb, reg);
    fx.check(fx.device().submitAndWait(std::move(cmd)).isOk(), "stereo readback");
    std::vector<u8> out(static_cast<usize>(bd.size));
    fx.check(fx.device().readBuffer(rb, out.data(), bd.size).isOk(), "stereo readBuffer");
    fx.device().destroyBuffer(rb);
    return out;
}

void testMipSelection(test::RenderFixture& fx) {
    scene::TextureManager textures(fx.device());
    fx.check(textures.initialize().isOk(), "TextureManager::initialize");
    const u32 sampler = textures.defaultPbrSamplerIndex();
    const auto slot = [&](std::array<u8, 4> fine, std::array<u8, 4> coarse, const char* name) {
        return textures.bindlessIndex(
            textures.createTextureFromMips(twoColourTexture(256u, fine, coarse), false, name)
                .takeValue());
    };
    const u32 redThenGreen = slot({255u, 0u, 0u, 255u}, {0u, 255u, 0u, 255u}, "RedThenGreen");
    const u32 holeThenFull = slot({0u, 0u, 0u, 0u}, {0u, 0u, 0u, 255u}, "HoleThenFull");

    // A plate 100 cm wide: its texture has 2.56 texels per centimetre.
    const cyprisme::CyprismeAsset plate = test::cookBox(0.5f, 50.0f, 50.0f);
    const auto emissive = [&] {
        return scene::MaterialBuilder{}
            .baseColor(0.0f, 0.0f, 0.0f)
            .roughness(1.0f)
            .emission(kNits, kNits, kNits)
            .emissiveTexture(redThenGreen, sampler);
    };
    struct Surface {
        const char* name;
        scene::GpuMaterial material;
        std::vector<RenderMode> modes;
        bool wboit = false;
    };
    const std::vector<RenderMode> rasterModes{RenderMode::RasterPure, RenderMode::RasterForward,
                                              RenderMode::Hybrid};
    std::vector<RenderMode> opaqueModes = rasterModes;
    if (fx.device().capabilities().hasRayQuery) {
        opaqueModes.push_back(RenderMode::PathTraceRealtime);
    }
    const Surface surfaces[] = {
        {"opaque", emissive().build(), opaqueModes},
        {"refraction", emissive().transmission(0.9f).build(), rasterModes},
        {"WBOIT", emissive().opacity(0.9f).build(), rasterModes, true},
    };

    // Distance from the eye to the face. One pixel covers d / 207.8 cm: 1.2 texels per pixel is
    // reached at 97 cm.
    const auto shoot = [&](const scene::GpuMaterial& mat, f64 distance,
                           renderer::RenderSettings s) {
        scene::GpuScene scene(fx.device());
        const auto mesh = scene.uploadAsset(plate, "Plate").takeValue();
        const u32 m = scene.addMaterial(mat);
        fx.check(scene.addInstance({mesh, {distance + 0.5, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, m})
                     .hasValue(),
                 "addInstance");
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 1.0f);
        cam.lookAt({0.0, 0.0, 0.0}, {100.0, 0.0, 0.0});
        fx.renderer().resetTemporalHistory();
        test::HdrImage img = fx.shoot(scene, cam, s);
        fx.check(fx.device().waitIdle().isOk(), "waitIdle");
        return img.mean(kW / 2u, kH / 2u, 4u);
    };
    const auto describe = [](const HdrPixel& p) {
        return " (r " + std::to_string(p.r) + ", g " + std::to_string(p.g) + ")";
    };
    const auto isRed = [](const HdrPixel& p) { return p.r > 0.5f * kNits && p.r > 8.0f * p.g; };
    const auto isGreen = [](const HdrPixel& p) { return p.g > 0.5f * kNits && p.g > 8.0f * p.r; };

    for (const Surface& surface : surfaces) {
        for (const RenderMode mode : surface.modes) {
            renderer::RenderSettings s = test::plainSettings(mode);
            s.enableWboit = surface.wboit;
            s.enableSvgf = false;
            const std::string where = std::string(surface.name) + ", " + test::modeName(mode);
            const HdrPixel near = shoot(surface.material, 50.0, s);
            const HdrPixel far = shoot(surface.material, 400.0, s);
            fx.check(isRed(near), where + ": near the camera, the finest mip" + describe(near));
            fx.check(isGreen(far), where + ": far from the camera, a coarse mip" + describe(far));
        }
    }

    // The opacity a texture gives (WBOIT): transparent in the finest mip, opaque in the others
    {
        renderer::RenderSettings s = test::plainSettings(RenderMode::RasterPure);
        s.enableWboit = true;
        const auto mat = scene::MaterialBuilder{}
                             .roughness(1.0f)
                             .emission(kNits, kNits, kNits)
                             .albedoTexture(holeThenFull, sampler)
                             .opacity(0.98f)
                             .build();
        const HdrPixel near = shoot(mat, 50.0, s);
        const HdrPixel far = shoot(mat, 400.0, s);
        fx.check(near.g < 0.2f * kNits, "WBOIT opacity: transparent near the camera" + describe(near));
        fx.check(far.g > 0.8f * kNits, "WBOIT opacity: opaque far from the camera" + describe(far));
    }

    // Render resolution divided by two, for an upscaler: at 75 cm the finest mip is the right one
    // at the display resolution, the next one at the render resolution.
    {
        renderer::SpatialTemporalUpscalerHook upscaler;
        fx.check(upscaler
                     .initialize(fx.device(), fx.shaders(),
                                 std::filesystem::path(CYVEYL_SOURCE_DIR) / "shaders",
                                 std::filesystem::path(CYVEYL_SHADER_BINARY_DIR))
                     .isOk(),
                 "upscaler");
        fx.renderer().setUpscalerHook(&upscaler);
        for (const Surface& surface : surfaces) {
            for (const RenderMode mode : surface.modes) {
                renderer::RenderSettings s = test::plainSettings(mode);
                s.enableWboit = surface.wboit;
                s.enableSvgf = false;
                s.renderScale = 0.5f;
                const std::string where = std::string(surface.name) + ", " + test::modeName(mode);
                const HdrPixel near = shoot(surface.material, 75.0, s);
                const HdrPixel far = shoot(surface.material, 400.0, s);
                fx.check(isRed(near), where + ", upscaled: the mip of the display" + describe(near));
                fx.check(isGreen(far), where + ", upscaled: a coarse mip" + describe(far));
            }
        }
        fx.renderer().setUpscalerHook(nullptr);
        upscaler.shutdown();
    }

    // Stereo: the eyes' tone-mapped images
    if (fx.device().capabilities().hasMultiview) {
        rhi::TextureDesc arr{};
        arr.extent = {kW, kH, 1u};
        arr.format = rhi::Format::RGBA8_UNORM;
        arr.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc |
                    rhi::TextureUsage::ColorAttachment;
        arr.arrayLayers = 2u;
        arr.debugName = "TextureFiltering.StereoArray";
        const auto stereoTex = fx.device().createTexture(arr).takeValue();
        renderer::StereoRenderTargetDesc srt{};
        srt.colorTargetArray = stereoTex;
        srt.eyeExtent = {kW, kH};
        srt.finalLayout = rhi::TextureLayout::TransferSrc;
        for (const RenderMode mode : {RenderMode::RasterPure, RenderMode::RasterForward}) {
            for (const bool close : {true, false}) {
                scene::GpuScene scene(fx.device());
                const auto mesh = scene.uploadAsset(plate, "Plate").takeValue();
                const u32 m = scene.addMaterial(scene::MaterialBuilder{}
                                                    .baseColor(0.0f, 0.0f, 0.0f)
                                                    .roughness(1.0f)
                                                    .emission(1.0f, 1.0f, 1.0f)
                                                    .emissiveTexture(redThenGreen, sampler)
                                                    .build());
                fx.check(scene
                             .addInstance({mesh,
                                           {(close ? 50.0 : 400.0) + 0.5, 0.0, 0.0},
                                           {},
                                           {1.0f, 1.0f, 1.0f},
                                           m})
                             .hasValue(),
                         "addInstance");
                scene::Camera left;
                left.setPerspective(1.04719755f, kW, kH, 1.0f);
                left.lookAt({0.0, 0.0, 0.0}, {100.0, 0.0, 0.0});
                scene::Camera right = left;
                right.lookAt({0.0, 6.0, 0.0}, {100.0, 6.0, 0.0});
                renderer::RenderSettings s = test::plainSettings(mode);
                fx.check(fx.renderer().renderStereoFrame(scene, left, right, srt, s).isOk(),
                         "renderStereoFrame");
                fx.check(fx.device().waitIdle().isOk(), "waitIdle");
                for (u32 eye = 0u; eye < 2u; ++eye) {
                    const std::vector<u8> img = readLayer(fx, stereoTex, eye);
                    const usize i = (static_cast<usize>(kH / 2u) * kW + kW / 2u) * 4u;
                    const std::string where = std::string("stereo, ") + test::modeName(mode) +
                                              " eye " + std::to_string(eye) + " (r " +
                                              std::to_string(img[i]) + ", g " +
                                              std::to_string(img[i + 1u]) + ")";
                    if (close) {
                        fx.check(img[i] > 2u * img[i + 1u], where + ": the finest mip");
                    } else {
                        fx.check(img[i + 1u] > 2u * img[i], where + ": a coarse mip");
                    }
                }
            }
        }
        fx.device().destroyTexture(stereoTex);
    } else {
        std::printf("[SKIP] stereo: no multiview\n");
    }
    textures.shutdown();
}

// What a plate far from the camera shows of a texture made by createTextureRgba8(): the average the
// coarse mips hold.
void testGeneratedMips(test::RenderFixture& fx) {
    scene::TextureManager textures(fx.device());
    fx.check(textures.initialize().isOk(), "TextureManager::initialize");
    const cyprisme::CyprismeAsset plate = test::cookBox(0.5f, 50.0f, 50.0f);
    const auto farPixel = [&](const scene::GpuMaterial& mat, bool wboit) {
        scene::GpuScene scene(fx.device());
        const auto mesh = scene.uploadAsset(plate, "Plate").takeValue();
        const u32 m = scene.addMaterial(mat);
        fx.check(scene.addInstance({mesh, {400.5, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, m}).hasValue(),
                 "addInstance");
        scene::Camera cam;
        cam.setPerspective(1.04719755f, kW, kH, 1.0f);
        cam.lookAt({0.0, 0.0, 0.0}, {100.0, 0.0, 0.0});
        renderer::RenderSettings s = test::plainSettings(RenderMode::RasterPure);
        s.enableWboit = wboit;
        return fx.shoot(scene, cam, s).mean(kW / 2u, kH / 2u, 4u);
    };
    // One texel in two: `a`, then `b`
    const auto checkerboard = [&](std::array<u8, 4> a, std::array<u8, 4> b, bool srgb) {
        constexpr u32 kSize = 256u;
        std::vector<u8> texels(static_cast<usize>(kSize) * kSize * 4u);
        for (u32 y = 0u; y < kSize; ++y) {
            for (u32 x = 0u; x < kSize; ++x) {
                const auto& c = ((x + y) & 1u) == 0u ? a : b;
                std::copy(c.begin(), c.end(),
                          texels.begin() + static_cast<std::ptrdiff_t>((y * kSize + x) * 4u));
            }
        }
        return textures.bindlessIndex(
            textures.createTextureRgba8(kSize, kSize, texels, srgb, true, false, "Checkerboard")
                .takeValue());
    };
    const auto emissive = [&](u32 slot) {
        return scene::MaterialBuilder{}
            .baseColor(0.0f, 0.0f, 0.0f)
            .roughness(1.0f)
            .emission(kNits, kNits, kNits)
            .emissiveTexture(slot, textures.defaultPbrSamplerIndex());
    };
    const auto expect = [&](f32 value, f32 wanted, const std::string& what) {
        fx.check(std::abs(value / kNits - wanted) < 0.02f, what + ": " +
                                                               std::to_string(value / kNits) +
                                                               " instead of " +
                                                               std::to_string(wanted));
    };
    const std::array<u8, 4> black{0u, 0u, 0u, 255u};
    const std::array<u8, 4> white{255u, 255u, 255u, 255u};
    expect(farPixel(emissive(checkerboard(black, white, true)).build(), false).g, 0.5f,
           "sRGB checkerboard");
    expect(farPixel(emissive(checkerboard(black, white, false)).build(), false).g, 0.5f,
           "UNORM checkerboard");
    // A flat colour stays itself through every mip: sRGB 128 is 0.2159
    const std::array<u8, 4> grey{128u, 128u, 128u, 255u};
    expect(farPixel(emissive(checkerboard(grey, grey, true)).build(), false).g, 0.2159f,
           "flat sRGB colour");
    // Alpha is not a colour: half covered is an opacity of one half
    const auto holes = checkerboard({255u, 255u, 255u, 0u}, white, true);
    const HdrPixel half = farPixel(scene::MaterialBuilder{}
                                       .roughness(1.0f)
                                       .emission(kNits, kNits, kNits)
                                       .albedoTexture(holes, textures.defaultPbrSamplerIndex())
                                       .opacity(0.98f)
                                       .build(),
                                   true);
    // Two layers, the faces of the plate: 1 - (1 - 0.49)^2 = 0.74
    fx.check(half.g > 0.68f * kNits && half.g < 0.82f * kNits,
             "alpha of the sRGB checkerboard: " + std::to_string(half.g / kNits));
    textures.shutdown();
}

} // namespace

int main() {
    test::RenderFixture fx("CyveylTextureFilteringRegression", kW, kH);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    testMipSelection(fx);
    testGeneratedMips(fx);
    return fx.finish();
}
