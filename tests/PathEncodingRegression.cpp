// File paths outside ASCII: the library reads and writes the same files whatever the letters of
// their folder. Paths given as text are UTF-8 (cyveyl/core/Path.h). Each part runs in a folder with
// an accent, which the Windows code pages have, and in a Japanese one, which most do not.
//  * RHI B1: StreamingManager::registerStreamedMeshFromFile.
//  * RHI B2: DeviceDesc::pipelineCachePath and Device::savePipelineCache.
//  * RHI A1, B5: textures, environments, glTF, captures, shaders and what they include; the names
//    of the files too are in these letters.
#include "RenderFixture.h"

#include <cyprisme/cook/Writer.h>
#if CYVEYL_HAS_GLTF
#include "cyveyl/scene/GltfSceneLoader.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>

using namespace cyveyl;
namespace fs = std::filesystem;

namespace {

// UTF-8 bytes of the letters below, whatever the encoding the compiler gives this file
constexpr const char* kAccent = "\xC3\x89lodie \xC3\xA9t\xC3\xA9";           // Élodie été
constexpr const char* kJapanese = "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E"; // 日本語

// No conversion of the library under test here
fs::path fromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

constexpr const char* kAccentLabel = "the accented folder";
constexpr const char* kJapaneseLabel = "the Japanese folder";

bool cyprismeTakesUtf8(const fs::path& file) {
    const std::u8string name = file.u8string();
    return cyprisme::FilePageIoBackend::create(std::string(name.begin(), name.end())).isOk();
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / "cyveyl_path_encoding_regression";
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void writeFile(const fs::path& path, const void* data, usize size) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
}

// The Status of `call`, an exception being a failure of its own
template <typename F>
Status guarded(test::RenderFixture& fx, const std::string& what, F&& call) {
    try {
        return call();
    } catch (const std::exception& e) {
        fx.check(false, what + ": exception: " + e.what());
        return Status::error(StatusCode::InternalError, e.what());
    }
}

void testStreamedMesh(test::RenderFixture& fx, const fs::path& dir, const std::string& label) {
    cyprisme::CookSettings cfg{};
    cfg.buildClusterDag = true;
    const cyprisme::CyprismeAsset asset =
        cyprisme::cookMesh(test::makeBox(50.0f, 50.0f, 50.0f), cfg).takeValue().asset;
    const auto bytes = cyprisme::writeCyprismeToMemory(asset).takeValue();
    const fs::path file = dir / "m.cyprisme";
    writeFile(file, bytes.data(), bytes.size());

    scene::GpuScene scene(fx.device());
    scene::StreamingManager streaming;
    fx.check(streaming
                 .initialize(fx.device(), fx.shaders(),
                             fs::path(CYVEYL_SOURCE_DIR) / "shaders",
                             fs::path(CYVEYL_SHADER_BINARY_DIR))
                 .isOk(),
             "StreamingManager::initialize");
    const auto mesh = scene.uploadAsset(asset, "Streamed").takeValue();
    const Status st = guarded(fx, "mesh in " + label, [&] {
        return streaming.registerStreamedMeshFromFile(scene, mesh, asset, file, {});
    });
    // Cyprisme opens files by a UTF-8 name since 0.8.1; an older one cannot open what has no name
    // in the code page of the system, and says so.
    if (cyprismeTakesUtf8(file)) {
        fx.check(st.isOk(), "mesh in " + label + ": " + st.message);
    } else {
        std::printf("[INFO] this Cyprisme does not take UTF-8 file names\n");
        fx.check(st.isOk() || (label == kJapaneseLabel && st.code == StatusCode::IoError),
                 "mesh in " + label + ": " + st.message);
    }
    const auto other = scene.uploadAsset(asset, "Missing").takeValue();
    const Status missing = guarded(fx, "missing mesh in " + label, [&] {
        return streaming.registerStreamedMeshFromFile(scene, other, asset, dir / "absent.cyprisme", {});
    });
    fx.check(missing.code == StatusCode::IoError, "missing mesh in " + label + ": an error");
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    streaming.shutdown();
}

void testPipelineCache(test::RenderFixture& fx, const fs::path& dir, const std::string& dirUtf8,
                       const std::string& label) {
    const std::string cache = dirUtf8 + "/pipelines.cache";
    const auto makeDevice = [&] {
        rhi::DeviceDesc dd{};
        dd.applicationName = "CyveylPathEncodingRegression.Cache";
        dd.headless = true;
        dd.pipelineCachePath = cache;
        test::applyValidationPolicy(dd);
        auto res = rhi::createVulkanDevice(dd);
        fx.check(res.hasValue(), "device with a pipeline cache in " + label);
        return res;
    };
    {
        auto device = makeDevice();
        if (!device) {
            return;
        }
        fx.check(!device.value()->pipelineCacheLoadedFromDisk(), label + ": no cache yet");
        fx.check(device.value()->savePipelineCache(dirUtf8 + "/saved.cache").isOk(),
                 "savePipelineCache in " + label);
        fx.check(fs::exists(dir / "saved.cache"), "savePipelineCache wrote in " + label);
    }
    fx.check(fs::exists(dir / "pipelines.cache"), "the device saved its cache in " + label);
    auto again = makeDevice();
    fx.check(again && again.value()->pipelineCacheLoadedFromDisk(),
             "the cache is read again from " + label);
    // Text in the system's own encoding, what path.string() gives, still finds the file
    try {
        fx.check(again && again.value()->savePipelineCache((dir / "native.cache").string()).isOk() &&
                     fs::exists(dir / "native.cache"),
                 "savePipelineCache(path.string()) in " + label);
    } catch (const std::system_error&) {
        std::printf("[INFO] %s has no name in the code page of the system\n", label.c_str());
    }
    // Nothing beside: a wrong decoding makes a folder of its own
    usize entries = 0u;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(dir.parent_path())) {
        ++entries;
    }
    fx.check(entries == 2u, label + ": " + std::to_string(entries) + " folders instead of 2");
}

void writeText(const fs::path& path, const std::string& text) {
    writeFile(path, text.data(), text.size());
}

// The message of an error names the file in UTF-8
void checkNames(test::RenderFixture& fx, const Status& st, const std::string& name,
                const std::string& what) {
    fx.check(!st.isOk() && st.message.find(name) != std::string::npos,
             what + ": the error does not name the file: " + st.message);
}

void testTextures(test::RenderFixture& fx, const fs::path& dir, const std::string& name) {
    scene::TextureManager textures(fx.device());
    fx.check(textures.initialize().isOk(), "TextureManager::initialize");
    const fs::path base = dir / fromUtf8(name);
    const auto with = [&](const char* extension) {
        fs::path p = base;
        p += extension;
        return p;
    };
    scene::Ktx2ImageData image{};
    image.format = rhi::Format::RGBA8_UNORM;
    image.width = image.height = 4u;
    image.mipLevels = 1u;
    image.mips = {std::vector<u8>(64u, u8{128u})};
    const auto ktx = scene::TextureManager::writeKtx2ToMemory(image).takeValue();
    writeFile(with(".ktx2"), ktx.data(), ktx.size());
    const Status texture = guarded(fx, name + ".ktx2", [&] {
        return textures.loadKtx2FromFile(with(".ktx2")).status();
    });
    fx.check(texture.isOk(), name + ".ktx2: " + texture.message);
    checkNames(fx, guarded(fx, "absent.ktx2", [&] {
        return textures.loadKtx2FromFile(dir / fromUtf8(name) / "absent.ktx2").status();
    }), name, "absent.ktx2");

    scene::HdrImageData sky{};
    sky.width = 16u;
    sky.height = 8u;
    sky.rgba32f.assign(16u * 8u * 4u, 0.5f);
    const auto hdr = scene::TextureManager::writeRadianceHdrToMemory(sky).takeValue();
    writeFile(with(".hdr"), hdr.data(), hdr.size());
    const Status environment = guarded(fx, name + ".hdr", [&] {
        return textures.loadHdrEnvironmentFromFile(with(".hdr")).status();
    });
    fx.check(environment.isOk(), name + ".hdr: " + environment.message);
    checkNames(fx, guarded(fx, "absent.hdr", [&] {
        return textures.loadHdrEnvironmentFromFile(dir / fromUtf8(name) / "absent.hdr").status();
    }), name, "absent.hdr");
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
    textures.shutdown();
}

#if CYVEYL_HAS_GLTF
void testGltf(test::RenderFixture& fx, const fs::path& dir, const std::string& name, bool japanese) {
    const f32 positions[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const u16 indices[4] = {0u, 1u, 2u, 0u};
    std::vector<u8> bin(44u);
    std::memcpy(bin.data(), positions, sizeof(positions));
    std::memcpy(bin.data() + 36u, indices, sizeof(indices));
    const auto json = [](const std::string& uri) {
        std::string s = R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                        R"("nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":)"
                        R"({"POSITION":0},"indices":1}]}],"accessors":[{"bufferView":0,)"
                        R"("componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],)"
                        R"("max":[1,1,0]},{"bufferView":1,"componentType":5123,"count":3,)"
                        R"("type":"SCALAR"}],"bufferViews":[{"buffer":0,"byteLength":36},)"
                        R"({"buffer":0,"byteOffset":36,"byteLength":6}],"buffers":[{)";
        s += uri.empty() ? "" : "\"uri\":\"" + uri + "\",";
        s += R"("byteLength":44}]})";
        while (s.size() % 4u != 0u) {
            s += ' ';
        }
        return s;
    };
    const auto load = [&](const fs::path& file) {
        scene::GpuScene scene(fx.device());
        const Status st = guarded(fx, "glTF " + name, [&] {
            return scene::GltfSceneLoader::loadFromFile(file, scene, {}).status();
        });
        fx.check(fx.device().waitIdle().isOk(), "waitIdle");
        return st;
    };
    // Everything in one file
    std::vector<u8> glb;
    const auto put = [&](u32 v) {
        for (u32 i = 0u; i < 4u; ++i) {
            glb.push_back(static_cast<u8>(v >> (8u * i)));
        }
    };
    const std::string text = json("");
    put(0x46546C67u);
    put(2u);
    put(static_cast<u32>(12u + 8u + text.size() + 8u + bin.size()));
    put(static_cast<u32>(text.size()));
    put(0x4E4F534Au);
    glb.insert(glb.end(), text.begin(), text.end());
    put(static_cast<u32>(bin.size()));
    put(0x004E4942u);
    glb.insert(glb.end(), bin.begin(), bin.end());
    const fs::path one = dir / fromUtf8(name + ".glb");
    writeFile(one, glb.data(), glb.size());
    Status st = load(one);
    fx.check(st.isOk(), name + ".glb: " + st.message);
    // The geometry beside: Cyprisme opens it, by a UTF-8 name since 0.8.1
    writeFile(dir / "geometry.bin", bin.data(), bin.size());
    const fs::path two = dir / fromUtf8(name + ".gltf");
    writeText(two, json("geometry.bin"));
    st = load(two);
    fx.check(st.isOk() || (japanese && !cyprismeTakesUtf8(two)), name + ".gltf: " + st.message);
    checkNames(fx, load(dir / fromUtf8(name) / "absent.glb"), name, "absent.glb");
}
#endif

void testCaptures(test::RenderFixture& fx, const fs::path& dir, const std::string& name) {
    scene::GpuScene scene(fx.device());
    (void)scene.addInstance({scene.uploadAsset(test::cookBox(50.0f, 50.0f, 50.0f), "Box").takeValue(),
                             {200.0, 0.0, 0.0}, {}, {1.0f, 1.0f, 1.0f}, 0u});
    scene::Camera camera;
    camera.setPerspective(1.0f, 64u, 64u, 10.0f);
    camera.lookAt({0.0, 0.0, 0.0}, {200.0, 0.0, 0.0});
    fx.check(fx.renderer()
                 .renderFrame(scene, camera, fx.target,
                              test::plainSettings(renderer::RenderMode::RasterPure))
                 .isOk(),
             "renderFrame");
    const auto capture = [&](const fs::path& file) {
        return guarded(fx, "capture " + name, [&] {
            return fx.renderer().captureLdrTextureToFile(
                fx.target.colorTarget, {64u, 64u}, fx.target.finalLayout, file, fx.target.finalLayout);
        });
    };
    // The extension too: it is only compared with the known ones
    for (const std::string& file : {name + ".bmp", name + ".ppm", "capture." + name}) {
        const Status st = capture(dir / "captures" / fromUtf8(file));
        fx.check(st.isOk() && fs::exists(dir / "captures" / fromUtf8(file)),
                 "capture " + file + ": " + st.message);
    }
    fs::create_directories(dir / fromUtf8(name + ".folder"));
    checkNames(fx, capture(dir / fromUtf8(name + ".folder")), name, "capture over a folder");
    fx.check(fx.device().waitIdle().isOk(), "waitIdle");
}

void testShaders(test::RenderFixture& fx, const fs::path& dir, const std::string& name) {
    // One file includes another, in a folder of its own, both named in these letters
    const fs::path include = dir / fromUtf8(name + " include");
    fs::create_directories(include);
    writeText(include / fromUtf8(name + ".slang"), "static const uint kValue = VALUE;\n");
    const fs::path source = dir / fromUtf8(name + "-main.slang");
    writeText(source, "#include \"" + name +
                          ".slang\"\nRWStructuredBuffer<uint> gOut;\n"
                          "[shader(\"compute\")] [numthreads(1,1,1)]\n"
                          "void mainCS() { gOut[0] = kValue; }\n");
    shader::ShaderCompileRequest request{};
    request.sourcePath = source;
    request.entryPoint = "mainCS";
    request.includeDirs = {include};
    request.defines = {"VALUE=7u"};
    shader::ShaderSystem shaders;
    std::vector<fs::path> files;
    (void)guarded(fx, "dependencies of " + name, [&] {
        files = shaders.collectSourceDependencies(request);
        return Status::ok();
    });
    fx.check(files.size() == 2u, "dependencies of " + name + "-main.slang: " +
                                     std::to_string(files.size()) + " files instead of 2");
    // The list slangc writes beside a SPIR-V file is in UTF-8
    const fs::path spv = dir / fromUtf8(name + ".spv");
    fs::path list = spv;
    list += ".d";
    const fs::path extra = include / fromUtf8(name + "2.slang");
    writeText(extra, "\n");
    const auto extraText = extra.generic_u8string();
    std::string escaped;
    for (const char c : std::string(extraText.begin(), extraText.end())) {
        escaped += c == ' ' ? "\\ " : std::string(1u, c);
    }
    writeText(list, "out.spv: " + escaped + "\n");
    request.precompiledSpirvPath = spv;
    (void)guarded(fx, "list of " + name, [&] {
        files = shaders.collectSourceDependencies(request);
        return Status::ok();
    });
    fx.check(files.size() == 3u && fs::exists(files.back()),
             "the files named by " + name + ".spv.d are not found");

    const Status compiled = guarded(fx, "compile " + name, [&] {
        return shaders.compileSlangFile(request).status();
    });
    if (compiled.code == StatusCode::UnsupportedFeature) {
        std::printf("[INFO] this build does not compile shaders at run time\n");
    } else {
        fx.check(compiled.isOk(), "compile " + name + ": " + compiled.message);
        // A compiler that is itself in such a folder, found by the environment
#if defined(_WIN32)
        const fs::path bin = dir / fromUtf8(name + " slang") / "bin";
        fs::create_directories(bin);
        std::error_code ec;
        const fs::path real = shaders.slangCompilerPath();
        for (const auto& e : fs::directory_iterator(real.parent_path())) {
            if (e.is_regular_file()) {
                fs::create_hard_link(e.path(), bin / e.path().filename(), ec);
                if (ec) {
                    fs::copy_file(e.path(), bin / e.path().filename(), ec);
                }
            }
        }
        wchar_t* before = nullptr;
        size_t size = 0u;
        (void)_wdupenv_s(&before, &size, L"CYVEYL_SLANG_DIR");
        (void)_wputenv_s(L"CYVEYL_SLANG_DIR", bin.parent_path().c_str());
        const Status moved = guarded(fx, "slangc in " + name, [&] {
            shader::ShaderSystem other;
            fx.check(other.slangCompilerPath() == bin / "slangc.exe",
                     "slangc was not found in " + name);
            return other.compileSlangFile(request).status();
        });
        fx.check(moved.isOk(), "slangc in " + name + ": " + moved.message);
        (void)_wputenv_s(L"CYVEYL_SLANG_DIR", before != nullptr ? before : L"");
        std::free(before);
#endif
    }
    request.sourcePath = dir / fromUtf8(name) / "absent.slang";
    if (shaders.hasSlangCompiler()) {
        checkNames(fx, guarded(fx, "absent.slang", [&] {
            return shaders.compileSlangFile(request).status();
        }), name, "absent.slang");
    }
    checkNames(fx, guarded(fx, "absent.spv", [&] {
        return shader::ShaderSystem::loadSpirvFile(dir / fromUtf8(name) / "absent.spv").status();
    }), name, "absent.spv");
}

} // namespace

int main() {
    test::RenderFixture fx("CyveylPathEncodingRegression", 64u, 64u);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    TempDir temp;
    const auto tempUtf8 = temp.path.u8string();
    const std::string root(tempUtf8.begin(), tempUtf8.end());
    for (const char* name : {kAccent, kJapanese}) {
        fs::create_directories(temp.path / fromUtf8(name));
    }
    for (const char* name : {kAccent, kJapanese}) {
        const std::string label = name == kAccent ? kAccentLabel : kJapaneseLabel;
        const fs::path dir = temp.path / fromUtf8(name);
        testStreamedMesh(fx, dir, label);
        testPipelineCache(fx, dir, root + "/" + name, label);
        testTextures(fx, dir, name);
#if CYVEYL_HAS_GLTF
        testGltf(fx, dir, name, name == kJapanese);
#endif
        testCaptures(fx, dir, name);
        testShaders(fx, dir, name);
    }
    return fx.finish();
}
