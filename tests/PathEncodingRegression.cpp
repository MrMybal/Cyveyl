// File paths outside ASCII: the library reads and writes the same files whatever the letters of
// their folder. Paths given as text are UTF-8 (cyveyl/core/Path.h). Each part runs in a folder with
// an accent, which the Windows code pages have, and in a Japanese one, which most do not.
//  * RHI B1: StreamingManager::registerStreamedMeshFromFile.
#include "RenderFixture.h"

#include <cyprisme/cook/Writer.h>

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

} // namespace

int main() {
    test::RenderFixture fx("CyveylPathEncodingRegression", 64u, 64u);
    if (const int rc = fx.init(); rc != 0) {
        return rc;
    }
    TempDir temp;
    for (const char* name : {kAccent, kJapanese}) {
        fs::create_directories(temp.path / fromUtf8(name));
    }
    for (const char* name : {kAccent, kJapanese}) {
        const std::string label = name == kAccent ? kAccentLabel : kJapaneseLabel;
        const fs::path dir = temp.path / fromUtf8(name);
        testStreamedMesh(fx, dir, label);
    }
    return fx.finish();
}
