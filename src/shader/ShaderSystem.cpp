#include "debug/Trace.h"
#include "cyveyl/shader/ShaderSystem.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_set>

#if defined(CYVEYL_HAS_SLANG_RUNTIME) && CYVEYL_HAS_SLANG_RUNTIME
#    include <slang-com-ptr.h>
#    include <slang.h>
#endif

namespace cyveyl::shader {

namespace {

constexpr u32 kSpirvMagic = 0x07230203u;
constexpr u16 kOpCapability = 17u;
constexpr u16 kOpEntryPoint = 15u;
constexpr u16 kOpVariable = 59u;
constexpr u32 kCapPhysicalStorageBufferAddresses = 5347u;
constexpr u32 kStorageClassPushConstant = 9u;

rhi::ShaderStage executionModelToStage(u32 model) noexcept {
    switch (model) {
    case 0u:
        return rhi::ShaderStage::Vertex;
    case 4u:
        return rhi::ShaderStage::Fragment;
    case 5u:
        return rhi::ShaderStage::Compute;
    case 5313u:
        return rhi::ShaderStage::RayGen;
    case 5315u:
        return rhi::ShaderStage::AnyHit;
    case 5316u:
        return rhi::ShaderStage::ClosestHit;
    case 5317u:
        return rhi::ShaderStage::Miss;
    case 5364u:
        return rhi::ShaderStage::Task;
    case 5365u:
        return rhi::ShaderStage::Mesh;
    default:
        return rhi::ShaderStage::None;
    }
}

// Cyngine: CYVEYL_RUNTIME_SLANGC=0 removes the slangc process (std::system) from the library:
// shaders are then loaded from their precompiled SPIR-V only, whatever the dates of the sources.
#ifndef CYVEYL_RUNTIME_SLANGC
#define CYVEYL_RUNTIME_SLANGC 1
#endif

// Keep in sync with CYVEYL_SLANGC_COMMON_FLAGS / CYVEYL_SLANGC_LAYOUT_FLAGS (cmake/SlangShaders.cmake)
// so runtime / hot-reload compiles produce the same SPIR-V as the build-time precompilation.
[[maybe_unused]] constexpr const char* kSlangcCommonFlags[] = {"-target", "spirv", "-profile", "spirv_1_6",
                                              "-emit-spirv-directly", "-Wno-41012", "-Wno-39001"};
[[maybe_unused]] constexpr const char* kSlangcLayoutFlags[] = {"-fvk-use-entrypoint-name", "-fvk-use-scalar-layout"};

[[maybe_unused]] std::string quoteArg(const std::string& arg) {
    std::string out = "\"";
    for (char c : arg) {
        if (c == '"') {
            out += "\\\"";
        } else {
            out += c;
        }
    }
    out += "\"";
    return out;
}

[[maybe_unused]] std::string readEnvVar(const char* name) {
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string val(buf);
        std::free(buf);
        return val;
    }
    return {};
#else
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string{};
#endif
}

std::string readTextFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string trimCopy(const std::string& in) {
    usize b = 0u;
    usize e = in.size();
    while (b < e && std::isspace(static_cast<unsigned char>(in[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(in[e - 1u]))) --e;
    return in.substr(b, e - b);
}

// Extracts the module / file references of one Slang source line:
//   import a.b.c;   import "x/y.slang";   __include a.b;   #include "x/y.slang"
void parseDependencyLine(const std::string& rawLine, std::vector<std::string>& outModules,
                         std::vector<std::string>& outFiles) {
    std::string line = trimCopy(rawLine);
    if (line.rfind("//", 0) == 0) {
        return;
    }
    auto takeQuoted = [&](const std::string& rest) {
        const usize q0 = rest.find('"');
        const usize q1 = (q0 == std::string::npos) ? q0 : rest.find('"', q0 + 1u);
        if (q0 != std::string::npos && q1 != std::string::npos) {
            outFiles.push_back(rest.substr(q0 + 1u, q1 - q0 - 1u));
            return true;
        }
        return false;
    };
    std::string rest;
    if (line.rfind("#include", 0) == 0) {
        (void)takeQuoted(line.substr(8u));
        return;
    }
    if (line.rfind("import ", 0) == 0 || line.rfind("import\t", 0) == 0) {
        rest = line.substr(7u);
    } else if (line.rfind("__include ", 0) == 0) {
        rest = line.substr(10u);
    } else if (line.rfind("__exported import ", 0) == 0) {
        rest = line.substr(18u);
    } else {
        return;
    }
    if (takeQuoted(rest)) {
        return;
    }
    const usize semi = rest.find(';');
    std::string mod = trimCopy(rest.substr(0u, semi));
    if (!mod.empty()) {
        outModules.push_back(mod);
    }
}

// Parses a Makefile-style depfile ("target: dep1 dep2 \\\n dep3", spaces escaped as "\ ").
std::vector<std::filesystem::path> parseDepfile(const std::filesystem::path& depfile) {
    std::vector<std::filesystem::path> out;
    const std::string text = readTextFile(depfile);
    if (text.empty()) {
        return out;
    }
    usize pos = text.find(": ");
    if (pos == std::string::npos) {
        pos = text.find(":\n");
    }
    if (pos == std::string::npos) {
        return out;
    }
    std::string cur;
    for (usize i = pos + 1u; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '\\' && i + 1u < text.size() && text[i + 1u] == ' ') {
            cur.push_back(' ');
            ++i;
        } else if (c == '\\' && i + 1u < text.size() &&
                   (text[i + 1u] == '\n' || text[i + 1u] == '\r')) {
            // line continuation
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) {
                out.emplace_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.emplace_back(cur);
    }
    return out;
}

} // namespace

#if defined(CYVEYL_HAS_SLANG_RUNTIME) && CYVEYL_HAS_SLANG_RUNTIME
struct ShaderSystem::InProcessSlang {
    std::mutex mutex;
    Slang::ComPtr<slang::IGlobalSession> globalSession;
    bool creationFailed = false;
};
#else
struct ShaderSystem::InProcessSlang {};
#endif

const char* slangStageName(rhi::ShaderStage stage) noexcept {
    switch (stage) {
    case rhi::ShaderStage::Vertex:
        return "vertex";
    case rhi::ShaderStage::Fragment:
        return "fragment";
    case rhi::ShaderStage::Compute:
        return "compute";
    case rhi::ShaderStage::Task:
        return "amplification";
    case rhi::ShaderStage::Mesh:
        return "mesh";
    case rhi::ShaderStage::RayGen:
        return "raygeneration";
    case rhi::ShaderStage::AnyHit:
        return "anyhit";
    case rhi::ShaderStage::ClosestHit:
        return "closesthit";
    case rhi::ShaderStage::Miss:
        return "miss";
    case rhi::ShaderStage::None:
        return "compute";
    }
    return "compute";
}

ShaderSystem::ShaderSystem(rhi::Device* device) : device_(device) {
    discoverDefaultCompiler();
}

ShaderSystem::~ShaderSystem() {
    clear();
}

void ShaderSystem::discoverDefaultCompiler() {
#if CYVEYL_RUNTIME_SLANGC
    // Lookup order (an explicit setSlangCompilerPath() always overrides the result):
    //   1. CYVEYL_SLANGC   env var: full path to the slangc executable
    //   2. CYVEYL_SLANG_DIR env var: Slang SDK root (bin/slangc)
    //   3. CYVEYL_DEFAULT_SLANGC_PATH (only when CMake CYVEYL_EMBED_SLANGC_PATH=ON)
    //   4. SLANG_DIR / VULKAN_SDK env vars (bin/slangc)
    //   5. PATH
    const std::string exeName =
#if defined(_WIN32)
        "slangc.exe";
#else
        "slangc";
#endif
    namespace fs = std::filesystem;
    auto exists = [](const fs::path& p) {
        std::error_code ec;
        return !p.empty() && fs::is_regular_file(p, ec);
    };
    auto fromRoot = [&](const std::string& rootStr) -> fs::path {
        if (rootStr.empty()) {
            return {};
        }
        const fs::path root(rootStr);
        for (const auto& sub : {root / "bin" / exeName, root / "Bin" / exeName, root / exeName}) {
            if (exists(sub)) {
                return sub;
            }
        }
        return {};
    };

    if (const std::string direct = readEnvVar("CYVEYL_SLANGC"); exists(fs::path(direct))) {
        slangcPath_ = fs::path(direct);
        return;
    }
    if (auto p = fromRoot(readEnvVar("CYVEYL_SLANG_DIR")); !p.empty()) {
        slangcPath_ = p;
        return;
    }
#if defined(CYVEYL_DEFAULT_SLANGC_PATH)
    {
        const fs::path configured(CYVEYL_DEFAULT_SLANGC_PATH);
        if (exists(configured)) {
            slangcPath_ = configured;
            return;
        }
    }
#endif
    for (const char* var : {"SLANG_DIR", "VULKAN_SDK"}) {
        if (auto p = fromRoot(readEnvVar(var)); !p.empty()) {
            slangcPath_ = p;
            return;
        }
    }
    const std::string pathVar = readEnvVar("PATH");
#if defined(_WIN32)
    constexpr char kSep = ';';
#else
    constexpr char kSep = ':';
#endif
    usize start = 0u;
    while (start <= pathVar.size()) {
        const usize end = pathVar.find(kSep, start);
        std::string dir = pathVar.substr(start, end == std::string::npos ? std::string::npos
                                                                         : end - start);
        if (dir.size() >= 2u && dir.front() == '"' && dir.back() == '"') {
            dir = dir.substr(1u, dir.size() - 2u);
        }
        if (!dir.empty() && exists(fs::path(dir) / exeName)) {
            slangcPath_ = fs::path(dir) / exeName;
            return;
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1u;
    }
#endif // CYVEYL_RUNTIME_SLANGC
}

void ShaderSystem::setSlangCompilerPath(std::filesystem::path slangcPath) {
    slangcPath_ = std::move(slangcPath);
}

bool ShaderSystem::hasSlangCompiler() const noexcept {
#if !CYVEYL_RUNTIME_SLANGC
    return false;
#else
    return !slangcPath_.empty() && std::filesystem::exists(slangcPath_);
#endif
}

bool ShaderSystem::hasInProcessSlangRuntime() const noexcept {
#if defined(CYVEYL_HAS_SLANG_RUNTIME) && CYVEYL_HAS_SLANG_RUNTIME
    return true;
#else
    return false;
#endif
}

void ShaderSystem::addDefaultIncludeDir(std::filesystem::path dir) {
    defaultIncludeDirs_.push_back(std::move(dir));
}

Result<SpirvReflection> ShaderSystem::inspectSpirv(std::span<const u32> spirv) {
    CYVEYL_TRACE_SCOPE("Cyveyl.ShaderSystem.inspectSpirv");
    if (spirv.size() < 5u) {
        return Result<SpirvReflection>::error(StatusCode::InvalidSpirv,
                                              "SPIR-V stream shorter than 5-word header");
    }
    if (spirv[0] != kSpirvMagic) {
        return Result<SpirvReflection>::error(StatusCode::InvalidSpirv,
                                              "Invalid SPIR-V magic number");
    }

    SpirvReflection refl{};
    refl.versionMajor = (spirv[1] >> 16u) & 0xFFu;
    refl.versionMinor = (spirv[1] >> 8u) & 0xFFu;
    refl.wordCount = static_cast<u32>(spirv.size());

    usize offset = 5u;
    while (offset < spirv.size()) {
        const u32 header = spirv[offset];
        const u16 opcode = static_cast<u16>(header & 0xFFFFu);
        const u16 wordCount = static_cast<u16>(header >> 16u);
        if (wordCount == 0u || offset + wordCount > spirv.size()) {
            return Result<SpirvReflection>::error(StatusCode::InvalidSpirv,
                                                  "Corrupt SPIR-V instruction word count");
        }

        if (opcode == kOpCapability && wordCount >= 2u) {
            if (spirv[offset + 1u] == kCapPhysicalStorageBufferAddresses) {
                refl.usesBufferDeviceAddress = true;
            }
        } else if (opcode == kOpEntryPoint && wordCount >= 4u) {
            SpirvEntryPointInfo ep{};
            ep.stage = executionModelToStage(spirv[offset + 1u]);
            // Name is a null-terminated UTF-8 string starting at word offset + 3
            const char* namePtr = reinterpret_cast<const char*>(&spirv[offset + 3u]);
            const usize maxBytes = static_cast<usize>(wordCount - 3u) * sizeof(u32);
            usize len = 0u;
            while (len < maxBytes && namePtr[len] != '\0') {
                ++len;
            }
            ep.name.assign(namePtr, len);
            refl.entryPoints.push_back(std::move(ep));
        } else if (opcode == kOpVariable && wordCount >= 4u) {
            if (spirv[offset + 3u] == kStorageClassPushConstant) {
                refl.usesPushConstants = true;
            }
        }

        offset += wordCount;
    }

    return refl;
}

Result<CompiledShader> ShaderSystem::loadSpirvFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Result<CompiledShader>::error(StatusCode::IoError,
                                             "Failed to open SPIR-V file: " + path.string());
    }
    const auto fileSize = ifs.tellg();
    if (fileSize <= 0 || (static_cast<u64>(fileSize) % 4ull) != 0ull) {
        return Result<CompiledShader>::error(StatusCode::InvalidSpirv,
                                             "SPIR-V file size invalid or not 4-byte aligned: " +
                                                 path.string());
    }

    CompiledShader out{};
    out.spirv.resize(static_cast<usize>(fileSize) / sizeof(u32));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out.spirv.data()), fileSize)) {
        return Result<CompiledShader>::error(StatusCode::IoError,
                                             "Failed to read SPIR-V file: " + path.string());
    }

    auto refl = inspectSpirv(out.spirv);
    if (!refl) {
        return refl.status();
    }
    out.reflection = refl.takeValue();
    return out;
}

Result<CompiledShader> ShaderSystem::compileViaSlangc(const ShaderCompileRequest& request) const {
#if !CYVEYL_RUNTIME_SLANGC
    return Result<CompiledShader>::error(StatusCode::UnsupportedFeature,
                                         "This build loads precompiled SPIR-V only; no SPIR-V "
                                         "found for " + request.sourcePath.string());
#else
    if (!hasSlangCompiler()) {
        return Result<CompiledShader>::error(StatusCode::UnsupportedFeature,
                                             "No slangc compiler configured or found on system");
    }
    if (!std::filesystem::exists(request.sourcePath)) {
        return Result<CompiledShader>::error(StatusCode::NotFound,
                                             "Slang shader source not found: " +
                                                 request.sourcePath.string());
    }

    static std::atomic<u64> sCompileSeq{0ull};
    const u64 seq = sCompileSeq.fetch_add(1ull, std::memory_order_relaxed);
    const auto tmpDir = std::filesystem::temp_directory_path();
    const auto outSpv = tmpDir / ("cyveyl_slang_" + std::to_string(seq) + ".spv");
    const auto outLog = tmpDir / ("cyveyl_slang_" + std::to_string(seq) + ".log");

    std::ostringstream cmd;
#if defined(_WIN32)
    // cmd.exe strips outer quotes when the first token is quoted; wrap the whole command line.
    cmd << "\"";
#endif
    // Mirrors cmake/SlangShaders.cmake exactly: CYVEYL_SLANGC_COMMON_FLAGS, -entry, -stage,
    // CYVEYL_SLANGC_LAYOUT_FLAGS, then capabilities / include dirs / defines.
    cmd << quoteArg(slangcPath_.string()) << " " << quoteArg(request.sourcePath.string());
    for (const char* flag : kSlangcCommonFlags) {
        cmd << " " << flag;
    }
    cmd << " -entry " << quoteArg(request.entryPoint) << " -stage "
        << slangStageName(request.stage);
    for (const char* flag : kSlangcLayoutFlags) {
        cmd << " " << flag;
    }

    for (const auto& cap : request.capabilities) {
        cmd << " -capability " << quoteArg(cap);
    }
    for (const auto& inc : defaultIncludeDirs_) {
        cmd << " -I " << quoteArg(inc.string());
    }
    for (const auto& inc : request.includeDirs) {
        cmd << " -I " << quoteArg(inc.string());
    }
    for (const auto& def : request.defines) {
        cmd << " -D " << quoteArg(def);
    }

    cmd << " -o " << quoteArg(outSpv.string()) << " > " << quoteArg(outLog.string()) << " 2>&1";
#if defined(_WIN32)
    cmd << "\"";
#endif

    const int rc = std::system(cmd.str().c_str());
    const std::string diag = readTextFile(outLog);
    std::error_code ec;
    std::filesystem::remove(outLog, ec);

    if (rc != 0) {
        CYVEYL_TRACE_LOG(Error, "Cyveyl.Shader.Compile", diag.c_str());
        std::filesystem::remove(outSpv, ec);
        return Result<CompiledShader>::error(StatusCode::ShaderCompileFailed,
                                             "slangc failed (" + std::to_string(rc) + ") for " +
                                                 request.sourcePath.string() + ": " + diag);
    }

    auto loaded = loadSpirvFile(outSpv);
    std::filesystem::remove(outSpv, ec);
    if (!loaded) {
        return loaded.status();
    }
    loaded.value().diagnostics = diag;
    return loaded;
#endif // CYVEYL_RUNTIME_SLANGC
}

Result<CompiledShader> ShaderSystem::compileSlangFile(const ShaderCompileRequest& request) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.ShaderSystem.compileSlangFile");
#if defined(CYVEYL_HAS_SLANG_RUNTIME) && CYVEYL_HAS_SLANG_RUNTIME
    // In-process libslang path (fast runtime compilation & hot-reload). It mirrors the slangc
    // command line of compileViaSlangc(): spirv_1_6, direct SPIR-V, entry-point names, SCALAR
    // layout (-fvk-use-scalar-layout), defines (-D) and capabilities (-capability).
    if (!inProcess_) {
        inProcess_ = std::make_shared<InProcessSlang>();
    }
    InProcessSlang& rt = *inProcess_;
    std::lock_guard<std::mutex> lock(rt.mutex);
    if (!rt.globalSession && !rt.creationFailed) {
        // createGlobalSession is expensive (loads the core module): do it once per ShaderSystem.
        if (SLANG_FAILED(slang::createGlobalSession(rt.globalSession.writeRef()))) {
            rt.creationFailed = true;
        }
    }
    if (rt.globalSession) {
        slang::IGlobalSession* globalSession = rt.globalSession.get();
        slang::TargetDesc targetDesc{};
        targetDesc.format = SLANG_SPIRV;
        targetDesc.profile = globalSession->findProfile("spirv_1_6");
        targetDesc.flags = SLANG_TARGET_FLAG_GENERATE_SPIRV_DIRECTLY;
        // Layout options are TARGET options in Slang: -fvk-use-scalar-layout == scalar layout
        // forced on the SPIR-V target (session-level entries are ignored for layout).
        targetDesc.forceGLSLScalarBufferLayout = true;
        slang::CompilerOptionEntry targetScalarLayout{};
        targetScalarLayout.name = slang::CompilerOptionName::GLSLForceScalarLayout;
        targetScalarLayout.value.kind = slang::CompilerOptionValueKind::Int;
        targetScalarLayout.value.intValue0 = 1;
        targetDesc.compilerOptionEntries = &targetScalarLayout;
        targetDesc.compilerOptionEntryCount = 1u;

        std::vector<std::string> searchPathStrings;
        for (const auto& inc : defaultIncludeDirs_) {
            searchPathStrings.push_back(inc.string());
        }
        for (const auto& inc : request.includeDirs) {
            searchPathStrings.push_back(inc.string());
        }
        searchPathStrings.push_back(request.sourcePath.parent_path().string());

        std::vector<const char*> searchPathPtrs;
        searchPathPtrs.reserve(searchPathStrings.size());
        for (const auto& s : searchPathStrings) {
            searchPathPtrs.push_back(s.c_str());
        }

        // Preprocessor macros: "NAME" or "NAME=VALUE" (same syntax as slangc -D).
        std::vector<std::string> macroNames;
        std::vector<std::string> macroValues;
        macroNames.reserve(request.defines.size());
        macroValues.reserve(request.defines.size());
        for (const auto& def : request.defines) {
            const usize eq = def.find('=');
            macroNames.push_back(eq == std::string::npos ? def : def.substr(0u, eq));
            macroValues.push_back(eq == std::string::npos ? std::string("1") : def.substr(eq + 1u));
        }
        std::vector<slang::PreprocessorMacroDesc> macros(request.defines.size());
        for (usize i = 0u; i < macros.size(); ++i) {
            macros[i].name = macroNames[i].c_str();
            macros[i].value = macroValues[i].c_str();
        }

        std::vector<slang::CompilerOptionEntry> optionEntries;
        {
            slang::CompilerOptionEntry e{};
            e.name = slang::CompilerOptionName::VulkanUseEntryPointName;
            e.value.kind = slang::CompilerOptionValueKind::Int;
            e.value.intValue0 = 1;
            optionEntries.push_back(e);
        }
        {
            // Equivalent of slangc -fvk-use-scalar-layout (NOT ForceCLayout).
            slang::CompilerOptionEntry e{};
            e.name = slang::CompilerOptionName::GLSLForceScalarLayout;
            e.value.kind = slang::CompilerOptionValueKind::Int;
            e.value.intValue0 = 1;
            optionEntries.push_back(e);
        }
        for (const auto& cap : request.capabilities) {
            const SlangCapabilityID capId = globalSession->findCapability(cap.c_str());
            if (capId == SLANG_CAPABILITY_UNKNOWN) {
                return Result<CompiledShader>::error(StatusCode::ShaderCompileFailed,
                                                     "libslang: unknown capability '" + cap + "'");
            }
            slang::CompilerOptionEntry e{};
            e.name = slang::CompilerOptionName::Capability;
            e.value.kind = slang::CompilerOptionValueKind::Int;
            e.value.intValue0 = static_cast<int32_t>(capId);
            optionEntries.push_back(e);
        }

        slang::SessionDesc sessionDesc{};
        sessionDesc.targets = &targetDesc;
        sessionDesc.targetCount = 1;
        sessionDesc.searchPaths = searchPathPtrs.data();
        sessionDesc.searchPathCount = static_cast<SlangInt>(searchPathPtrs.size());
        sessionDesc.preprocessorMacros = macros.empty() ? nullptr : macros.data();
        sessionDesc.preprocessorMacroCount = static_cast<SlangInt>(macros.size());
        sessionDesc.compilerOptionEntries = optionEntries.data();
        sessionDesc.compilerOptionEntryCount = static_cast<uint32_t>(optionEntries.size());

        // A fresh session per compile (cheap) so edited modules are re-read on hot-reload.
        Slang::ComPtr<slang::ISession> session;
        if (SLANG_SUCCEEDED(globalSession->createSession(sessionDesc, session.writeRef()))) {
            Slang::ComPtr<slang::IBlob> diagBlob;
            const std::string modulePath = request.sourcePath.string();
            slang::IModule* mod = session->loadModule(modulePath.c_str(), diagBlob.writeRef());
            if (mod != nullptr) {
                Slang::ComPtr<slang::IEntryPoint> ep;
                if (SLANG_SUCCEEDED(mod->findEntryPointByName(request.entryPoint.c_str(),
                                                              ep.writeRef()))) {
                    slang::IComponentType* comps[] = {mod, ep.get()};
                    Slang::ComPtr<slang::IComponentType> program;
                    Slang::ComPtr<slang::IComponentType> linked;
                    Slang::ComPtr<slang::IBlob> codeBlob;
                    if (SLANG_SUCCEEDED(session->createCompositeComponentType(
                            comps, 2, program.writeRef(), diagBlob.writeRef())) &&
                        SLANG_SUCCEEDED(
                            program->link(linked.writeRef(), diagBlob.writeRef())) &&
                        SLANG_SUCCEEDED(linked->getEntryPointCode(
                            0, 0, codeBlob.writeRef(), diagBlob.writeRef())) &&
                        codeBlob && codeBlob->getBufferSize() > 0 &&
                        (codeBlob->getBufferSize() % 4) == 0) {
                        CompiledShader out{};
                        out.spirv.resize(codeBlob->getBufferSize() / sizeof(u32));
                        std::memcpy(out.spirv.data(), codeBlob->getBufferPointer(),
                                    codeBlob->getBufferSize());
                        if (diagBlob) {
                            out.diagnostics.assign(
                                static_cast<const char*>(diagBlob->getBufferPointer()),
                                diagBlob->getBufferSize());
                        }
                        auto refl = inspectSpirv(out.spirv);
                        if (!refl) {
                            return refl.status();
                        }
                        out.reflection = refl.takeValue();
                        return out;
                    }
                }
            }
            if (diagBlob) {
                std::string diag(static_cast<const char*>(diagBlob->getBufferPointer()),
                                 diagBlob->getBufferSize());
                return Result<CompiledShader>::error(StatusCode::ShaderCompileFailed,
                                                     "libslang failed: " + diag);
            }
        }
    }
#endif
    return compileViaSlangc(request);
}

std::vector<std::filesystem::path>
ShaderSystem::collectSourceDependencies(const ShaderCompileRequest& request) const {
    namespace fs = std::filesystem;
    std::vector<fs::path> result;
    if (request.sourcePath.empty()) {
        return result;
    }
    std::vector<fs::path> searchDirs = request.includeDirs;
    searchDirs.insert(searchDirs.end(), defaultIncludeDirs_.begin(), defaultIncludeDirs_.end());

    std::unordered_set<std::string> visited;
    std::vector<fs::path> stack{request.sourcePath};
    constexpr usize kMaxFiles = 512u;
    auto tryResolve = [&](const fs::path& rel, const fs::path& fromDir, fs::path& out) {
        std::error_code ec;
        if (rel.is_absolute()) {
            if (fs::exists(rel, ec)) {
                out = rel;
                return true;
            }
            return false;
        }
        std::vector<fs::path> dirs{fromDir};
        dirs.insert(dirs.end(), searchDirs.begin(), searchDirs.end());
        for (const auto& d : dirs) {
            const fs::path cand = d / rel;
            if (fs::exists(cand, ec)) {
                out = cand;
                return true;
            }
        }
        return false;
    };

    while (!stack.empty() && result.size() < kMaxFiles) {
        fs::path file = stack.back();
        stack.pop_back();
        std::error_code ec;
        const fs::path canon = fs::weakly_canonical(file, ec);
        const std::string key = (ec ? file : canon).generic_string();
        if (!visited.insert(key).second) {
            continue;
        }
        result.push_back(file);

        std::ifstream ifs(file, std::ios::binary);
        if (!ifs) {
            continue;
        }
        std::vector<std::string> modules;
        std::vector<std::string> files;
        std::string line;
        while (std::getline(ifs, line)) {
            parseDependencyLine(line, modules, files);
        }
        const fs::path fromDir = file.parent_path();
        for (const auto& f : files) {
            fs::path resolved;
            if (tryResolve(fs::path(f), fromDir, resolved)) {
                stack.push_back(resolved);
            }
        }
        for (const auto& m : modules) {
            // a.b.c -> a/b/c.slang (Slang also accepts '_' for '-' in file names)
            std::string relStr = m;
            std::replace(relStr.begin(), relStr.end(), '.', '/');
            fs::path resolved;
            if (tryResolve(fs::path(relStr + ".slang"), fromDir, resolved)) {
                stack.push_back(resolved);
                continue;
            }
            std::string dashed = relStr;
            std::replace(dashed.begin(), dashed.end(), '_', '-');
            if (dashed != relStr && tryResolve(fs::path(dashed + ".slang"), fromDir, resolved)) {
                stack.push_back(resolved);
            }
        }
    }

    // slangc -depfile output next to the precompiled SPIR-V (exact dependency list when present).
    if (!request.precompiledSpirvPath.empty()) {
        fs::path dep = request.precompiledSpirvPath;
        dep += ".d";
        std::error_code ec;
        if (fs::exists(dep, ec)) {
            for (auto& d : parseDepfile(dep)) {
                std::error_code ec2;
                const fs::path canon = fs::weakly_canonical(d, ec2);
                if (visited.insert((ec2 ? d : canon).generic_string()).second) {
                    result.push_back(d);
                }
            }
        }
    }
    return result;
}

bool ShaderSystem::newestWriteTime(std::span<const std::filesystem::path> files,
                                   std::filesystem::file_time_type& outTime) {
    bool any = false;
    for (const auto& dep : files) {
        std::error_code ec;
        const auto t = std::filesystem::last_write_time(dep, ec);
        if (ec) {
            continue;
        }
        if (!any || t > outTime) {
            outTime = t;
        }
        any = true;
    }
    return any;
}

Result<rhi::ShaderHandle> ShaderSystem::registerShader(std::string key,
                                                       const ShaderCompileRequest& request,
                                                       ShaderReloadCallback onReload) {
    CYVEYL_TRACE_SCOPE("Cyveyl.ShaderSystem.registerShader");
    if (device_ == nullptr) {
        return Result<rhi::ShaderHandle>::error(StatusCode::InvalidArgument,
                                                "ShaderSystem requires an active rhi::Device");
    }

    Result<CompiledShader> compiled =
        Result<CompiledShader>::error(StatusCode::NotFound, "No shader source or SPIR-V provided");

    const bool hasPrecompiled =
        !request.precompiledSpirvPath.empty() &&
        std::filesystem::exists(request.precompiledSpirvPath);
    const bool hasSource =
        !request.sourcePath.empty() && std::filesystem::exists(request.sourcePath);

    // Prefer this request's precompiled SPIR-V when present and not older than the .slang source
    // or ANY of its transitive imports / includes.
    std::vector<std::filesystem::path> dependencies;
    if (hasSource) {
        dependencies = collectSourceDependencies(request);
    }
    std::filesystem::file_time_type newestSrcTime{};
    const bool hasSrcTime = hasSource && newestWriteTime(dependencies, newestSrcTime);
    bool usePrecompiled = hasPrecompiled;
    if (hasPrecompiled && hasSrcTime) {
        std::error_code ec1;
        const auto spvTime = std::filesystem::last_write_time(request.precompiledSpirvPath, ec1);
        if (!ec1 && newestSrcTime > spvTime &&
            (hasInProcessSlangRuntime() || hasSlangCompiler())) {
            usePrecompiled = false;
        }
    }

    if (usePrecompiled) {
        compiled = loadSpirvFile(request.precompiledSpirvPath);
    } else if (hasSource) {
        compiled = compileSlangFile(request);
    }

    if (!compiled) {
        return compiled.status();
    }

    rhi::ShaderDesc shaderDesc{};
    shaderDesc.stage = request.stage;
    shaderDesc.spirv = compiled.value().spirv;
    shaderDesc.entryPoint = request.entryPoint;
    shaderDesc.debugName = key;

    auto handleRes = device_->createShader(shaderDesc);
    if (!handleRes) {
        return handleRes.status();
    }

    // Replace any previous registration with the same key
    auto it = shaders_.find(key);
    if (it != shaders_.end()) {
        device_->destroyShader(it->second.handle);
        shaders_.erase(it);
    }

    WatchedShader entry{};
    entry.key = key;
    entry.request = request;
    entry.handle = handleRes.value();
    entry.onReload = std::move(onReload);
    entry.dependencies = std::move(dependencies);
    if (hasSrcTime) {
        entry.lastWriteTime = newestSrcTime;
        entry.hasTimestamp = true;
    }

    shaders_.emplace(key, std::move(entry));
    return handleRes.value();
}

rhi::ShaderHandle ShaderSystem::getShader(std::string_view key) const noexcept {
    const auto it = shaders_.find(std::string(key));
    return (it != shaders_.end()) ? it->second.handle : rhi::ShaderHandle{};
}

void ShaderSystem::unregisterShader(std::string_view key) {
    const auto it = shaders_.find(std::string(key));
    if (it == shaders_.end()) {
        return;
    }
    if (device_ != nullptr && it->second.handle.valid()) {
        device_->destroyShader(it->second.handle);
    }
    shaders_.erase(it);
}

void ShaderSystem::clear() {
    if (device_ != nullptr) {
        for (auto& [k, entry] : shaders_) {
            if (entry.handle.valid()) {
                device_->destroyShader(entry.handle);
            }
        }
    }
    shaders_.clear();
}

Result<u32> ShaderSystem::pollHotReload() {
    CYVEYL_TRACE_SCOPE("Cyveyl.ShaderSystem.pollHotReload");
    lastHotReloadErrors_.clear();
    if (device_ == nullptr) {
        return 0u;
    }
    u32 reloadedCount = 0u;
    u32 attempted = 0u;
    Status firstError = Status::ok();
    for (auto& [key, entry] : shaders_) {
        if (entry.request.sourcePath.empty() || !std::filesystem::exists(entry.request.sourcePath)) {
            continue;
        }
        if (entry.dependencies.empty()) {
            entry.dependencies = collectSourceDependencies(entry.request);
        }
        std::filesystem::file_time_type currentWrite{};
        if (!newestWriteTime(entry.dependencies, currentWrite)) {
            continue;
        }
        if (entry.hasTimestamp && currentWrite <= entry.lastWriteTime) {
            continue;
        }
        // Something changed: re-collect (an edit may have added / removed imports).
        entry.dependencies = collectSourceDependencies(entry.request);
        (void)newestWriteTime(entry.dependencies, currentWrite);
        ++attempted;
        // Update the timestamp first so a broken edit is not recompiled every frame; the previous
        // valid ShaderHandle stays alive until the next successful reload.
        entry.lastWriteTime = currentWrite;
        entry.hasTimestamp = true;

        auto compiled = compileSlangFile(entry.request);
        if (!compiled) {
            lastHotReloadErrors_.push_back(key + ": " + compiled.status().message);
            if (firstError.isOk()) firstError = compiled.status();
            continue;
        }

        rhi::ShaderDesc desc{};
        desc.stage = entry.request.stage;
        desc.spirv = compiled.value().spirv;
        desc.entryPoint = entry.request.entryPoint;
        desc.debugName = key;

        auto newHandleRes = device_->createShader(desc);
        if (!newHandleRes) {
            lastHotReloadErrors_.push_back(key + ": " + newHandleRes.status().message);
            if (firstError.isOk()) firstError = newHandleRes.status();
            continue;
        }

        (void)device_->waitIdle();
        device_->destroyShader(entry.handle);
        entry.handle = newHandleRes.value();

        if (entry.onReload) {
            entry.onReload(key, entry.handle);
        }
        ++reloadedCount;
    }
    if (reloadedCount == 0u && attempted > 0u && !firstError.isOk()) {
        return firstError;
    }
    return reloadedCount;
}

} // namespace cyveyl::shader
