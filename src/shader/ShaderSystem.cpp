#include "cyveyl/shader/ShaderSystem.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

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

std::string quoteArg(const std::string& arg) {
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

std::string readEnvVar(const char* name) {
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

} // namespace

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
    const std::string exeName =
#if defined(_WIN32)
        "slangc.exe";
#else
        "slangc";
#endif

#if defined(CYVEYL_DEFAULT_SLANGC_PATH)
    {
        const std::filesystem::path configured(CYVEYL_DEFAULT_SLANGC_PATH);
        if (!configured.empty() && std::filesystem::exists(configured)) {
            slangcPath_ = configured;
            return;
        }
    }
#endif

    const std::vector<std::string> envRoots = {
        readEnvVar("CYVEYL_SLANG_DIR"),
        readEnvVar("SLANG_DIR"),
        readEnvVar("VULKAN_SDK"),
    };
    for (const auto& rootStr : envRoots) {
        if (rootStr.empty()) {
            continue;
        }
        const std::filesystem::path root(rootStr);
        for (const auto& sub : {root / "bin" / exeName, root / "Bin" / exeName, root / exeName}) {
            if (std::filesystem::exists(sub)) {
                slangcPath_ = sub;
                return;
            }
        }
    }
}

void ShaderSystem::setSlangCompilerPath(std::filesystem::path slangcPath) {
    slangcPath_ = std::move(slangcPath);
}

bool ShaderSystem::hasSlangCompiler() const noexcept {
    return !slangcPath_.empty() && std::filesystem::exists(slangcPath_);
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
    cmd << quoteArg(slangcPath_.string()) << " " << quoteArg(request.sourcePath.string())
        << " -target spirv -profile spirv_1_6 -emit-spirv-directly -Wno-41012 -Wno-39001"
        << " -entry " << quoteArg(request.entryPoint)
        << " -stage " << slangStageName(request.stage)
        << " -fvk-use-entrypoint-name -fvk-use-scalar-layout";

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
}

Result<CompiledShader> ShaderSystem::compileSlangFile(const ShaderCompileRequest& request) const {
#if defined(CYVEYL_HAS_SLANG_RUNTIME) && CYVEYL_HAS_SLANG_RUNTIME
    // In-process libslang path (fast runtime compilation & hot-reload)
    Slang::ComPtr<slang::IGlobalSession> globalSession;
    if (SLANG_SUCCEEDED(slang::createGlobalSession(globalSession.writeRef()))) {
        slang::TargetDesc targetDesc{};
        targetDesc.format = SLANG_SPIRV;
        targetDesc.profile = globalSession->findProfile("spirv_1_6");
        targetDesc.flags = SLANG_TARGET_FLAG_GENERATE_SPIRV_DIRECTLY;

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

        slang::CompilerOptionEntry optionEntries[2]{};
        optionEntries[0].name = slang::CompilerOptionName::VulkanUseEntryPointName;
        optionEntries[0].value.kind = slang::CompilerOptionValueKind::Int;
        optionEntries[0].value.intValue0 = 1;
        optionEntries[1].name = slang::CompilerOptionName::ForceCLayout;
        optionEntries[1].value.kind = slang::CompilerOptionValueKind::Int;
        optionEntries[1].value.intValue0 = 1;

        slang::SessionDesc sessionDesc{};
        sessionDesc.targets = &targetDesc;
        sessionDesc.targetCount = 1;
        sessionDesc.searchPaths = searchPathPtrs.data();
        sessionDesc.searchPathCount = static_cast<SlangInt>(searchPathPtrs.size());
        sessionDesc.compilerOptionEntries = optionEntries;
        sessionDesc.compilerOptionEntryCount = 2;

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

Result<rhi::ShaderHandle> ShaderSystem::registerShader(std::string key,
                                                       const ShaderCompileRequest& request,
                                                       ShaderReloadCallback onReload) {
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

    // Prefer precompiled SPIR-V when present and not older than the .slang source
    bool usePrecompiled = hasPrecompiled;
    if (hasPrecompiled && hasSource) {
        std::error_code ec1, ec2;
        const auto spvTime = std::filesystem::last_write_time(request.precompiledSpirvPath, ec1);
        const auto srcTime = std::filesystem::last_write_time(request.sourcePath, ec2);
        if (!ec1 && !ec2 && srcTime > spvTime && (hasInProcessSlangRuntime() || hasSlangCompiler())) {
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
    if (hasSource) {
        std::error_code ec;
        entry.lastWriteTime = std::filesystem::last_write_time(request.sourcePath, ec);
        entry.hasTimestamp = !ec;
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
    if (device_ == nullptr) {
        return 0u;
    }
    u32 reloadedCount = 0u;
    for (auto& [key, entry] : shaders_) {
        if (entry.request.sourcePath.empty() || !std::filesystem::exists(entry.request.sourcePath)) {
            continue;
        }
        std::error_code ec;
        const auto currentWrite = std::filesystem::last_write_time(entry.request.sourcePath, ec);
        if (ec) {
            continue;
        }
        if (entry.hasTimestamp && currentWrite <= entry.lastWriteTime) {
            continue;
        }

        auto compiled = compileSlangFile(entry.request);
        if (!compiled) {
            // Update timestamp so we don't spam recompiles every frame until next edit,
            // while keeping the previous valid ShaderHandle alive.
            entry.lastWriteTime = currentWrite;
            entry.hasTimestamp = true;
            return compiled.status();
        }

        rhi::ShaderDesc desc{};
        desc.stage = entry.request.stage;
        desc.spirv = compiled.value().spirv;
        desc.entryPoint = entry.request.entryPoint;
        desc.debugName = key;

        auto newHandleRes = device_->createShader(desc);
        if (!newHandleRes) {
            return newHandleRes.status();
        }

        (void)device_->waitIdle();
        device_->destroyShader(entry.handle);
        entry.handle = newHandleRes.value();
        entry.lastWriteTime = currentWrite;
        entry.hasTimestamp = true;

        if (entry.onReload) {
            entry.onReload(key, entry.handle);
        }
        ++reloadedCount;
    }
    return reloadedCount;
}

} // namespace cyveyl::shader
