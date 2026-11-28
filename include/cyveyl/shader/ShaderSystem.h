#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cyveyl::shader {

struct SpirvEntryPointInfo {
    rhi::ShaderStage stage = rhi::ShaderStage::None;
    std::string name;
};

struct SpirvReflection {
    u32 versionMajor = 0u;
    u32 versionMinor = 0u;
    u32 wordCount = 0u;
    std::vector<SpirvEntryPointInfo> entryPoints;
    bool usesPushConstants = false;
    bool usesBufferDeviceAddress = false;
};

struct ShaderCompileRequest {
    std::filesystem::path sourcePath;
    std::string entryPoint = "main";
    rhi::ShaderStage stage = rhi::ShaderStage::Compute;
    std::vector<std::filesystem::path> includeDirs;
    std::vector<std::string> defines;
    std::filesystem::path precompiledSpirvPath;
};

struct CompiledShader {
    std::vector<u32> spirv;
    SpirvReflection reflection;
    std::string diagnostics;
};

using ShaderReloadCallback = std::function<void(std::string_view key, rhi::ShaderHandle newHandle)>;

class ShaderSystem {
public:
    explicit ShaderSystem(rhi::Device* device = nullptr);
    ~ShaderSystem();

    void setDevice(rhi::Device* device) noexcept {
        device_ = device;
    }

    // Configure or discover slangc CLI compiler path (also auto-probed from SLANG_DIR/VULKAN_SDK/PATH)
    void setSlangCompilerPath(std::filesystem::path slangcPath);
    [[nodiscard]] const std::filesystem::path& slangCompilerPath() const noexcept {
        return slangcPath_;
    }
    [[nodiscard]] bool hasSlangCompiler() const noexcept;
    [[nodiscard]] bool hasInProcessSlangRuntime() const noexcept;

    void addDefaultIncludeDir(std::filesystem::path dir);

    // Pure SPIR-V inspection & loading (works with zero GPU and zero external SDK)
    [[nodiscard]] static Result<SpirvReflection> inspectSpirv(std::span<const u32> spirv);
    [[nodiscard]] static Result<CompiledShader> loadSpirvFile(const std::filesystem::path& path);

    // Compile a .slang source file to SPIR-V (uses libslang if compiled in, else slangc CLI)
    [[nodiscard]] Result<CompiledShader> compileSlangFile(const ShaderCompileRequest& request) const;

    // Register a shader with the RHI Device and optionally watch its .slang source for hot-reload
    [[nodiscard]] Result<rhi::ShaderHandle>
    registerShader(std::string key, const ShaderCompileRequest& request,
                   ShaderReloadCallback onReload = {});

    [[nodiscard]] rhi::ShaderHandle getShader(std::string_view key) const noexcept;
    void unregisterShader(std::string_view key);
    void clear();

    // Checks watched .slang source timestamps, recompiles modified shaders, and invokes callbacks.
    // Returns the number of shaders successfully reloaded.
    [[nodiscard]] Result<u32> pollHotReload();

private:
    struct WatchedShader {
        std::string key;
        ShaderCompileRequest request;
        rhi::ShaderHandle handle{};
        std::filesystem::file_time_type lastWriteTime{};
        bool hasTimestamp = false;
        ShaderReloadCallback onReload;
    };

    void discoverDefaultCompiler();
    [[nodiscard]] Result<CompiledShader>
    compileViaSlangc(const ShaderCompileRequest& request) const;

    rhi::Device* device_ = nullptr;
    std::filesystem::path slangcPath_;
    std::vector<std::filesystem::path> defaultIncludeDirs_;
    std::unordered_map<std::string, WatchedShader> shaders_;
};

[[nodiscard]] const char* slangStageName(rhi::ShaderStage stage) noexcept;

} // namespace cyveyl::shader
