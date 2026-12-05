#pragma once

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/rhi/Resources.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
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
    // Searched before the ShaderSystem's default include directories.
    std::vector<std::filesystem::path> includeDirs;
    // Preprocessor defines "NAME" or "NAME=VALUE" (honoured by both slangc and in-process libslang).
    std::vector<std::string> defines;
    // Slang capability names (e.g. "spvShaderInvocationReorderNV"), honoured by both paths.
    std::vector<std::string> capabilities;
    // Precompiled SPIR-V for THIS request (entry point + defines + capabilities). Each shader
    // variant must point to its own file; it is used only when it is newer than the .slang source
    // and every file it imports / includes (or its slangc depfile `<spv>.d`).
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

    // Explicit slangc path (overrides discovery). Auto-probe order: CYVEYL_SLANGC (full path),
    // CYVEYL_SLANG_DIR/bin, embedded CYVEYL_DEFAULT_SLANGC_PATH (CYVEYL_EMBED_SLANGC_PATH=ON),
    // SLANG_DIR/bin, VULKAN_SDK/bin, then PATH.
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

    // Register a shader with the RHI Device and optionally watch its .slang source for hot-reload.
    // A reload only replaces the shader module behind the key (getShader()): a pipeline already
    // created from the old module keeps it. Rebuilding pipelines is the job of `onReload`.
    // Cyveyl's own pipelines (Renderer, VisibilityBufferPipeline, built-in hooks...) register
    // their shaders without a callback, by design: editing an engine shader while the renderer
    // runs changes nothing on screen until the renderer is initialized again.
    [[nodiscard]] Result<rhi::ShaderHandle>
    registerShader(std::string key, const ShaderCompileRequest& request,
                   ShaderReloadCallback onReload = {});

    [[nodiscard]] rhi::ShaderHandle getShader(std::string_view key) const noexcept;
    void unregisterShader(std::string_view key);
    void clear();

    // Checks watched .slang source timestamps (main file + transitive `import` / `#include`
    // dependencies), recompiles modified shaders, and invokes callbacks. A failing shader keeps its
    // previous handle and does not stop the other reloads; its diagnostics are available through
    // lastHotReloadErrors(). Returns the number of shaders successfully reloaded (an error only
    // when every attempted reload failed).
    // All modified shaders are compiled and replaced first (a single Device::waitIdle() for the
    // batch), then the callbacks run: each one sees every reloaded handle. A callback may call
    // registerShader() / unregisterShader(), also for its own key; the callback of an entry that
    // an earlier callback removed or registered again is not called.
    [[nodiscard]] Result<u32> pollHotReload();
    [[nodiscard]] const std::vector<std::string>& lastHotReloadErrors() const noexcept {
        return lastHotReloadErrors_;
    }

    // Source files a request depends on (main .slang + transitive imports / includes resolved
    // against the source directory and include dirs, + `<precompiledSpirvPath>.d` entries).
    [[nodiscard]] std::vector<std::filesystem::path>
    collectSourceDependencies(const ShaderCompileRequest& request) const;

private:
    struct WatchedShader {
        std::string key;
        ShaderCompileRequest request;
        rhi::ShaderHandle handle{};
        // Newest write time across the source and all of its dependencies.
        std::filesystem::file_time_type lastWriteTime{};
        // Cached dependency list (re-collected only when one of the files changed).
        std::vector<std::filesystem::path> dependencies;
        bool hasTimestamp = false;
        ShaderReloadCallback onReload;
    };

    // Cached in-process libslang global session (created once, reused by every compile).
    struct InProcessSlang;

    void discoverDefaultCompiler();
    [[nodiscard]] Result<CompiledShader>
    compileViaSlangc(const ShaderCompileRequest& request) const;
    [[nodiscard]] static bool newestWriteTime(std::span<const std::filesystem::path> files,
                                              std::filesystem::file_time_type& outTime);

    rhi::Device* device_ = nullptr;
    std::filesystem::path slangcPath_;
    std::vector<std::filesystem::path> defaultIncludeDirs_;
    std::unordered_map<std::string, WatchedShader> shaders_;
    std::vector<std::string> lastHotReloadErrors_;
    mutable std::shared_ptr<InProcessSlang> inProcess_;
};

[[nodiscard]] const char* slangStageName(rhi::ShaderStage stage) noexcept;

} // namespace cyveyl::shader
