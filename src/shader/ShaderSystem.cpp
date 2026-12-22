#include "debug/Trace.h"
#include "cyveyl/shader/ShaderSystem.h"
#include "cyveyl/core/Path.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <unordered_set>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <unistd.h>
#endif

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

// Name of the temporary files of one compile. Every Cyveyl process writes to the same temporary
// directory: a per-process counter alone made two processes write, load and delete each other's
// files. The random tag also covers a process id reused after a crash left files behind.
[[maybe_unused]] std::string uniqueTempStem() {
    static const u64 sProcessTag = [] {
        std::random_device rd;
        return (static_cast<u64>(rd()) << 32u) | static_cast<u64>(rd());
    }();
    static std::atomic<u64> sCompileSeq{0ull};
    const u64 seq = sCompileSeq.fetch_add(1ull, std::memory_order_relaxed);
#if defined(_WIN32)
    const u64 pid = static_cast<u64>(GetCurrentProcessId());
#else
    const u64 pid = static_cast<u64>(getpid());
#endif
    std::ostringstream oss;
    oss << "cyveyl_slang_" << pid << "_" << std::hex << sProcessTag << std::dec << "_" << seq;
    return oss.str();
}

// One slangc argument in the form the platform's process API takes (wide on Windows).
using NativeString = std::filesystem::path::string_type;

[[maybe_unused]] NativeString toNativeArg(const std::string& arg) {
#if defined(_WIN32)
    // UTF-8, as every text the library takes; else the code page of the system (Path.h)
    const int len = static_cast<int>(arg.size());
    for (const auto& [codePage, flags] :
         {std::pair<UINT, DWORD>{CP_UTF8, MB_ERR_INVALID_CHARS}, std::pair<UINT, DWORD>{CP_ACP, 0u}}) {
        const int count = (len > 0) ? MultiByteToWideChar(codePage, flags, arg.data(), len, nullptr, 0)
                                    : 0;
        if (count > 0) {
            std::wstring wide(static_cast<usize>(count), L'\0');
            MultiByteToWideChar(codePage, flags, arg.data(), len, wide.data(), count);
            return wide;
        }
    }
    return {};
#else
    return arg;
#endif
}

#if defined(_WIN32)
// Appends one argument quoted by the rules of CommandLineToArgvW and of the C runtime: a
// backslash is literal unless a double quote follows, so the backslashes before a quote (the
// closing one included: "C:\dir\" would otherwise swallow the next arguments) are doubled and an
// embedded quote is escaped.
[[maybe_unused]] void appendQuotedArg(std::wstring& cmdLine, const std::wstring& arg) {
    if (!cmdLine.empty()) {
        cmdLine.push_back(L' ');
    }
    cmdLine.push_back(L'"');
    usize backslashes = 0u;
    for (const wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        cmdLine.append((c == L'"') ? backslashes * 2u + 1u : backslashes, L'\\');
        cmdLine.push_back(c);
        backslashes = 0u;
    }
    cmdLine.append(backslashes * 2u, L'\\');
    cmdLine.push_back(L'"');
}
#else
// Inside single quotes sh interprets nothing; a single quote itself is written '\''.
[[maybe_unused]] std::string quoteShellArg(const std::string& arg) {
    std::string out = "'";
    for (const char c : arg) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}
#endif

// Runs `exe` with `args`, standard output and error written to `logFile`, and waits for it.
// Returns false (with `error`) when the process could not be started. On Windows the process is
// created directly, without cmd.exe: no character of an argument (space, quote, %NAME%, &) is
// interpreted on the way and no console window appears in a GUI host.
[[maybe_unused]] bool runCompiler(const std::filesystem::path& exe,
                                  const std::vector<NativeString>& args,
                                  const std::filesystem::path& logFile, int& exitCode,
                                  std::string& error) {
#if defined(_WIN32)
    std::wstring cmdLine;
    appendQuotedArg(cmdLine, exe.native());
    for (const auto& arg : args) {
        appendQuotedArg(cmdLine, arg);
    }
    if (cmdLine.size() >= 32767u) {
        error = "command line longer than 32767 characters";
        return false;
    }

    SECURITY_ATTRIBUTES inheritable{};
    inheritable.nLength = sizeof(inheritable);
    inheritable.bInheritHandle = TRUE;
    const HANDLE log = CreateFileW(logFile.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inheritable,
                                   CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (log == INVALID_HANDLE_VALUE) {
        error = "cannot create the log file (Windows error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    const HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   &inheritable, OPEN_EXISTING, 0u, nullptr);
    const bool hasNul = (nul != INVALID_HANDLE_VALUE);

    // Only these handles go to the child. With plain handle inheritance a compile started at the
    // same time on another thread would also receive this log file and keep it open.
    HANDLE inherited[2] = {log, nul};
    SIZE_T attrBytes = 0u;
    InitializeProcThreadAttributeList(nullptr, 1u, 0u, &attrBytes);
    std::vector<unsigned char> attrStorage(attrBytes);
    const auto attrList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrStorage.data());
    PROCESS_INFORMATION process{};
    bool started = false;
    DWORD startError = 0u;
    if (attrBytes != 0u && InitializeProcThreadAttributeList(attrList, 1u, 0u, &attrBytes)) {
        if (UpdateProcThreadAttribute(attrList, 0u, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                      (hasNul ? 2u : 1u) * sizeof(HANDLE), nullptr, nullptr)) {
            STARTUPINFOEXW startup{};
            startup.StartupInfo.cb = sizeof(startup);
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput = hasNul ? nul : nullptr;
            startup.StartupInfo.hStdOutput = log;
            startup.StartupInfo.hStdError = log;
            startup.lpAttributeList = attrList;
            started = CreateProcessW(exe.c_str(), cmdLine.data(), nullptr, nullptr, TRUE,
                                     CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                     nullptr, &startup.StartupInfo, &process) != FALSE;
        }
        if (!started) {
            startError = GetLastError();
        }
        DeleteProcThreadAttributeList(attrList);
    } else {
        startError = GetLastError();
    }
    CloseHandle(log);
    if (hasNul) {
        CloseHandle(nul);
    }
    if (!started) {
        error = "cannot start the process (Windows error " + std::to_string(startError) + ")";
        return false;
    }
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 1u;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    exitCode = static_cast<int>(code);
    return true;
#else
    std::string cmd = quoteShellArg(exe.string());
    for (const auto& arg : args) {
        cmd += " " + quoteShellArg(arg);
    }
    cmd += " > " + quoteShellArg(logFile.string()) + " 2>&1";
    exitCode = std::system(cmd.c_str());
    (void)error;
    return true;
#endif
}

// A variable that holds paths: wide on Windows, where the narrow form loses the letters the code page
// of the system does not have.
[[maybe_unused]] NativeString readEnvVar(const char* name) {
#if defined(_WIN32)
    const std::wstring wideName = toNativeArg(name);
    const DWORD size = GetEnvironmentVariableW(wideName.c_str(), nullptr, 0u); // with the final zero
    std::wstring val(size, L'\0');
    const DWORD length = size > 0u ? GetEnvironmentVariableW(wideName.c_str(), val.data(), size) : 0u;
    val.resize(length < size ? length : 0u);
    return val;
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
                out.push_back(pathFromUtf8(cur));
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(pathFromUtf8(cur));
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

namespace {
// Same stage as slangStageName() gives to slangc -stage.
SlangStage slangStageOf(rhi::ShaderStage stage) noexcept {
    switch (stage) {
    case rhi::ShaderStage::Vertex:
        return SLANG_STAGE_VERTEX;
    case rhi::ShaderStage::Fragment:
        return SLANG_STAGE_FRAGMENT;
    case rhi::ShaderStage::Compute:
        return SLANG_STAGE_COMPUTE;
    case rhi::ShaderStage::Task:
        return SLANG_STAGE_AMPLIFICATION;
    case rhi::ShaderStage::Mesh:
        return SLANG_STAGE_MESH;
    case rhi::ShaderStage::RayGen:
        return SLANG_STAGE_RAY_GENERATION;
    case rhi::ShaderStage::AnyHit:
        return SLANG_STAGE_ANY_HIT;
    case rhi::ShaderStage::ClosestHit:
        return SLANG_STAGE_CLOSEST_HIT;
    case rhi::ShaderStage::Miss:
        return SLANG_STAGE_MISS;
    case rhi::ShaderStage::None:
        return SLANG_STAGE_COMPUTE;
    }
    return SLANG_STAGE_COMPUTE;
}
} // namespace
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

// The libslang state is created here, not on the first compile: compileSlangFile() is const and
// may run on several threads, which must not race to create it.
ShaderSystem::ShaderSystem(rhi::Device* device)
    : device_(device), inProcess_(std::make_shared<InProcessSlang>()) {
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
    auto fromRoot = [&](const NativeString& rootStr) -> fs::path {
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

    if (const fs::path direct(readEnvVar("CYVEYL_SLANGC")); exists(direct)) {
        slangcPath_ = direct;
        return;
    }
    if (auto p = fromRoot(readEnvVar("CYVEYL_SLANG_DIR")); !p.empty()) {
        slangcPath_ = p;
        return;
    }
#if defined(CYVEYL_DEFAULT_SLANGC_PATH)
    {
        const fs::path configured = pathFromUtf8(CYVEYL_DEFAULT_SLANGC_PATH);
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
    const NativeString pathVar = readEnvVar("PATH");
#if defined(_WIN32)
    constexpr fs::path::value_type kSep = L';';
    constexpr fs::path::value_type kQuote = L'"';
#else
    constexpr fs::path::value_type kSep = ':';
    constexpr fs::path::value_type kQuote = '"';
#endif
    usize start = 0u;
    while (start <= pathVar.size()) {
        const usize end = pathVar.find(kSep, start);
        NativeString dir = pathVar.substr(start, end == std::string::npos ? std::string::npos
                                                                          : end - start);
        if (dir.size() >= 2u && dir.front() == kQuote && dir.back() == kQuote) {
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
                                             "Failed to open SPIR-V file: " + pathToUtf8(path));
    }
    const auto fileSize = ifs.tellg();
    if (fileSize <= 0 || (static_cast<u64>(fileSize) % 4ull) != 0ull) {
        return Result<CompiledShader>::error(StatusCode::InvalidSpirv,
                                             "SPIR-V file size invalid or not 4-byte aligned: " +
                                                 pathToUtf8(path));
    }

    CompiledShader out{};
    out.spirv.resize(static_cast<usize>(fileSize) / sizeof(u32));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out.spirv.data()), fileSize)) {
        return Result<CompiledShader>::error(StatusCode::IoError,
                                             "Failed to read SPIR-V file: " + pathToUtf8(path));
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
                                         "found for " + pathToUtf8(request.sourcePath));
#else
    if (!hasSlangCompiler()) {
        return Result<CompiledShader>::error(StatusCode::UnsupportedFeature,
                                             "No slangc compiler configured or found on system");
    }
    if (!std::filesystem::exists(request.sourcePath)) {
        return Result<CompiledShader>::error(StatusCode::NotFound,
                                             "Slang shader source not found: " +
                                                 pathToUtf8(request.sourcePath));
    }

    const auto tmpDir = std::filesystem::temp_directory_path();
    const std::string tmpStem = uniqueTempStem();
    const auto outSpv = tmpDir / (tmpStem + ".spv");
    const auto outLog = tmpDir / (tmpStem + ".log");

    // Mirrors cmake/SlangShaders.cmake exactly: CYVEYL_SLANGC_COMMON_FLAGS, -entry, -stage,
    // CYVEYL_SLANGC_LAYOUT_FLAGS, then capabilities / include dirs / defines.
    std::vector<NativeString> args;
    args.push_back(request.sourcePath.native());
    for (const char* flag : kSlangcCommonFlags) {
        args.push_back(toNativeArg(flag));
    }
    args.push_back(toNativeArg("-entry"));
    args.push_back(toNativeArg(request.entryPoint));
    args.push_back(toNativeArg("-stage"));
    args.push_back(toNativeArg(slangStageName(request.stage)));
    for (const char* flag : kSlangcLayoutFlags) {
        args.push_back(toNativeArg(flag));
    }

    for (const auto& cap : request.capabilities) {
        args.push_back(toNativeArg("-capability"));
        args.push_back(toNativeArg(cap));
    }
    // The request's directories are searched first, as in collectSourceDependencies(): a module
    // found there replaces the one of the default directories (the host's path hooks module).
    for (const auto& inc : request.includeDirs) {
        args.push_back(toNativeArg("-I"));
        args.push_back(inc.native());
    }
    for (const auto& inc : defaultIncludeDirs_) {
        args.push_back(toNativeArg("-I"));
        args.push_back(inc.native());
    }
    for (const auto& def : request.defines) {
        args.push_back(toNativeArg("-D"));
        args.push_back(toNativeArg(def));
    }
    args.push_back(toNativeArg("-o"));
    args.push_back(outSpv.native());

    int rc = 0;
    std::string startError;
    const bool started = runCompiler(slangcPath_, args, outLog, rc, startError);
    const std::string diag = readTextFile(outLog);
    std::error_code ec;
    std::filesystem::remove(outLog, ec);

    if (!started) {
        std::filesystem::remove(outSpv, ec);
        return Result<CompiledShader>::error(StatusCode::ShaderCompileFailed,
                                             "slangc could not be run for " +
                                                 pathToUtf8(request.sourcePath) + ": " + startError);
    }
    if (rc != 0) {
        CYVEYL_TRACE_LOG(Error, "Cyveyl.Shader.Compile", diag.c_str());
        std::filesystem::remove(outSpv, ec);
        return Result<CompiledShader>::error(StatusCode::ShaderCompileFailed,
                                             "slangc failed (" + std::to_string(rc) + ") for " +
                                                 pathToUtf8(request.sourcePath) + ": " + diag);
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
    InProcessSlang& rt = *inProcess_; // created by the constructor
    std::unique_lock<std::mutex> lock(rt.mutex);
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

        // Same order as the slangc command line: the request's directories first.
        std::vector<std::string> searchPathStrings;
        for (const auto& inc : request.includeDirs) {
            searchPathStrings.push_back(pathToUtf8(inc));
        }
        for (const auto& inc : defaultIncludeDirs_) {
            searchPathStrings.push_back(pathToUtf8(inc));
        }
        searchPathStrings.push_back(pathToUtf8(request.sourcePath.parent_path()));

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
        for (const auto& capList : request.capabilities) {
            // slangc -capability takes "a+b" (all of them); findCapability() only knows one name.
            usize begin = 0u;
            while (begin <= capList.size()) {
                const usize plus = capList.find('+', begin);
                const usize end = (plus == std::string::npos) ? capList.size() : plus;
                const std::string cap = trimCopy(capList.substr(begin, end - begin));
                begin = end + 1u;
                if (cap.empty()) {
                    continue;
                }
                const SlangCapabilityID capId = globalSession->findCapability(cap.c_str());
                if (capId == SLANG_CAPABILITY_UNKNOWN) {
                    return Result<CompiledShader>::error(
                        StatusCode::ShaderCompileFailed,
                        "libslang: unknown capability '" + cap + "'");
                }
                slang::CompilerOptionEntry e{};
                e.name = slang::CompilerOptionName::Capability;
                e.value.kind = slang::CompilerOptionValueKind::Int;
                e.value.intValue0 = static_cast<int32_t>(capId);
                optionEntries.push_back(e);
            }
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
            // From here on the result is libslang's verdict on the shader, decided by the return
            // code of each step: a step that fails is a compile error (never retried with slangc,
            // which would only repeat it), a step that succeeds with warnings goes on. Every step
            // overwrites the blob, so the diagnostics are accumulated.
            Slang::ComPtr<slang::IBlob> diagBlob;
            std::string diagnostics;
            const auto collectDiagnostics = [&]() {
                if (diagBlob) {
                    diagnostics.append(static_cast<const char*>(diagBlob->getBufferPointer()),
                                       diagBlob->getBufferSize());
                    diagBlob.setNull();
                }
            };
            const auto failedAt = [&](const char* step) {
                collectDiagnostics();
                std::string message = std::string("libslang ") + step + " failed for " +
                                      pathToUtf8(request.sourcePath);
                if (!diagnostics.empty()) {
                    message += ": " + diagnostics;
                }
                CYVEYL_TRACE_LOG(Error, "Cyveyl.Shader.Compile", message.c_str());
                return Result<CompiledShader>::error(StatusCode::ShaderCompileFailed,
                                                     std::move(message));
            };

            const std::string modulePath = pathToUtf8(request.sourcePath);
            slang::IModule* mod = session->loadModule(modulePath.c_str(), diagBlob.writeRef());
            if (mod == nullptr) {
                return failedAt("loadModule");
            }
            collectDiagnostics();
            // Checked against the requested stage, as slangc does with -entry / -stage.
            Slang::ComPtr<slang::IEntryPoint> ep;
            if (SLANG_FAILED(mod->findAndCheckEntryPoint(request.entryPoint.c_str(),
                                                         slangStageOf(request.stage),
                                                         ep.writeRef(), diagBlob.writeRef())) ||
                !ep) {
                return failedAt("findAndCheckEntryPoint");
            }
            collectDiagnostics();
            slang::IComponentType* comps[] = {mod, ep.get()};
            Slang::ComPtr<slang::IComponentType> program;
            if (SLANG_FAILED(session->createCompositeComponentType(comps, 2, program.writeRef(),
                                                                   diagBlob.writeRef()))) {
                return failedAt("createCompositeComponentType");
            }
            collectDiagnostics();
            Slang::ComPtr<slang::IComponentType> linked;
            if (SLANG_FAILED(program->link(linked.writeRef(), diagBlob.writeRef()))) {
                return failedAt("link");
            }
            collectDiagnostics();
            Slang::ComPtr<slang::IBlob> codeBlob;
            if (SLANG_FAILED(linked->getEntryPointCode(0, 0, codeBlob.writeRef(),
                                                       diagBlob.writeRef())) ||
                !codeBlob || codeBlob->getBufferSize() == 0 ||
                (codeBlob->getBufferSize() % 4) != 0) {
                return failedAt("getEntryPointCode");
            }
            collectDiagnostics();

            CompiledShader out{};
            out.spirv.resize(codeBlob->getBufferSize() / sizeof(u32));
            std::memcpy(out.spirv.data(), codeBlob->getBufferPointer(),
                        codeBlob->getBufferSize());
            out.diagnostics = std::move(diagnostics);
            auto refl = inspectSpirv(out.spirv);
            if (!refl) {
                return refl.status();
            }
            out.reflection = refl.takeValue();
            return out;
        }
    }
    // libslang itself is unusable (no global session, no session): compile with slangc, without
    // holding the libslang lock during the process.
    lock.unlock();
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

    std::unordered_set<NativeString> visited;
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
        const NativeString key = (ec ? file : canon).lexically_normal().native();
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
            if (tryResolve(pathFromUtf8(f), fromDir, resolved)) {
                stack.push_back(resolved);
            }
        }
        for (const auto& m : modules) {
            // a.b.c -> a/b/c.slang (Slang also accepts '_' for '-' in file names)
            std::string relStr = m;
            std::replace(relStr.begin(), relStr.end(), '.', '/');
            fs::path resolved;
            if (tryResolve(pathFromUtf8(relStr + ".slang"), fromDir, resolved)) {
                stack.push_back(resolved);
                continue;
            }
            std::string dashed = relStr;
            std::replace(dashed.begin(), dashed.end(), '_', '-');
            if (dashed != relStr && tryResolve(pathFromUtf8(dashed + ".slang"), fromDir, resolved)) {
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
                if (visited.insert((ec2 ? d : canon).lexically_normal().native()).second) {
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
    u32 attempted = 0u;
    Status firstError = Status::ok();
    // 1. Compile every modified shader. No callback runs here, so shaders_ does not change.
    struct Reloaded {
        std::string key;
        rhi::ShaderHandle handle{};
    };
    std::vector<Reloaded> reloaded;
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

        reloaded.push_back(Reloaded{key, newHandleRes.value()});
    }
    if (reloaded.empty()) {
        if (attempted > 0u && !firstError.isOk()) {
            return firstError;
        }
        return 0u;
    }

    // 2. Replace the handles: one wait for the whole batch before the old modules go away.
    (void)device_->waitIdle();
    for (const Reloaded& r : reloaded) {
        WatchedShader& entry = shaders_.find(r.key)->second;
        device_->destroyShader(entry.handle);
        entry.handle = r.handle;
    }

    // 3. Callbacks, once every handle is the new one. A callback may register or unregister
    // shaders (its own included): the entry is looked up again by key and the callback is copied
    // before the call. An entry removed or registered again by an earlier callback is skipped,
    // its handle is no longer the one reloaded here.
    for (const Reloaded& r : reloaded) {
        const auto it = shaders_.find(r.key);
        if (it == shaders_.end() || it->second.handle != r.handle || !it->second.onReload) {
            continue;
        }
        const ShaderReloadCallback onReload = it->second.onReload;
        onReload(r.key, r.handle);
    }
    return static_cast<u32>(reloaded.size());
}

} // namespace cyveyl::shader
