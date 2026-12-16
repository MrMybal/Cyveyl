#include "cyveyl/Cyveyl.h"

#include "../src/rhi/vulkan/AdrenoSpirv.h" // private: the rewrites are tested without a GPU

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] Contracts.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

void testCoreVersionTypesAndStatus() {
    // Header version must match the CMake project() version the package is exported with
    // (CYVEYL_PROJECT_VERSION_STRING comes from CMakeLists.txt) and versionString() must agree
    // with libraryVersion() (catches a forgotten bump of one of the three sources).
    const auto v = cyveyl::libraryVersion();
    CYVEYL_CHECK(std::strcmp(cyveyl::versionString(), CYVEYL_PROJECT_VERSION_STRING) == 0);
    {
        const std::string expected = std::to_string(v.major) + "." + std::to_string(v.minor) + "." +
                                     std::to_string(v.patch);
        CYVEYL_CHECK(expected == cyveyl::versionString());
    }

    CYVEYL_CHECK(cyveyl::isPowerOfTwo(256ull));
    CYVEYL_CHECK(!cyveyl::isPowerOfTwo(300ull));
    CYVEYL_CHECK(cyveyl::alignUp(17ull, 16ull) == 32ull);
    CYVEYL_CHECK(cyveyl::alignUp(64ull, 64ull) == 64ull);

    cyveyl::rhi::BufferHandle invalid{};
    CYVEYL_CHECK(!invalid.valid());
    CYVEYL_CHECK(!static_cast<bool>(invalid));
    cyveyl::rhi::BufferHandle valid{3u, 1u};
    CYVEYL_CHECK(valid.valid());
    CYVEYL_CHECK(static_cast<bool>(valid));

    auto usage = cyveyl::rhi::BufferUsage::Storage | cyveyl::rhi::BufferUsage::ShaderDeviceAddress;
    CYVEYL_CHECK(cyveyl::hasAllFlags(usage, cyveyl::rhi::BufferUsage::Storage));
    CYVEYL_CHECK(cyveyl::hasAnyFlag(usage, cyveyl::rhi::BufferUsage::ShaderDeviceAddress));
    CYVEYL_CHECK(!cyveyl::hasAnyFlag(usage, cyveyl::rhi::BufferUsage::Indirect));

    const auto ok = cyveyl::Status::ok();
    CYVEYL_CHECK(ok.isOk());
    const auto err = cyveyl::Status::error(cyveyl::StatusCode::GraphCycle, "cycle");
    CYVEYL_CHECK(!err.isOk());
    CYVEYL_CHECK(err.code == cyveyl::StatusCode::GraphCycle);
    CYVEYL_CHECK(std::strcmp(cyveyl::statusCodeName(err.code), "GraphCycle") == 0);

    cyveyl::Result<int> rVal(42);
    CYVEYL_CHECK(rVal.hasValue() && rVal.value() == 42);
    auto rErr = cyveyl::Result<int>::error(cyveyl::StatusCode::InvalidSpirv, "bad magic");
    CYVEYL_CHECK(!rErr.hasValue() && rErr.code() == cyveyl::StatusCode::InvalidSpirv);
}

void testSpirvReflectionContract() {
    // Reject bad magic
    const std::vector<cyveyl::u32> badSpirv = {0xDEADBEEFu, 0x00010600u, 0u, 1u, 0u};
    auto badRes = cyveyl::shader::ShaderSystem::inspectSpirv(badSpirv);
    CYVEYL_CHECK(!badRes.hasValue());
    CYVEYL_CHECK(badRes.code() == cyveyl::StatusCode::InvalidSpirv);

    // Minimal synthetic valid SPIR-V 1.6 module with PhysicalStorageBufferAddresses + Compute entry "csMain"
    std::vector<cyveyl::u32> validSpirv = {
        0x07230203u, // Magic
        0x00010600u, // SPIR-V 1.6
        0u,          // Generator
        16u,         // Bound
        0u,          // Schema
        // OpCapability PhysicalStorageBufferAddresses (opcode 17, wordCount 2)
        (2u << 16u) | 17u,
        5347u,
        // OpEntryPoint GLCompute(5) %1 "csMain\0\0" (opcode 15, wordCount 5)
        (5u << 16u) | 15u,
        5u,
        1u,
        static_cast<cyveyl::u32>('c') | (static_cast<cyveyl::u32>('s') << 8u) |
            (static_cast<cyveyl::u32>('M') << 16u) | (static_cast<cyveyl::u32>('a') << 24u),
        static_cast<cyveyl::u32>('i') | (static_cast<cyveyl::u32>('n') << 8u),
        // OpVariable %2 %3 PushConstant(9) (opcode 59, wordCount 4)
        (4u << 16u) | 59u,
        2u,
        3u,
        9u,
    };

    auto reflRes = cyveyl::shader::ShaderSystem::inspectSpirv(validSpirv);
    CYVEYL_CHECK(reflRes.hasValue());
    if (reflRes) {
        const auto& r = reflRes.value();
        CYVEYL_CHECK(r.versionMajor == 1u && r.versionMinor == 6u);
        CYVEYL_CHECK(r.usesBufferDeviceAddress);
        CYVEYL_CHECK(r.usesPushConstants);
        CYVEYL_CHECK(r.entryPoints.size() == 1u);
        if (!r.entryPoints.empty()) {
            CYVEYL_CHECK(r.entryPoints[0].stage == cyveyl::rhi::ShaderStage::Compute);
            CYVEYL_CHECK(r.entryPoints[0].name == "csMain");
        }
    }
}

// The rewrites that spare the Adreno compiler what it cannot take (AdrenoSpirv.h).
void testSpirvWithoutForwardPointers() {
    using cyveyl::u32;
    constexpr u32 kPsb = 5349u; // PhysicalStorageBuffer
    auto op = [](u32 count, u32 code) { return (count << 16u) | code; };
    // %2 (a struct) uses the pointer %5 before %5 is declared: Slang's order, with a forward pointer.
    const std::vector<u32> module = {
        0x07230203u, 0x00010600u, 0u, 8u, 0u,
        op(2, 17), 5347u,              // OpCapability PhysicalStorageBufferAddresses
        op(3, 39), 5u, kPsb,           // OpTypeForwardPointer %5 PhysicalStorageBuffer
        op(4, 21), 1u, 32u, 0u,        // %1 = OpTypeInt 32 0
        op(4, 30), 2u, 5u, 1u,         // %2 = OpTypeStruct %5 %1
        op(4, 32), 3u, 9u, 2u,         // %3 = OpTypePointer PushConstant %2
        op(4, 30), 4u, 1u, 1u,         // %4 = OpTypeStruct %1 %1
        op(4, 32), 5u, kPsb, 4u,       // %5 = OpTypePointer PhysicalStorageBuffer %4
        op(4, 59), 3u, 6u, 9u,         // %6 = OpVariable %3 PushConstant
        op(5, 54), 0u, 7u, 0u, 0u,     // OpFunction (the global section ends here)
    };
    std::vector<u32> rewritten;
    CYVEYL_CHECK(cyveyl::rhi::vk::spirv::withoutForwardPointers(module, rewritten));
    CYVEYL_CHECK(rewritten.size() + 3u == module.size());
    // Declared in this order: every type after what it uses.
    const std::vector<u32> expected = {
        0x07230203u, 0x00010600u, 0u, 8u, 0u, op(2, 17), 5347u,
        op(4, 21), 1u, 32u, 0u, op(4, 30), 4u, 1u, 1u, op(4, 32), 5u, kPsb, 4u,
        op(4, 30), 2u, 5u, 1u, op(4, 32), 3u, 9u, 2u, op(4, 59), 3u, 6u, 9u, op(5, 54), 0u, 7u, 0u, 0u,
    };
    CYVEYL_CHECK(rewritten == expected);

    // A struct that points to itself keeps its forward pointer: the module is left as it is.
    std::vector<u32> recursive = module;
    recursive[24] = 5u; // %4 = OpTypeStruct %5 %1
    std::vector<u32> untouched = {1u};
    CYVEYL_CHECK(!cyveyl::rhi::vk::spirv::withoutForwardPointers(recursive, untouched));
    CYVEYL_CHECK(untouched.size() == 1u);
    // So is a module without forward pointer.
    CYVEYL_CHECK(!cyveyl::rhi::vk::spirv::withoutForwardPointers(expected, untouched));

    // A shader of the renderer: same instructions, none of them a forward pointer.
    std::ifstream file(std::filesystem::path(CYVEYL_SHADER_BINARY_DIR) / "ClusterCull.cs.spv", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    CYVEYL_CHECK(bytes.size() > 20u && bytes.size() % 4u == 0u);
    std::vector<u32> shader(bytes.size() / 4u);
    std::memcpy(shader.data(), bytes.data(), shader.size() * 4u);
    CYVEYL_CHECK(cyveyl::rhi::vk::spirv::withoutForwardPointers(shader, rewritten));
    u32 forwardBefore = 0u;
    u32 forwardAfter = 0u;
    for (std::size_t i = 5u; i < shader.size(); i += shader[i] >> 16u) {
        forwardBefore += (shader[i] & 0xFFFFu) == 39u ? 1u : 0u;
        if ((shader[i] >> 16u) == 0u) break;
    }
    for (std::size_t i = 5u; i < rewritten.size(); i += rewritten[i] >> 16u) {
        forwardAfter += (rewritten[i] & 0xFFFFu) == 39u ? 1u : 0u;
        if ((rewritten[i] >> 16u) == 0u) break;
    }
    CYVEYL_CHECK(forwardBefore > 0u && forwardAfter == 0u);
    CYVEYL_CHECK(rewritten.size() + 3u * forwardBefore == shader.size());

    // Then no chain indexes a buffer-address pointer to a struct: each is an explicit address.
    std::vector<u32> adapted;
    CYVEYL_CHECK(cyveyl::rhi::vk::spirv::adaptForAdreno(shader, adapted));
    u32 chainsBefore = 0u;
    u32 chainsAfter = 0u;
    u32 toPointer = 0u;
    for (std::size_t i = 5u; i < shader.size() && (shader[i] >> 16u) != 0u; i += shader[i] >> 16u) {
        chainsBefore += (shader[i] & 0xFFFFu) == 67u ? 1u : 0u;
    }
    for (std::size_t i = 5u; i < adapted.size() && (adapted[i] >> 16u) != 0u; i += adapted[i] >> 16u) {
        chainsAfter += (adapted[i] & 0xFFFFu) == 67u ? 1u : 0u;
        toPointer += (adapted[i] & 0xFFFFu) == 120u ? 1u : 0u;
        CYVEYL_CHECK((adapted[i] & 0xFFFFu) != 39u);
    }
    CYVEYL_CHECK(chainsAfter < chainsBefore);
    CYVEYL_CHECK(toPointer >= chainsBefore - chainsAfter);
}

// One chain on a buffer-address pointer to a struct, element not constant, member 1.
void testSpirvExplicitAddresses() {
    using cyveyl::u32;
    constexpr u32 kPsb = 5349u;
    auto op = [](u32 count, u32 code) { return (count << 16u) | code; };
    const std::vector<u32> module = {
        0x07230203u, 0x00010600u, 0u, 13u, 0u,
        op(2, 17), 1u,                 // OpCapability Shader
        op(2, 17), 5347u,              // OpCapability PhysicalStorageBufferAddresses
        op(4, 71), 3u, 6u, 8u,         // OpDecorate %3 ArrayStride 8
        op(4, 21), 1u, 32u, 0u,        // %1 = OpTypeInt 32 0
        op(4, 30), 2u, 1u, 1u,         // %2 = OpTypeStruct %1 %1
        op(4, 32), 3u, kPsb, 2u,       // %3 = OpTypePointer PhysicalStorageBuffer %2
        op(4, 32), 4u, kPsb, 1u,       // %4 = OpTypePointer PhysicalStorageBuffer %1
        op(2, 19), 5u,                 // %5 = OpTypeVoid
        op(3, 33), 6u, 5u,             // %6 = OpTypeFunction %5
        op(4, 43), 1u, 7u, 1u,         // %7 = OpConstant %1 1
        op(3, 1), 3u, 8u,              // %8 = OpUndef %3 (the base)
        op(3, 1), 1u, 9u,              // %9 = OpUndef %1 (the element)
        op(5, 54), 5u, 10u, 0u, 6u,    // OpFunction
        op(2, 248), 11u,               // OpLabel
        op(6, 67), 4u, 12u, 8u, 9u, 7u, // %12 = OpPtrAccessChain %4 %8 %9 %7
        op(1, 253),                    // OpReturn
        op(1, 56),                     // OpFunctionEnd
    };
    std::vector<u32> rewritten;
    CYVEYL_CHECK(cyveyl::rhi::vk::spirv::withExplicitAddresses(module, rewritten));
    // Int64 added; in the function: ConvertPtrToU, UConvert, IMul, IAdd, ConvertUToPtr, AccessChain
    // whose result is still %12.
    std::vector<u32> ops;
    bool int64 = false;
    u32 chainResult = 0u;
    for (std::size_t i = 5u; i < rewritten.size() && (rewritten[i] >> 16u) != 0u; i += rewritten[i] >> 16u) {
        const u32 code = rewritten[i] & 0xFFFFu;
        int64 = int64 || (code == 17u && rewritten[i + 1u] == 11u);
        if (code == 117u || code == 113u || code == 132u || code == 128u || code == 120u || code == 65u ||
            code == 67u) {
            ops.push_back(code);
        }
        if (code == 65u) {
            chainResult = rewritten[i + 2u];
        }
    }
    CYVEYL_CHECK(int64);
    CYVEYL_CHECK((ops == std::vector<u32>{117u, 113u, 132u, 128u, 120u, 65u}));
    CYVEYL_CHECK(chainResult == 12u);
    CYVEYL_CHECK(rewritten[3] > module[3]);
    // A chain on a pointer to a scalar is left alone.
    std::vector<u32> scalar = module;
    scalar[39] = 4u; // %8 = OpUndef %4: the base points to a uint
    CYVEYL_CHECK(!cyveyl::rhi::vk::spirv::withExplicitAddresses(scalar, rewritten));
}

void testSpirvSelectedArrayElements() {
    using cyveyl::u32;
    constexpr u32 kFunction = 7u;
    auto op = [](u32 count, u32 code) { return (count << 16u) | code; };
    const std::vector<u32> module = {
        0x07230203u, 0x00010600u, 0u, 20u, 0u,
        op(2, 17), 1u,                         // OpCapability Shader
        op(4, 15), 5u, 10u, 0x6Du,             // OpEntryPoint GLCompute %10 "m"
        op(3, 22), 1u, 32u,                    // %1 = OpTypeFloat 32
        op(4, 21), 2u, 32u, 0u,                // %2 = OpTypeInt 32 0
        op(4, 43), 2u, 3u, 4u,                 // %3 = OpConstant %2 4
        op(4, 28), 4u, 1u, 3u,                 // %4 = OpTypeArray %1 %3
        op(4, 32), 5u, kFunction, 4u,          // %5 = OpTypePointer Function %4
        op(4, 32), 6u, kFunction, 1u,          // %6 = OpTypePointer Function %1
        op(2, 19), 9u,                         // %9 = OpTypeVoid
        op(3, 33), 11u, 9u,                    // %11 = OpTypeFunction %9
        op(3, 1), 2u, 12u,                     // %12 = OpUndef %2 (a dynamic index)
        op(5, 54), 9u, 10u, 0u, 11u,           // OpFunction
        op(2, 248), 13u,                       // OpLabel
        op(4, 59), 5u, 14u, kFunction,         // %14 = OpVariable %5 Function
        op(5, 65), 6u, 15u, 14u, 12u,          // %15 = OpAccessChain %6 %14 %12
        op(4, 61), 1u, 16u, 15u,               // %16 = OpLoad %1 %15
        op(5, 65), 6u, 17u, 14u, 3u,           // %17 = OpAccessChain %6 %14 %3 (constant: kept)
        op(4, 61), 1u, 18u, 17u,               // %18 = OpLoad %1 %17
        op(1, 253),                            // OpReturn
        op(1, 56),                             // OpFunctionEnd
    };
    std::vector<u32> rewritten;
    CYVEYL_CHECK(cyveyl::rhi::vk::spirv::withSelectedArrayElements(module, rewritten));
    u32 loads = 0u, equals = 0u, selects = 0u, lastSelect = 0u, bools = 0u, dynamicChains = 0u;
    std::vector<u32> chainIndexes;
    for (std::size_t i = 5u; i < rewritten.size() && (rewritten[i] >> 16u) != 0u; i += rewritten[i] >> 16u) {
        const u32 code = rewritten[i] & 0xFFFFu;
        if (code == 61u) {
            ++loads;
        } else if (code == 170u) {
            ++equals;
            CYVEYL_CHECK(rewritten[i + 3u] == 12u);
        } else if (code == 169u) {
            ++selects;
            lastSelect = rewritten[i + 2u];
        } else if (code == 20u) {
            ++bools;
        } else if (code == 65u) {
            chainIndexes.push_back(rewritten[i + 4u]);
            dynamicChains += rewritten[i + 4u] == 12u ? 1u : 0u;
        }
    }
    // Four element loads (indexes 0 to 3, the existing %3 reused) and the kept one, three
    // comparisons and three selects, the last one giving the id of the replaced load.
    CYVEYL_CHECK(dynamicChains == 0u);
    CYVEYL_CHECK(chainIndexes.size() == 5u);
    CYVEYL_CHECK(loads == 5u);
    CYVEYL_CHECK(equals == 3u);
    CYVEYL_CHECK(selects == 3u);
    CYVEYL_CHECK(lastSelect == 16u);
    CYVEYL_CHECK(bools == 1u);
    CYVEYL_CHECK(rewritten[3] > module[3]);
    // A chain used otherwise than by loads, or a module before SPIR-V 1.4, is left alone.
    std::vector<u32> stored = module;
    const std::size_t returnAt = stored.size() - 2u;
    stored.insert(stored.begin() + static_cast<std::ptrdiff_t>(returnAt), {op(3, 62), 15u, 18u});
    std::vector<u32> unchanged;
    CYVEYL_CHECK(!cyveyl::rhi::vk::spirv::withSelectedArrayElements(stored, unchanged));
    std::vector<u32> older = module;
    older[1] = 0x00010300u;
    CYVEYL_CHECK(!cyveyl::rhi::vk::spirv::withSelectedArrayElements(older, unchanged));
}

void testSpirvAccelerationStructuresFirst() {
    using cyveyl::u32;
    namespace spirv = cyveyl::rhi::vk::spirv;
    CYVEYL_CHECK(spirv::accelerationStructuresFirstBinding(4u) == 0u);
    CYVEYL_CHECK(spirv::accelerationStructuresFirstBinding(0u) == 1u);
    CYVEYL_CHECK(spirv::accelerationStructuresFirstBinding(3u) == 4u);
    CYVEYL_CHECK(spirv::accelerationStructuresFirstBinding(7u) == 7u);
    auto op = [](u32 count, u32 code) { return (count << 16u) | code; };
    const std::vector<u32> module = {
        0x07230203u, 0x00010600u, 0u, 20u, 0u,
        op(2, 17), 1u,                 // OpCapability Shader
        op(4, 71), 10u, 34u, 0u,       // OpDecorate %10 DescriptorSet 0
        op(4, 71), 10u, 33u, 4u,       // OpDecorate %10 Binding 4 (acceleration structures)
        op(4, 71), 11u, 34u, 0u,       // OpDecorate %11 DescriptorSet 0
        op(4, 71), 11u, 33u, 0u,       // OpDecorate %11 Binding 0 (storage buffers)
        op(4, 71), 12u, 34u, 1u,       // OpDecorate %12 DescriptorSet 1
        op(4, 71), 12u, 33u, 0u,       // OpDecorate %12 Binding 0 (another set: left alone)
        op(4, 71), 13u, 6u, 16u,       // OpDecorate %13 ArrayStride 16
    };
    std::vector<u32> rewritten;
    CYVEYL_CHECK(spirv::withAccelerationStructuresFirst(module, rewritten));
    CYVEYL_CHECK(rewritten.size() == module.size());
    CYVEYL_CHECK(rewritten[14] == 0u); // %10: 4 -> 0
    CYVEYL_CHECK(rewritten[22] == 1u); // %11: 0 -> 1
    CYVEYL_CHECK(rewritten[30] == 0u); // %12 in set 1: unchanged
    CYVEYL_CHECK(rewritten[34] == 16u);
    for (std::size_t i = 0u; i < module.size(); ++i) {
        if (i != 14u && i != 22u) {
            CYVEYL_CHECK(rewritten[i] == module[i]);
        }
    }
    // Nothing in set 0 to move: the module is used as it is.
    std::vector<u32> unchanged;
    const std::vector<u32> otherSet(module.begin(), module.begin() + 7);
    CYVEYL_CHECK(!spirv::withAccelerationStructuresFirst(otherSet, unchanged));
    CYVEYL_CHECK(unchanged.empty());
}

void testSpirvSharedConstantTables() {
    using cyveyl::u32;
    constexpr u32 kFunction = 7u;
    constexpr u32 kPrivate = 6u;
    auto op = [](u32 count, u32 code) { return (count << 16u) | code; };
    const std::vector<u32> module = {
        0x07230203u, 0x00010600u, 0u, 29u, 0u,
        op(2, 17), 1u,                         // OpCapability Shader
        op(4, 15), 5u, 10u, 0x6Du,             // OpEntryPoint GLCompute %10 "m"
        op(3, 22), 1u, 32u,                    // %1 = OpTypeFloat 32
        op(4, 21), 2u, 32u, 0u,                // %2 = OpTypeInt 32 0
        op(4, 43), 2u, 3u, 4u,                 // %3 = OpConstant %2 4
        op(4, 28), 4u, 1u, 3u,                 // %4 = OpTypeArray %1 %3 (a row)
        op(4, 32), 5u, kFunction, 4u,          // %5 = OpTypePointer Function %4
        op(4, 32), 6u, kFunction, 1u,          // %6 = OpTypePointer Function %1
        op(4, 43), 1u, 7u, 0x3F000000u,        // %7 = OpConstant %1 0.5
        op(7, 44), 4u, 8u, 7u, 7u, 7u, 7u,     // %8 = OpConstantComposite %4 %7 %7 %7 %7
        op(2, 19), 9u,                         // %9 = OpTypeVoid
        op(3, 33), 11u, 9u,                    // %11 = OpTypeFunction %9
        op(3, 1), 2u, 12u,                     // %12 = OpUndef %2 (a dynamic index)
        op(4, 28), 20u, 4u, 3u,                // %20 = OpTypeArray %4 %3 (a table)
        op(4, 32), 21u, kFunction, 20u,        // %21 = OpTypePointer Function %20
        op(7, 44), 20u, 22u, 8u, 8u, 8u, 8u,   // %22 = OpConstantComposite %20 %8 %8 %8 %8
        op(5, 54), 9u, 10u, 0u, 11u,           // OpFunction
        op(2, 248), 13u,                       // OpLabel
        op(4, 59), 5u, 14u, kFunction,         // %14 = OpVariable %5 Function
        op(4, 59), 5u, 15u, kFunction,         // %15 = OpVariable %5 Function
        op(4, 59), 21u, 23u, kFunction,        // %23 = OpVariable %21 Function
        op(4, 59), 5u, 24u, kFunction,         // %24 = OpVariable %5 Function (a row copy)
        op(3, 62), 14u, 8u,                    // OpStore %14 %8
        op(3, 62), 15u, 8u,                    // OpStore %15 %8 (the same constant: one table)
        op(5, 65), 6u, 16u, 14u, 12u,          // %16 = OpAccessChain %6 %14 %12
        op(4, 61), 1u, 17u, 16u,               // %17 = OpLoad %1 %16
        op(5, 65), 6u, 18u, 15u, 12u,          // %18 = OpAccessChain %6 %15 %12
        op(4, 61), 1u, 19u, 18u,               // %19 = OpLoad %1 %18
        op(3, 62), 23u, 22u,                   // OpStore %23 %22
        op(5, 65), 5u, 25u, 23u, 12u,          // %25 = OpAccessChain %5 %23 %12
        op(4, 61), 4u, 26u, 25u,               // %26 = OpLoad %4 %25
        op(3, 62), 24u, 26u,                   // OpStore %24 %26
        op(5, 65), 6u, 27u, 24u, 12u,          // %27 = OpAccessChain %6 %24 %12
        op(4, 61), 1u, 28u, 27u,               // %28 = OpLoad %1 %27
        op(1, 253),                            // OpReturn
        op(1, 56),                             // OpFunctionEnd
    };
    std::vector<u32> rewritten;
    CYVEYL_CHECK(cyveyl::rhi::vk::spirv::withSharedConstantTables(module, rewritten));
    std::unordered_map<u32, u32> pointerStorage; // pointer type -> storage class
    std::unordered_map<u32, u32> chainBase, chainType;
    u32 functionVariables = 0u, privateTables = 0u, stores = 0u, entryWords = 0u;
    std::vector<u32> tableInitializers;
    for (std::size_t i = 5u; i < rewritten.size() && (rewritten[i] >> 16u) != 0u; i += rewritten[i] >> 16u) {
        const u32 code = rewritten[i] & 0xFFFFu;
        if (code == 32u) {
            pointerStorage[rewritten[i + 1u]] = rewritten[i + 2u];
        } else if (code == 59u && rewritten[i + 3u] == kFunction) {
            ++functionVariables;
        } else if (code == 59u && rewritten[i + 3u] == kPrivate) {
            ++privateTables;
            tableInitializers.push_back(rewritten[i + 4u]);
        } else if (code == 62u) {
            ++stores;
        } else if (code == 65u) {
            chainBase[rewritten[i + 2u]] = rewritten[i + 3u];
            chainType[rewritten[i + 2u]] = rewritten[i + 1u];
        } else if (code == 15u) {
            entryWords = rewritten[i] >> 16u;
        }
    }
    // Two tables (the row constant %8 and the table constant %22), no Function variable or store
    // left, every chain typed Private, and the row copy read through the chain it was loaded from.
    CYVEYL_CHECK(functionVariables == 0u);
    CYVEYL_CHECK(stores == 0u);
    CYVEYL_CHECK(privateTables == 2u);
    CYVEYL_CHECK((tableInitializers == std::vector<u32>{8u, 22u}));
    CYVEYL_CHECK(chainBase[16u] == chainBase[18u]);
    CYVEYL_CHECK(chainBase[27u] == 25u);
    for (const u32 chain : {16u, 18u, 25u, 27u}) {
        CYVEYL_CHECK(pointerStorage[chainType[chain]] == kPrivate);
    }
    CYVEYL_CHECK(entryWords == 4u + 2u); // the two tables join the interface
    CYVEYL_CHECK(rewritten[3] > module[3]);
    // A copy stored with something else than a constant is left alone.
    std::vector<u32> notConstant = module;
    for (std::size_t i = 5u; i < notConstant.size(); i += notConstant[i] >> 16u) {
        if ((notConstant[i] & 0xFFFFu) == 62u && (notConstant[i + 2u] == 8u || notConstant[i + 2u] == 22u)) {
            notConstant[i + 2u] = 12u;
        }
    }
    CYVEYL_CHECK(!cyveyl::rhi::vk::spirv::withSharedConstantTables(notConstant, rewritten));
}

void testRenderGraphCullingBarriersAndAliasing() {
    cyveyl::graph::RenderGraph rg;

    cyveyl::rhi::TextureDesc td{};
    td.extent = {1024u, 1024u, 1u};
    td.format = cyveyl::rhi::Format::RGBA16_FLOAT; // 8 MiB per texture
    td.usage = cyveyl::rhi::TextureUsage::Storage | cyveyl::rhi::TextureUsage::Sampled |
               cyveyl::rhi::TextureUsage::ColorAttachment;

    const auto texA = rg.createTexture("StageA", td);
    const auto texB = rg.createTexture("StageB", td);
    const auto texC = rg.createTexture("StageC", td);
    const auto texUnused = rg.createTexture("UnusedRtReservoir", td);
    const auto texOut = rg.importTexture(
        "Backbuffer", cyveyl::rhi::TextureHandle{99u, 1u}, td,
        cyveyl::rhi::TextureLayout::Undefined, cyveyl::rhi::TextureLayout::PresentSrc);

    // Dead pass (e.g. RT pass disabled in pure raster mode) -> must be culled!
    const auto pDead = rg.addPass(
        "DeadRayTracePass", cyveyl::rhi::QueueType::AsyncCompute,
        [&](cyveyl::graph::PassBuilder& b) { b.writeStorageTexture(texUnused); }, nullptr);

    // Pass 0: Compute writes StageA
    const auto p0 = rg.addPass(
        "ComputeStageA", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) { b.writeStorageTexture(texA); }, nullptr);

    // Pass 1: Graphics reads StageA, writes StageB (StageA dies at Pass 1)
    const auto p1 = rg.addPass(
        "GraphicsStageB", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.readSampledTexture(texA);
            b.writeColorAttachment(texB);
        },
        nullptr);

    // Pass 2: Graphics reads StageB, writes StageC (StageC can alias StageA's VRAM!)
    const auto p2 = rg.addPass(
        "GraphicsStageC", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.readSampledTexture(texB);
            b.writeColorAttachment(texC);
        },
        nullptr);

    // Pass 3: Final composite reads StageC, writes imported Backbuffer
    const auto p3 = rg.addPass(
        "CompositeOut", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.readSampledTexture(texC);
            b.writeColorAttachment(texOut);
        },
        nullptr);

    const auto st = rg.compile(nullptr);
    CYVEYL_CHECK(st.isOk());
    const auto& rep = rg.report();

    // Dead pass must be culled, and 4 live passes must execute in exact dependency order
    CYVEYL_CHECK(rep.culledPasses.size() == 1u && rep.culledPasses[0] == pDead);
    CYVEYL_CHECK(rep.executionOrder.size() == 4u);
    if (rep.executionOrder.size() == 4u) {
        CYVEYL_CHECK(rep.executionOrder[0] == p0);
        CYVEYL_CHECK(rep.executionOrder[1] == p1);
        CYVEYL_CHECK(rep.executionOrder[2] == p2);
        CYVEYL_CHECK(rep.executionOrder[3] == p3);
    }

    // Verify Sync2 barriers synthesized:
    // - Pass 1 must transition StageA from General -> ShaderReadOnly
    CYVEYL_CHECK(rep.passBarriers.size() == 4u);
    if (rep.passBarriers.size() == 4u) {
        bool foundStageATransition = false;
        for (const auto& tb : rep.passBarriers[1].barriers.textureBarriers) {
            if (tb.texture.index == texA.index &&
                tb.oldLayout == cyveyl::rhi::TextureLayout::General &&
                tb.newLayout == cyveyl::rhi::TextureLayout::ShaderReadOnly) {
                foundStageATransition = true;
            }
        }
        CYVEYL_CHECK(foundStageATransition);
    }

    // Epilogue must transition Backbuffer to PresentSrc
    CYVEYL_CHECK(rep.epilogueBarriers.textureBarriers.size() == 1u);
    if (rep.epilogueBarriers.textureBarriers.size() == 1u) {
        CYVEYL_CHECK(rep.epilogueBarriers.textureBarriers[0].newLayout ==
                     cyveyl::rhi::TextureLayout::PresentSrc);
    }

    // Verify VRAM Aliasing:
    // 3 live transient 8 MiB textures (24 MiB unaliased) must alias into <= 16 MiB (saving >= 8 MiB!)
    // and texUnused must NOT be allocated at all!
    CYVEYL_CHECK(rep.aliasing.placements.size() == 3u);
    CYVEYL_CHECK(rep.aliasing.unaliasedBytes == 3ull * 8ull * 1024ull * 1024ull);
    CYVEYL_CHECK(rep.aliasing.aliasedBytes <= 2ull * 8ull * 1024ull * 1024ull);
    CYVEYL_CHECK(rep.aliasing.savedBytes >= 8ull * 1024ull * 1024ull);

    // Verify NO two placements with overlapping lifetimes overlap in memory
    for (cyveyl::usize i = 0; i < rep.aliasing.placements.size(); ++i) {
        for (cyveyl::usize j = i + 1; j < rep.aliasing.placements.size(); ++j) {
            const auto& a = rep.aliasing.placements[i];
            const auto& b = rep.aliasing.placements[j];
            if (a.blockIndex != b.blockIndex) {
                continue;
            }
            const bool timeOverlap =
                a.firstPassExecIndex <= b.lastPassExecIndex &&
                b.firstPassExecIndex <= a.lastPassExecIndex;
            const bool memOverlap =
                a.offsetBytes < (b.offsetBytes + b.sizeBytes) &&
                b.offsetBytes < (a.offsetBytes + a.sizeBytes);
            CYVEYL_CHECK(!(timeOverlap && memOverlap));
        }
    }
}

void testRenderGraphCycleDetection() {
    cyveyl::graph::RenderGraph rg;
    const auto p0 = rg.addPass(
        "PassA", cyveyl::rhi::QueueType::Graphics,
        [](cyveyl::graph::PassBuilder& b) { b.setSideEffect(); }, nullptr);
    const auto p1 = rg.addPass(
        "PassB", cyveyl::rhi::QueueType::Graphics,
        [&](cyveyl::graph::PassBuilder& b) {
            b.dependsOn(p0);
            b.setSideEffect();
        },
        nullptr);
    // Add back-edge p1 -> p0 via a third pass creating a cycle p1 -> p2 -> p1? Better: self-cycle check
    cyveyl::graph::RenderGraph rgCycle;
    const auto c0 = rgCycle.addPass(
        "Cycle0", cyveyl::rhi::QueueType::Graphics,
        [](cyveyl::graph::PassBuilder& b) {
            b.dependsOn(1u);
            b.setSideEffect();
        },
        nullptr);
    (void)c0;
    const auto c1 = rgCycle.addPass(
        "Cycle1", cyveyl::rhi::QueueType::Graphics,
        [](cyveyl::graph::PassBuilder& b) {
            b.dependsOn(0u);
            b.setSideEffect();
        },
        nullptr);
    (void)c1;
    (void)p1;

    const auto st = rgCycle.compile(nullptr);
    CYVEYL_CHECK(!st.isOk());
    CYVEYL_CHECK(st.code == cyveyl::StatusCode::GraphCycle);
}

} // namespace

// ---------------------------------------------------------------------------------------------
// RenderGraph synchronization / aliasing contracts (CPU only: compile(nullptr) + report())
//  - aliasing barrier on the texture executed LATER (not the one placed later by size)
//  - multi-reader RAW/WAR with different stages, same-queue RAW across an async reader,
//    read/read layout change across queues, PresentSrc epilogue on Graphics,
//    conservative memory barrier for imports with unknown prior access, 3000-pass compile time
// ---------------------------------------------------------------------------------------------
namespace rgc {

using namespace cyveyl;
using namespace cyveyl::graph;
using PS = rhi::PipelineStage;
using AF = rhi::AccessFlags;
using TL = rhi::TextureLayout;
using QT = rhi::QueueType;

bool has(PS a, PS b) { return hasAnyFlag(a, b); }

rhi::TextureDesc texDesc(u32 w, u32 h) {
    rhi::TextureDesc td{};
    td.extent = {w, h, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
               rhi::TextureUsage::ColorAttachment;
    return td;
}

const rhi::TextureBarrierDesc* findTex(const rhi::BarrierBatch& b, u32 tid) {
    for (const auto& tb : b.textureBarriers) {
        if (tb.texture.index == tid) return &tb;
    }
    return nullptr;
}
const rhi::BufferBarrierDesc* findBuf(const rhi::BarrierBatch& b, u32 bid) {
    for (const auto& bb : b.bufferBarriers) {
        if (bb.buffer.index == bid) return &bb;
    }
    return nullptr;
}

// Finding 1: alias barrier must go on the texture executed LATER, not the one placed later.
void testAliasExecOrder() {
    RenderGraph rg;
    const auto small = rg.createTexture("SmallEarly", texDesc(1024, 1024));  // 8 MiB
    const auto big = rg.createTexture("BigLate", texDesc(2048, 1024));       // 16 MiB
    const auto mid = rg.createTexture("Mid", texDesc(256, 256));
    const auto out = rg.importTexture("Out", rhi::TextureHandle{7u, 1u}, texDesc(64, 64));
    rg.addPass("P0", QT::Graphics, [&](PassBuilder& b) { b.writeStorageTexture(small); }, nullptr);
    rg.addPass("P1", QT::Graphics, [&](PassBuilder& b) {
        b.readSampledTexture(small, PS::ComputeShader);
        b.writeStorageTexture(mid);
    }, nullptr);
    rg.addPass("P2", QT::Graphics, [&](PassBuilder& b) {
        b.readSampledTexture(mid, PS::ComputeShader);
        b.writeColorAttachment(big);
    }, nullptr);
    rg.addPass("P3", QT::Graphics, [&](PassBuilder& b) {
        b.readSampledTexture(big);
        b.writeColorAttachment(out);
    }, nullptr);
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto& rep = rg.report();
    // big & small share memory
    const AliasedPlacement* pb = nullptr;
    const AliasedPlacement* ps = nullptr;
    for (const auto& p : rep.aliasing.placements) {
        if (p.texture.index == big.index) pb = &p;
        if (p.texture.index == small.index) ps = &p;
    }
    CYVEYL_CHECK(pb && ps && pb->blockIndex == ps->blockIndex && pb->offsetBytes == 0 && ps->offsetBytes == 0);
    // small first use (P0) : plain Undefined->General transition, no alias source
    const auto* t0 = findTex(rep.passBarriers[0].barriers, small.index);
    CYVEYL_CHECK(t0 && t0->srcStage == PS::TopOfPipe && t0->oldLayout == TL::Undefined);
    // big first use (P2): must wait on every stage that used `small` (Compute)
    const auto* t2 = findTex(rep.passBarriers[2].barriers, big.index);
    CYVEYL_CHECK(t2 && has(t2->srcStage, PS::ComputeShader) && t2->srcAccess == AF::MemoryWrite &&
          t2->oldLayout == TL::Undefined);
}

// Finding 4: multiple readers with different stages.
void testMultiReader() {
    RenderGraph rg;
    rhi::BufferDesc bd{};
    bd.size = 4096;
    const auto buf = rg.createBuffer("B", bd);
    const auto tex = rg.createTexture("T", texDesc(64, 64));
    const auto out = rg.importTexture("Out", rhi::TextureHandle{7u, 1u}, texDesc(64, 64));
    rg.addPass("W", QT::Graphics, [&](PassBuilder& b) {
        b.writeBuffer(buf, PS::ComputeShader, AF::ShaderWrite);
        b.writeStorageTexture(tex);
    }, nullptr);
    rg.addPass("RFrag", QT::Graphics, [&](PassBuilder& b) {
        b.readBuffer(buf, PS::FragmentShader, AF::ShaderRead);
        b.readTexture(tex, PS::FragmentShader, AF::ShaderRead, TL::General);
        b.setSideEffect();
    }, nullptr);
    rg.addPass("RComp", QT::Graphics, [&](PassBuilder& b) {
        b.readBuffer(buf, PS::ComputeShader, AF::ShaderRead);
        b.readTexture(tex, PS::ComputeShader, AF::ShaderRead, TL::General);
        b.setSideEffect();
    }, nullptr);
    rg.addPass("RCompAgain", QT::Graphics, [&](PassBuilder& b) {
        b.readBuffer(buf, PS::ComputeShader, AF::ShaderRead);
        b.setSideEffect();
    }, nullptr);
    rg.addPass("W2", QT::Graphics, [&](PassBuilder& b) {
        b.writeBuffer(buf, PS::Transfer, AF::TransferWrite);
        b.writeColorAttachment(out);
    }, nullptr);
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto& rep = rg.report();
    CYVEYL_CHECK(rep.executionOrder.size() == 5u);
    const auto* b1 = findBuf(rep.passBarriers[1].barriers, buf.index);
    CYVEYL_CHECK(b1 && b1->srcStage == PS::ComputeShader && b1->dstStage == PS::FragmentShader);
    const auto* b2 = findBuf(rep.passBarriers[2].barriers, buf.index);
    CYVEYL_CHECK(b2 && b2->srcStage == PS::ComputeShader && b2->dstStage == PS::ComputeShader &&
          b2->srcAccess == AF::ShaderWrite);
    const auto* t2 = findTex(rep.passBarriers[2].barriers, tex.index);
    CYVEYL_CHECK(t2 && t2->srcStage == PS::ComputeShader && t2->dstStage == PS::ComputeShader);
    CYVEYL_CHECK(findBuf(rep.passBarriers[3].barriers, buf.index) == nullptr); // already visible
    const auto* b4 = findBuf(rep.passBarriers[4].barriers, buf.index);
    CYVEYL_CHECK(b4 && has(b4->srcStage, PS::FragmentShader) && has(b4->srcStage, PS::ComputeShader));
}

// Findings 5 + 6 + epilogue on Graphics queue
void testMultiQueue() {
    RenderGraph rg;
    rhi::BufferDesc bd{};
    bd.size = 4096;
    const auto buf = rg.createBuffer("B", bd);
    const auto tex = rg.createTexture("T", texDesc(64, 64));
    const auto bb = rg.importTexture("Backbuffer", rhi::TextureHandle{9u, 1u}, texDesc(64, 64),
                                     TL::Undefined, TL::PresentSrc);
    const u32 g1 = rg.addPass("G1", QT::Graphics, [&](PassBuilder& b) {
        b.writeBuffer(buf, PS::ComputeShader, AF::ShaderWrite);
        b.writeColorAttachment(tex);
    }, nullptr);
    const u32 a1 = rg.addPass("A1", QT::AsyncCompute, [&](PassBuilder& b) {
        b.readBuffer(buf, PS::ComputeShader, AF::ShaderRead);
        b.readSampledTexture(tex, PS::ComputeShader);
        b.setSideEffect();
    }, nullptr);
    const u32 g2 = rg.addPass("G2", QT::Graphics, [&](PassBuilder& b) {
        b.readBuffer(buf, PS::FragmentShader, AF::ShaderRead);
        b.readTexture(tex, PS::FragmentShader, AF::ShaderRead, TL::General); // layout change
        b.setSideEffect();
    }, nullptr);
    const u32 a2 = rg.addPass("A2LastWritesBackbuffer", QT::AsyncCompute, [&](PassBuilder& b) {
        b.writeStorageTexture(bb);
    }, nullptr);
    (void)a2;
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto& rep = rg.report();
    std::printf("  batches=%zu syncs=%zu\n", rep.submissionBatches.size(), rep.crossQueueSyncs.size());
    u32 batchOf[8];
    for (auto& v : batchOf) v = kInvalidIndex;
    for (const auto& b : rep.submissionBatches) {
        std::printf("  batch %u queue=%u passes:", b.batchIndex, static_cast<u32>(b.queue));
        for (u32 ei : b.execIndices) {
            std::printf(" %s", rep.passBarriers[ei].passName.c_str());
            batchOf[rep.executionOrder[ei]] = b.batchIndex;
        }
        std::printf(" post=%zu\n", b.postBatchTransitions.textureBarriers.size());
    }
    for (const auto& e : rep.crossQueueSyncs) {
        std::printf("  sync %u -> %u\n", e.signalBatchIndex, e.waitBatchIndex);
    }
    // Finding 6: G2 (layout change) must wait on A1 (read-read with different layouts).
    bool g2WaitsA1 = false;
    for (const auto& e : rep.crossQueueSyncs) {
        if (e.waitBatchIndex == batchOf[g2] && e.signalBatchIndex >= batchOf[a1] &&
            e.signalQueue == QT::AsyncCompute) {
            g2WaitsA1 = true;
        }
        CYVEYL_CHECK(e.waitStage == PS::AllCommands);
    }
    CYVEYL_CHECK(g2WaitsA1);
    // Finding 5: G2's buffer read needs a same-queue barrier from G1 despite A1 in between.
    const auto& g2Batch = rep.submissionBatches[batchOf[g2]];
    for (usize i = 0; i < g2Batch.execIndices.size(); ++i) {
        if (rep.executionOrder[g2Batch.execIndices[i]] == g2) {
            const auto* b = findBuf(g2Batch.passBarriers[i], buf.index);
            CYVEYL_CHECK(b && b->srcStage == PS::ComputeShader && b->dstStage == PS::FragmentShader);
            const auto* t = findTex(g2Batch.passBarriers[i], tex.index);
            CYVEYL_CHECK(t && t->oldLayout == TL::ShaderReadOnly && t->newLayout == TL::General);
        }
    }
    // ColorAttachment -> ShaderReadOnly transition for A1 sits at the end of G1's batch.
    CYVEYL_CHECK(findTex(rep.submissionBatches[batchOf[g1]].postBatchTransitions, tex.index) != nullptr);
    // PresentSrc epilogue only on Graphics batches.
    bool presentFound = false;
    for (const auto& b : rep.submissionBatches) {
        for (const auto& tb : b.postBatchTransitions.textureBarriers) {
            if (tb.newLayout == TL::PresentSrc) {
                presentFound = true;
                CYVEYL_CHECK(b.queue == QT::Graphics);
                bool waitsCompute = false;
                for (const auto& e : rep.crossQueueSyncs) {
                    if (e.waitBatchIndex == b.batchIndex && e.signalQueue == QT::AsyncCompute &&
                        e.signalBatchIndex >= batchOf[a2])
                        waitsCompute = true;
                }
                CYVEYL_CHECK(waitsCompute || has(tb.srcStage, PS::AllCommands));
            }
        }
    }
    CYVEYL_CHECK(presentFound);
}

// Contract: imported resources with unknown prior access get a conservative dependency.
void testImportedUnknownPrior() {
    RenderGraph rg;
    rhi::BufferDesc bd{};
    bd.size = 4096;
    const auto ib = rg.importBuffer("Persistent", rhi::BufferHandle{3u, 1u}, bd);
    const auto it = rg.importTexture("History", rhi::TextureHandle{4u, 1u}, texDesc(64, 64),
                                     TL::ShaderReadOnly, TL::ShaderReadOnly);
    rg.addPass("ReadBoth", QT::Graphics, [&](PassBuilder& b) {
        b.readBuffer(ib, PS::ComputeShader, AF::ShaderRead);
        b.readSampledTexture(it, PS::ComputeShader);
        b.setSideEffect();
    }, nullptr);
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto& pb = rg.report().passBarriers[0].barriers;
    CYVEYL_CHECK(pb.memoryBarriers.size() == 1u && pb.bufferBarriers.empty() && pb.textureBarriers.empty());
    if (pb.memoryBarriers.size() == 1u) {
        CYVEYL_CHECK(pb.memoryBarriers[0].srcStage == PS::AllCommands);
        CYVEYL_CHECK(pb.memoryBarriers[0].srcAccess == AF::MemoryWrite);
        CYVEYL_CHECK(pb.memoryBarriers[0].dstStage == PS::ComputeShader);
    }
}

// Scheduler scalability
void testSchedulerPerf() {
    RenderGraph rg;
    rhi::BufferDesc bd{};
    bd.size = 256;
    const u32 n = 3000;
    std::vector<RgBufferHandle> bufs;
    for (u32 i = 0; i < n; ++i) bufs.push_back(rg.createBuffer("b" + std::to_string(i), bd));
    for (u32 i = 0; i < n; ++i) {
        const QT q = (i % 3 == 0) ? QT::AsyncCompute : QT::Graphics;
        rg.addPass("p" + std::to_string(i), q, [&, i](PassBuilder& b) {
            if (i >= 1) b.readBuffer(bufs[i - 1], PS::ComputeShader, AF::ShaderRead);
            if (i >= 7) b.readBuffer(bufs[i - 7], PS::ComputeShader, AF::ShaderRead);
            b.writeBuffer(bufs[i], PS::ComputeShader, AF::ShaderWrite);
            b.setSideEffect();
        }, nullptr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    CYVEYL_CHECK(rg.compile(nullptr).isOk());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  3000-pass compile: %.1f ms, batches=%zu\n", ms, rg.report().submissionBatches.size());
    CYVEYL_CHECK(ms < 5000.0); // the former O(n^3) scheduler took far longer on this graph
    usize total = 0;
    for (const auto& b : rg.report().submissionBatches) total += b.execIndices.size();
    CYVEYL_CHECK(total == n);
}


} // namespace rgc

int main() {
    testCoreVersionTypesAndStatus();
    testSpirvReflectionContract();
    testSpirvWithoutForwardPointers();
    testSpirvExplicitAddresses();
    testSpirvSharedConstantTables();
    testSpirvAccelerationStructuresFirst();
    testSpirvSelectedArrayElements();
    testRenderGraphCullingBarriersAndAliasing();
    testRenderGraphCycleDetection();
    rgc::testAliasExecOrder();
    rgc::testMultiReader();
    rgc::testMultiQueue();
    rgc::testImportedUnknownPrior();
    rgc::testSchedulerPerf();

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl Contracts FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl Contracts PASSED\n");
    return 0;
}
