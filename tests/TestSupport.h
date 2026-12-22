#pragma once

// Shared helpers for the Cyveyl GPU regression tests.
//  * Validation policy: when the build enables CYVEYL_ENABLE_VALIDATION, the Khronos validation
//    layer is MANDATORY (requireValidationLayers). If it is not installed the test is SKIPPED
//    (exit code 77 = CTest SKIP_RETURN_CODE) instead of passing with an empty
//    "0 validation errors" criterion.
//    Synchronization validation is on too (RHI A2): a missing barrier is an error of the test. The
//    environment variable CYVEYL_TESTS_NO_SYNC_VALIDATION, set to anything, turns it off.
//  * Capability skips: a test that compares path tracing against raster must not silently
//    compare raster with raster when ray query is missing -> skip (77).

#include "cyveyl/Cyveyl.h"

#include <cstdio>
#include <cstdlib>

#ifndef CYVEYL_TESTS_REQUIRE_VALIDATION
#define CYVEYL_TESTS_REQUIRE_VALIDATION 0
#endif

namespace cyveyl::test {

inline constexpr int kSkipExitCode = 77;

[[nodiscard]] inline bool wantsSyncValidation() noexcept {
#if defined(_MSC_VER)
    size_t size = 0u; // of the variable; 0 when there is none
    return getenv_s(&size, nullptr, 0u, "CYVEYL_TESTS_NO_SYNC_VALIDATION") != 0 || size == 0u;
#else
    return std::getenv("CYVEYL_TESTS_NO_SYNC_VALIDATION") == nullptr;
#endif
}

inline void applyValidationPolicy(rhi::DeviceDesc& desc) noexcept {
    desc.enableValidation = true;
    desc.enableSynchronizationValidation = wantsSyncValidation();
    desc.requireValidationLayers = (CYVEYL_TESTS_REQUIRE_VALIDATION != 0);
}

// True when the mandatory validation layer is unavailable (the caller returns kSkipExitCode).
template <typename DeviceResult>
[[nodiscard]] bool isMissingMandatoryValidation(const DeviceResult& res) {
    if constexpr (CYVEYL_TESTS_REQUIRE_VALIDATION == 0) {
        (void)res;
        return false;
    } else {
        if (!res) {
            if (res.code() == StatusCode::UnsupportedFeature) {
                std::printf("[SKIP] Vulkan validation layer required (CYVEYL_ENABLE_VALIDATION=ON) "
                            "but unavailable: %s\n",
                            res.status().message.c_str());
                return true;
            }
            return false; // genuine device creation failure: the test reports it
        }
        if (!res.value()->validationEnabled()) {
            std::printf("[SKIP] Vulkan validation layer required but not enabled on this device\n");
            return true;
        }
        return false;
    }
}

[[nodiscard]] inline bool skipWithoutRayQuery(const rhi::Device& device, const char* testName) {
    if (!device.capabilities().hasRayQuery) {
        std::printf("[SKIP] %s requires VK_KHR_ray_query (a raster fallback would make the "
                    "comparison meaningless)\n",
                    testName);
        return true;
    }
    return false;
}

// Checks the renderer's reported effective mode when the stats expose it (FrameGraphStats::
// effectiveMode, requested from the renderer); `known` tells whether the check was possible.
template <typename Stats>
[[nodiscard]] bool reportedModeMatches(const Stats& stats, renderer::RenderMode requested,
                                       bool& known) {
    if constexpr (requires { stats.effectiveMode; }) {
        known = true;
        return stats.effectiveMode == requested;
    } else {
        known = false;
        (void)stats;
        (void)requested;
        return true;
    }
}

} // namespace cyveyl::test
