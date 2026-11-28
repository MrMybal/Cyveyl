#pragma once

#include <cstdint>

#define CYVEYL_VERSION_MAJOR 0
#define CYVEYL_VERSION_MINOR 1
#define CYVEYL_VERSION_PATCH 0

namespace cyveyl {

struct VersionInfo {
    std::uint32_t major = CYVEYL_VERSION_MAJOR;
    std::uint32_t minor = CYVEYL_VERSION_MINOR;
    std::uint32_t patch = CYVEYL_VERSION_PATCH;
};

[[nodiscard]] constexpr VersionInfo libraryVersion() noexcept {
    return VersionInfo{};
}

[[nodiscard]] constexpr const char* versionString() noexcept {
    return "0.1.0";
}

} // namespace cyveyl
