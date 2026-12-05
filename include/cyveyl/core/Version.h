#pragma once

#include <cstdint>

#define CYVEYL_VERSION_MAJOR 2
#define CYVEYL_VERSION_MINOR 3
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
    return "2.3.0";
}

} // namespace cyveyl
