#pragma once

#include "cyveyl/core/Types.h"

namespace cyveyl::debug {

enum class DebugViewMode : u32 {
    None = 0u,
    MeshletId = 1u,
    DagLodLevel = 2u,
    NormalCone = 3u,
    WorldNormal = 4u,
    DepthLinear = 5u,
    MotionVectors = 6u,
    Albedo = 7u,
    RoughnessMetallic = 8u,
    Variance = 9u,
};

[[nodiscard]] constexpr const char* debugViewName(DebugViewMode mode) noexcept {
    switch (mode) {
    case DebugViewMode::None:
        return "None";
    case DebugViewMode::MeshletId:
        return "MeshletId";
    case DebugViewMode::DagLodLevel:
        return "DagLodLevel";
    case DebugViewMode::NormalCone:
        return "NormalCone";
    case DebugViewMode::WorldNormal:
        return "WorldNormal";
    case DebugViewMode::DepthLinear:
        return "DepthLinear";
    case DebugViewMode::MotionVectors:
        return "MotionVectors";
    case DebugViewMode::Albedo:
        return "Albedo";
    case DebugViewMode::RoughnessMetallic:
        return "RoughnessMetallic";
    case DebugViewMode::Variance:
        return "Variance";
    }
    return "Unknown";
}

} // namespace cyveyl::debug
