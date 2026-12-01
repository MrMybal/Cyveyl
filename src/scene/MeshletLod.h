#pragma once

#include <cyveyl/core/Types.h>

#include <cyprisme/runtime/Asset.h>

#include <vector>

namespace cyveyl::scene::detail {

// LOD level of every resident meshlet: levels[k][m] is the level of asset.pages[k].meshlets[m].
//
// A meshlet's level is the one of its DAG node (node.pageIndex, node.childOffset), as Cyprisme's
// own geometry extraction reads it. The meshlet's groupIndex is NOT usable for this: a meshlet
// created by simplifying LOD k clusters names a LOD k group, so reading the level there tags LOD 1
// meshlets as LOD 0 and draws them over the LOD 0 surface. Assets without DAG nodes fall back to
// the page's lodMin.
inline std::vector<std::vector<u32>> meshletLodLevels(const cyprisme::CyprismeAsset& asset) {
    std::vector<std::vector<u32>> levels(asset.pages.size());
    for (usize k = 0u; k < asset.pages.size(); ++k) {
        levels[k].assign(asset.pages[k].meshlets.size(), asset.pages[k].lodMin);
    }
    for (const auto& node : asset.dagNodes) {
        for (usize k = 0u; k < asset.pages.size(); ++k) {
            if (asset.pages[k].pageIndex == node.pageIndex) {
                if (node.childOffset < levels[k].size()) {
                    levels[k][node.childOffset] = node.lodLevel;
                }
                break;
            }
        }
    }
    return levels;
}

} // namespace cyveyl::scene::detail
