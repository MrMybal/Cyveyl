#pragma once

#include <cyveyl/core/Types.h>
#include <cyveyl/scene/GpuScene.h> // GpuClusterLod

#include <cyprisme/runtime/Asset.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace cyveyl::scene::detail {

// The levels of detail of the resident meshlets: [k][m] stands for asset.pages[k].meshlets[m].
//
// A level is a whole surface: the clusters made for it, and the root clusters of the finer levels,
// which nothing coarser replaces (a small separate part of the mesh stays at level 0).
//
// A meshlet's level is the one of its DAG node (node.pageIndex, node.childOffset), as Cyprisme's
// own geometry extraction reads it. The meshlet's groupIndex is NOT usable for this: a meshlet
// created by simplifying LOD k clusters names a LOD k group, so reading the level there tags LOD 1
// meshlets as LOD 0 and draws them over the LOD 0 surface. Assets without DAG nodes fall back to
// the page's lodMin.
struct ResidentLods {
    std::vector<std::vector<u32>> levels;
    std::vector<std::vector<u8>> isRoot;
    // The finest level with every cluster resident (none: the finest level with a resident one),
    // and whether the next one is whole too. The root page alone often holds clusters of level 0,
    // roots, without holding level 0.
    u32 finest = 0u;
    bool hasNext = false;
};

inline bool isMeshletAtLod(u32 level, bool isRoot, u32 lod) noexcept {
    return level == lod || (isRoot && level < lod);
}

inline ResidentLods residentLods(const cyprisme::CyprismeAsset& asset) {
    ResidentLods lods{};
    lods.levels.resize(asset.pages.size());
    lods.isRoot.resize(asset.pages.size());
    for (usize k = 0u; k < asset.pages.size(); ++k) {
        lods.levels[k].assign(asset.pages[k].meshlets.size(), asset.pages[k].lodMin);
        lods.isRoot[k].assign(asset.pages[k].meshlets.size(), asset.dagNodes.empty() ? 1u : 0u);
    }
    u32 coarsest = 0u;
    for (const auto& node : asset.dagNodes) {
        coarsest = std::max(coarsest, node.lodLevel);
    }
    std::vector<u8> whole(static_cast<usize>(coarsest) + 1u, asset.dagNodes.empty() ? 0u : 1u);
    std::vector<const cyprisme::MeshletPageData*> pageLut;
    cyprisme::buildResidentPageLookup(asset, pageLut);
    for (const auto& node : asset.dagNodes) {
        const bool isRoot = node.groupIndex == cyprisme::kInvalidId;
        const auto* page = node.pageIndex < pageLut.size() ? pageLut[node.pageIndex]
                                                           : asset.findResidentPage(node.pageIndex);
        if (page != nullptr && node.childOffset < page->meshlets.size()) {
            const usize k = static_cast<usize>(page - asset.pages.data());
            lods.levels[k][node.childOffset] = node.lodLevel;
            lods.isRoot[k][node.childOffset] = isRoot ? 1u : 0u;
        } else {
            for (u32 lod = node.lodLevel; lod <= (isRoot ? coarsest : node.lodLevel); ++lod) {
                whole[lod] = 0u;
            }
        }
    }
    const auto finest = std::find(whole.begin(), whole.end(), u8{1u});
    if (finest != whole.end()) {
        lods.finest = static_cast<u32>(finest - whole.begin());
        lods.hasNext = lods.finest < coarsest && whole[lods.finest + 1u] != 0u;
        return lods;
    }
    lods.finest = std::numeric_limits<u32>::max();
    for (const auto& page : lods.levels) {
        for (const u32 level : page) {
            lods.finest = std::min(lods.finest, level);
        }
    }
    return lods;
}

// What ClusterLod.slang needs to choose the level of each cluster of a mesh.
struct ClusterLods {
    // In the order of the flattened meshlets (page after page). Empty: the levels cannot be chosen per
    // cluster (no DAG, one level only, or something of it is not resident).
    std::vector<GpuClusterLod> clusters;
    // By material slot, the most clusters any cut can have: those of level 0, and what the groups that
    // make more clusters of a slot than they replace can add.
    std::vector<u32> mostBySlot;
};

inline ClusterLods clusterLods(const cyprisme::CyprismeAsset& asset) {
    constexpr u32 kMostSlots = 256u;
    ClusterLods out{};
    usize meshletCount = 0u;
    std::vector<usize> firstOfPage(asset.pages.size());
    for (usize k = 0u; k < asset.pages.size(); ++k) {
        firstOfPage[k] = meshletCount;
        meshletCount += asset.pages[k].meshlets.size();
    }
    const usize nodeCount = asset.dagNodes.size();
    const usize groupCount = asset.dagGroups.size();
    if (nodeCount == 0u || nodeCount != meshletCount || groupCount == 0u) {
        return out;
    }
    std::vector<const cyprisme::MeshletPageData*> pageLut;
    cyprisme::buildResidentPageLookup(asset, pageLut);
    std::vector<GpuClusterLod> clusters(meshletCount);
    std::vector<u8> named(meshletCount, u8{0u});
    std::vector<u32> slotOfNode(nodeCount, 0u);
    std::vector<u32> most;
    for (usize n = 0u; n < nodeCount; ++n) {
        const auto& node = asset.dagNodes[n];
        const auto* page = node.pageIndex < pageLut.size() ? pageLut[node.pageIndex]
                                                           : asset.findResidentPage(node.pageIndex);
        if (page == nullptr || node.childOffset >= page->meshlets.size() ||
            !(node.error < node.parentError)) {
            return out;
        }
        const usize at = firstOfPage[static_cast<usize>(page - asset.pages.data())] + node.childOffset;
        const u32 slot = page->meshlets[node.childOffset].materialIndex;
        if (named[at] != 0u || slot >= kMostSlots) {
            return out;
        }
        named[at] = 1u;
        slotOfNode[n] = slot;
        if (slot >= most.size()) {
            most.resize(slot + 1u, 0u);
        }
        most[slot] += node.lodLevel == 0u ? 1u : 0u;
        const auto vec = [](const auto& f) { return cyskalyr::Vec4{f.x, f.y, f.z, f.w}; };
        clusters[at] = GpuClusterLod{vec(node.boundingSphere), vec(node.parentBoundingSphere), node.error,
                                     node.parentError, node.lodLevel, 0u};
    }
    // A cut is level 0 where some groups replaced what they simplify by what they made of it.
    const auto& createdBy = asset.dagTraversal.nodeCreatedByGroup;
    if (createdBy.size() == nodeCount) {
        std::vector<i32> added(groupCount * most.size(), 0);
        for (usize n = 0u; n < nodeCount; ++n) {
            if (asset.dagNodes[n].groupIndex < groupCount) {
                --added[asset.dagNodes[n].groupIndex * most.size() + slotOfNode[n]];
            }
            if (createdBy[n] < groupCount) {
                ++added[createdBy[n] * most.size() + slotOfNode[n]];
            }
        }
        for (usize i = 0u; i < added.size(); ++i) {
            most[i % most.size()] += static_cast<u32>(std::max(added[i], 0));
        }
    } else {
        std::fill(most.begin(), most.end(), 0u); // an older file: every cluster, which is always enough
        for (const u32 slot : slotOfNode) {
            ++most[slot];
        }
    }
    out.clusters = std::move(clusters);
    out.mostBySlot = std::move(most);
    return out;
}

// A resident meshlet of a ray-tracing cut: asset.pages[pageSlot].meshlets[localMeshletIndex].
struct RtCutMeshlet {
    usize pageSlot = 0u;
    u32 localMeshletIndex = 0u;
};

struct ResidentRtCut {
    std::vector<RtCutMeshlet> meshlets; // DAG node order (page order without a DAG), no duplicate
    // True: `meshlets` is the LOD 0 surface, the set cyprisme::buildBlasBuildDesc(asset, 0)
    // extracts. False: some LOD 0 cluster is not resident, `meshlets` is a coarser resident cut.
    bool isLod0 = true;
};

// The finest crack-free, hole-free surface made of RESIDENT meshlets only (BLAS source).
//
// With every LOD 0 cluster resident this is the LOD 0 surface. A streamed mesh rarely has it (the
// pinned root page holds the coarsest clusters): the cut is then { error <= t < parentError } for
// the smallest threshold t that needs no missing page. A uniform threshold cut is the one
// cyprisme::selectDagCut makes for a constant error, so it is crack-free and covers the whole
// surface; picking clusters by lodLevel does not (root clusters stop at any level). Empty when
// even a root cluster is missing.
inline ResidentRtCut selectResidentRtCut(const cyprisme::CyprismeAsset& asset) {
    ResidentRtCut cut{};
    if (asset.dagNodes.empty()) {
        for (usize p = 0u; p < asset.pages.size(); ++p) {
            for (u32 mi = 0u; mi < static_cast<u32>(asset.pages[p].meshlets.size()); ++mi) {
                cut.meshlets.push_back({p, mi});
            }
        }
        return cut;
    }

    constexpr usize kNotResident = ~usize{0};
    const usize nodeCount = asset.dagNodes.size();
    // Page slot of every node (kNotResident: page not loaded, or no such meshlet in it).
    std::vector<usize> nodeSlot(nodeCount, kNotResident);
    std::vector<const cyprisme::MeshletPageData*> pageLut;
    cyprisme::buildResidentPageLookup(asset, pageLut);
    for (usize ni = 0u; ni < nodeCount; ++ni) {
        const auto& node = asset.dagNodes[ni];
        const auto* page = node.pageIndex < pageLut.size() ? pageLut[node.pageIndex]
                                                           : asset.findResidentPage(node.pageIndex);
        if (page != nullptr && node.childOffset < page->meshlets.size()) {
            nodeSlot[ni] = static_cast<usize>(page - asset.pages.data());
        }
    }

    std::vector<std::vector<u8>> taken(asset.pages.size());
    for (usize p = 0u; p < asset.pages.size(); ++p) {
        taken[p].assign(asset.pages[p].meshlets.size(), 0u);
    }
    const auto take = [&](usize ni) {
        const u32 mi = asset.dagNodes[ni].childOffset;
        u8& seen = taken[nodeSlot[ni]][mi];
        if (seen == 0u) {
            seen = 1u;
            cut.meshlets.push_back({nodeSlot[ni], mi});
        }
    };

    bool lod0Complete = true;
    for (usize ni = 0u; ni < nodeCount && lod0Complete; ++ni) {
        lod0Complete = asset.dagNodes[ni].lodLevel != 0u || nodeSlot[ni] != kNotResident;
    }
    if (lod0Complete) {
        for (usize ni = 0u; ni < nodeCount; ++ni) {
            if (asset.dagNodes[ni].lodLevel == 0u) {
                take(ni);
            }
        }
        if (!cut.meshlets.empty()) {
            return cut;
        }
    }

    // Each missing cluster forbids the thresholds that would select it: [error, parentError).
    cut.isLod0 = false;
    std::vector<std::pair<f32, f32>> blocked;
    for (usize ni = 0u; ni < nodeCount; ++ni) {
        const auto& node = asset.dagNodes[ni];
        if (nodeSlot[ni] == kNotResident && node.error < node.parentError) {
            blocked.emplace_back(node.error, node.parentError);
        }
    }
    std::sort(blocked.begin(), blocked.end());
    f32 threshold = 0.0f;
    for (const auto& [first, last] : blocked) {
        if (first > threshold) {
            break; // sorted: no later interval starts at or below the threshold
        }
        threshold = std::max(threshold, last);
    }
    // A root cluster has no parent (parentError = FLT_MAX): nothing covers its area when missing.
    if (threshold >= std::numeric_limits<f32>::max() * 0.5f) {
        return cut;
    }
    for (usize ni = 0u; ni < nodeCount; ++ni) {
        const auto& node = asset.dagNodes[ni];
        if (nodeSlot[ni] != kNotResident && node.error <= threshold &&
            node.parentError > threshold) {
            take(ni);
        }
    }
    return cut;
}

} // namespace cyveyl::scene::detail
