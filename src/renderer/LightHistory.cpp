#include "LightHistory.h"

#include <algorithm>
#include <cstring>

namespace cyveyl::renderer {

namespace {

[[nodiscard]] bool sameLight(const scene::LightDesc& a, const scene::LightDesc& b) noexcept {
    const auto same3 = [](const auto& p, const auto& q) {
        return p.x == q.x && p.y == q.y && p.z == q.z;
    };
    return a.type == b.type && same3(a.worldPos, b.worldPos) && same3(a.direction, b.direction) &&
           same3(a.color, b.color) && a.intensity == b.intensity && a.radius == b.radius &&
           a.angularRadius == b.angularRadius && a.range == b.range &&
           a.spotInnerConeRad == b.spotInnerConeRad && a.spotOuterConeRad == b.spotOuterConeRad &&
           a.rectHalfWidth == b.rectHalfWidth && a.rectHalfHeight == b.rectHalfHeight &&
           a.rectRollRad == b.rectRollRad;
}

} // namespace

void LightChanges::compare(std::span<const scene::LightDesc> previous,
                           std::span<const u64> previousKeys,
                           std::span<const scene::LightDesc> current,
                           std::span<const u64> currentKeys) {
    toCurrent.assign(previous.size(), kGone);
    toPrevious.assign(current.size(), kGone);
    changes.clear();
    any_ = previous.size() != current.size();

    // The usual case first: the light of the same position in the list
    const bool sameKeys = std::equal(previousKeys.begin(), previousKeys.end(),
                                     currentKeys.begin(), currentKeys.end());
    byKey_.clear();
    if (!sameKeys) {
        for (u32 i = 0u; i < static_cast<u32>(previousKeys.size()); ++i) {
            byKey_.emplace_back(previousKeys[i], i);
        }
        std::sort(byKey_.begin(), byKey_.end());
    }
    const auto previousOf = [&](u32 index) -> u32 {
        if (sameKeys) {
            return index;
        }
        const auto it = std::lower_bound(byKey_.begin(), byKey_.end(),
                                         std::pair<u64, u32>{currentKeys[index], 0u});
        return (it != byKey_.end() && it->first == currentKeys[index]) ? it->second : kGone;
    };

    for (u32 i = 0u; i < static_cast<u32>(current.size()); ++i) {
        const u32 before = previousOf(i);
        if (before == kGone || previous[before].type != current[i].type) {
            changes.push_back({kGone, i});
            any_ = true;
            continue;
        }
        const bool changed = !sameLight(previous[before], current[i]);
        toCurrent[before] = i | (changed ? kChangedBit : 0u);
        toPrevious[i] = before | (changed ? kChangedBit : 0u);
        if (changed) {
            changes.push_back({before, i});
        }
        any_ = any_ || changed || before != i;
    }
    for (u32 i = 0u; i < static_cast<u32>(previous.size()); ++i) {
        if (toCurrent[i] == kGone) {
            changes.push_back({i, kGone});
            any_ = true;
        }
    }
}

Result<u64> LightHistory::prepare(rhi::Device& device, const scene::GpuScene& scene,
                                  const scene::Camera& camera, u32 frameSlot) {
    if (scene.lightsVersion() != pending_.version) {
        pending_.descs = scene.lights();
        pending_.keys.assign(scene.lightKeys().begin(), scene.lightKeys().end());
        pending_.version = scene.lightsVersion();
    }
    if (pending_.version == committed_.version || !hasCommitted_) {
        return u64{0};
    }
    changes_.compare(committed_.descs, committed_.keys, pending_.descs, pending_.keys);
    if (!changes_.any()) {
        return u64{0}; // the same list, built again
    }

    // One buffer: the record, then its four arrays
    const u64 lightsAt = alignUp(sizeof(LightHistoryGpu), 16ull);
    const u64 toCurrentAt = lightsAt + committed_.descs.size() * sizeof(scene::GpuLight);
    const u64 toPreviousAt = toCurrentAt + changes_.toCurrent.size() * sizeof(u32);
    const u64 changesAt = alignUp(toPreviousAt + changes_.toPrevious.size() * sizeof(u32), 8ull);
    const u64 total = changesAt + changes_.changes.size() * sizeof(changes_.changes[0]);

    const u32 slot = frameSlot % scene::GpuScene::kMaxFrameSlots;
    if (bufferBytes_[slot] < total) {
        rhi::BufferDesc desc{};
        desc.size = alignUp(total + total / 2u, 256ull);
        desc.memory = rhi::MemoryUsage::CpuToGpu;
        desc.registerBindless = false;
        desc.debugName = "Cyveyl.RestirLightHistory";
        auto buffer = device.createBuffer(desc);
        if (!buffer) {
            return buffer.status();
        }
        device.retireBuffer(buffers_[slot]);
        buffers_[slot] = buffer.value();
        bufferBytes_[slot] = desc.size;
    }
    const u64 address = device.getBufferDeviceAddress(buffers_[slot]);

    bytes_.resize(total);
    LightHistoryGpu record{};
    record.previousLightsAddr = address + lightsAt;
    record.toCurrentAddr = address + toCurrentAt;
    record.toPreviousAddr = address + toPreviousAt;
    record.changesAddr = address + changesAt;
    record.previousCount = static_cast<u32>(committed_.descs.size());
    record.changeCount = static_cast<u32>(changes_.changes.size());
    std::memcpy(bytes_.data(), &record, sizeof(record));
    for (usize i = 0u; i < committed_.descs.size(); ++i) {
        scene::GpuLight light = scene::packLight(
            committed_.descs[i], camera.worldPosition(), scene::kNoShadowMap);
        light.colorAndIntensity.w /= scene.luminanceUnit();
        std::memcpy(bytes_.data() + lightsAt + i * sizeof(light), &light, sizeof(light));
    }
    const auto copyArray = [&](u64 at, const auto& values) {
        if (!values.empty()) {
            std::memcpy(bytes_.data() + at, values.data(), values.size() * sizeof(values[0]));
        }
    };
    copyArray(toCurrentAt, changes_.toCurrent);
    copyArray(toPreviousAt, changes_.toPrevious);
    copyArray(changesAt, changes_.changes);
    if (const Status st = device.uploadBuffer(buffers_[slot], bytes_.data(), total); !st.isOk()) {
        return st;
    }
    return address;
}

void LightHistory::commit() {
    if (committed_.version != pending_.version) {
        committed_ = pending_;
    }
    hasCommitted_ = true;
}

void LightHistory::destroy(rhi::Device& device) {
    for (rhi::BufferHandle& buffer : buffers_) {
        if (buffer.valid()) {
            device.destroyBuffer(buffer);
        }
        buffer = {};
    }
    bufferBytes_ = {};
    committed_ = {};
    pending_ = {};
    hasCommitted_ = false;
}

} // namespace cyveyl::renderer
