// RHI A2: DeviceDesc::enableSynchronizationValidation and enableGpuAssistedValidation reach the
// validation layer. The first one is on in every other GPU test: without the proof below that the
// layer reports a missing barrier, "0 validation errors" would say nothing about synchronization.
#include "cyveyl/Cyveyl.h"
#include "TestSupport.h"

#include <volk.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] SyncValidationRegression: %s\n", what.c_str());
        ++gFailures;
    }
}

struct Messages {
    u32 hazards = 0u;
    u32 others = 0u;
    bool gpuAssisted = false;
};

// 0, or the exit code of the test
int makeDevice(bool sync, bool gpuAssisted, Messages& messages, std::unique_ptr<rhi::Device>& out) {
    rhi::DeviceDesc desc{};
    desc.applicationName = "CyveylSyncValidationRegression";
    desc.headless = true;
    test::applyValidationPolicy(desc);
    desc.enableSynchronizationValidation = sync;
    desc.enableGpuAssistedValidation = gpuAssisted;
    desc.validationCallback = [&messages](rhi::ValidationSeverity severity, std::string_view text) {
        if (text.find("hazard detected") != std::string_view::npos) {
            ++messages.hazards;
        } else if (severity != rhi::ValidationSeverity::Info) {
            // The layer says what it changes in the device for its GPU-assisted checks
            messages.gpuAssisted =
                messages.gpuAssisted || text.find("adjusting settings") != std::string_view::npos;
            ++messages.others;
            std::printf("[INFO] %.*s\n", static_cast<int>(std::min<usize>(text.size(), 200u)),
                        text.data());
        }
    };
    auto res = rhi::createVulkanDevice(desc);
    if (test::isMissingMandatoryValidation(res)) {
        return test::kSkipExitCode;
    }
    if (!res) {
        std::fprintf(stderr, "[FAIL] createVulkanDevice: %s\n", res.status().message.c_str());
        return 1;
    }
    out = res.takeValue();
    if (!out->validationEnabled()) {
        std::printf("[SKIP] no validation layer\n");
        return test::kSkipExitCode;
    }
    return 0;
}

// Two fills of the same buffer, with or without the barrier between them
void fillTwice(rhi::Device& device, bool barrier) {
    rhi::BufferDesc desc{};
    desc.size = 256ull;
    desc.usage = rhi::BufferUsage::TransferDst | rhi::BufferUsage::Storage;
    desc.debugName = "SyncValidation.Target";
    const auto buffer = device.createBuffer(desc).takeValue();
    auto cmd = device.beginCommandList(rhi::QueueType::Graphics).takeValue();
    cmd->fillBuffer(buffer, 0ull, desc.size, 1u);
    if (barrier) {
        rhi::BarrierBatch batch{};
        batch.memoryBarriers.push_back({rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                                        rhi::PipelineStage::Transfer,
                                        rhi::AccessFlags::TransferWrite});
        cmd->pipelineBarrier(batch);
    }
    cmd->fillBuffer(buffer, 0ull, desc.size, 2u);
    check(device.submitAndWait(std::move(cmd)).isOk(), "submitAndWait");
    device.destroyBuffer(buffer);
}

// The same through two submissions: seen when they are submitted
void fillInTwoSubmissions(rhi::Device& device) {
    rhi::BufferDesc desc{};
    desc.size = 256ull;
    desc.usage = rhi::BufferUsage::TransferDst | rhi::BufferUsage::Storage;
    desc.debugName = "SyncValidation.Target2";
    const auto buffer = device.createBuffer(desc).takeValue();
    for (u32 i = 0u; i < 2u; ++i) {
        auto cmd = device.beginCommandList(rhi::QueueType::Graphics).takeValue();
        cmd->fillBuffer(buffer, 0ull, desc.size, i);
        check(device.submit(std::move(cmd)).hasValue(), "submit");
    }
    check(device.waitIdle().isOk(), "waitIdle");
    device.destroyBuffer(buffer);
}

// Another Vulkan instance, without VK_EXT_debug_utils, opened while the device lives (another library
// of the process): the functions volk holds are then its own. The device must still free its messenger.
void anotherInstanceLeavesNoMessenger() {
    Messages messages;
    std::unique_ptr<rhi::Device> device;
    if (makeDevice(false, false, messages, device) != 0) {
        check(false, "a device with validation");
        return;
    }
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    VkInstance other = VK_NULL_HANDLE;
    check(vkCreateInstance(&info, nullptr, &other) == VK_SUCCESS, "another instance");
    if (other == VK_NULL_HANDLE) {
        return;
    }
    volkLoadInstance(other);
    messages = {};
    device.reset();
    std::printf("[INFO] %u messages when the device closes\n", messages.others);
    check(messages.others == 0u, "an object left alive when the device closes");
    vkDestroyInstance(other, nullptr);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (const bool sync : {true, false}) {
        Messages messages;
        std::unique_ptr<rhi::Device> device;
        if (const int rc = makeDevice(sync, false, messages, device); rc != 0) {
            return rc;
        }
        fillTwice(*device, true);
        check(messages.hazards == 0u, "a hazard reported where there is a barrier");
        fillTwice(*device, false);
        const u32 inOne = messages.hazards;
        fillInTwoSubmissions(*device);
        std::printf("[INFO] synchronization validation %s: %u messages for a missing barrier, %u across "
                    "submissions\n",
                    sync ? "on" : "off", inOne, messages.hazards - inOne);
        check((inOne > 0u) == sync, "a missing barrier in a command list");
        check((messages.hazards > inOne) == sync, "a missing barrier between two submissions");
        check(device->validationErrorCount() == messages.hazards, "an error that is not a hazard");
    }
    {
        Messages messages;
        std::unique_ptr<rhi::Device> device;
        if (const int rc = makeDevice(false, true, messages, device); rc != 0) {
            return rc;
        }
        std::printf("[INFO] GPU-assisted validation: %u messages at creation\n", messages.others);
        check(messages.gpuAssisted, "GPU-assisted validation did not start");
    }
    anotherInstanceLeavesNoMessenger();
    std::printf("SyncValidationRegression %s\n", gFailures == 0 ? "PASSED" : "FAILED");
    return gFailures == 0 ? 0 : 1;
}
