// The swapchain when the driver or the window system fails. The test replaces a few Vulkan entry
// points (volk's global function pointers, the ones Cyveyl calls) to make them answer what a phone
// or another driver answers.
//  * RHI B15: a surface lost during resize() is reported like in acquire and present
//    (Swapchain::surfaceLost()), and a swapchain retired by a creation that failed is not used
//    again: neither to present nor as the old swapchain of the next one.
//  * RHI B16: a driver that answers VK_SUBOPTIMAL_KHR for ever gets one new swapchain, not one per
//    frame; a surface that changes later still gets one.
//  * RHI B10: after resize(), waitForPresent() does not ask the new swapchain for an image presented
//    to the old one.
#include <volk.h>

#include "TestSupport.h"
#include "TestWindow.h"

#include <cstdio>
#include <memory>

using namespace cyveyl;

namespace {

int gFailures = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] SwapchainRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}
#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

constexpr u32 kW = 160u;
constexpr u32 kH = 120u;

// What the driver answers instead of its own answer. The real functions are kept in gReal.
struct FakeDriver {
    VkResult capabilities = VK_SUCCESS; // of vkGetPhysicalDeviceSurfaceCapabilitiesKHR
    VkResult creation = VK_SUCCESS;     // of vkCreateSwapchainKHR
    bool suboptimal = false;            // acquire and present: VK_SUBOPTIMAL_KHR for VK_SUCCESS
    // Seen by the last vkCreateSwapchainKHR
    VkSwapchainKHR oldSwapchain = VK_NULL_HANDLE;
    u32 creations = 0u;
    u32 capabilityQueries = 0u;
} gFake;

struct RealDriver {
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR capabilities = nullptr;
    PFN_vkCreateSwapchainKHR create = nullptr;
    PFN_vkAcquireNextImageKHR acquire = nullptr;
    PFN_vkQueuePresentKHR present = nullptr;
} gReal;

VKAPI_ATTR VkResult VKAPI_CALL fakeCapabilities(VkPhysicalDevice pd, VkSurfaceKHR surface,
                                                VkSurfaceCapabilitiesKHR* caps) {
    ++gFake.capabilityQueries;
    return gFake.capabilities != VK_SUCCESS ? gFake.capabilities
                                            : gReal.capabilities(pd, surface, caps);
}
VKAPI_ATTR VkResult VKAPI_CALL fakeCreate(VkDevice device, const VkSwapchainCreateInfoKHR* info,
                                          const VkAllocationCallbacks* alloc,
                                          VkSwapchainKHR* out) {
    gFake.oldSwapchain = info->oldSwapchain;
    ++gFake.creations;
    return gFake.creation != VK_SUCCESS ? gFake.creation : gReal.create(device, info, alloc, out);
}
VKAPI_ATTR VkResult VKAPI_CALL fakeAcquire(VkDevice device, VkSwapchainKHR swapchain, uint64_t ns,
                                           VkSemaphore semaphore, VkFence fence, uint32_t* index) {
    const VkResult res = gReal.acquire(device, swapchain, ns, semaphore, fence, index);
    return res == VK_SUCCESS && gFake.suboptimal ? VK_SUBOPTIMAL_KHR : res;
}
VKAPI_ATTR VkResult VKAPI_CALL fakePresent(VkQueue queue, const VkPresentInfoKHR* info) {
    const VkResult res = gReal.present(queue, info);
    return res == VK_SUCCESS && gFake.suboptimal ? VK_SUBOPTIMAL_KHR : res;
}

void installFakeDriver() {
    gReal = {vkGetPhysicalDeviceSurfaceCapabilitiesKHR, vkCreateSwapchainKHR, vkAcquireNextImageKHR,
             vkQueuePresentKHR};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR = fakeCapabilities;
    vkCreateSwapchainKHR = fakeCreate;
    vkAcquireNextImageKHR = fakeAcquire;
    vkQueuePresentKHR = fakePresent;
}

struct Presenter {
    rhi::Device& device;
    test::TestWindow window;
    std::unique_ptr<rhi::Swapchain> swapchain;

    explicit Presenter(rhi::Device& d) : device(d) {}
    ~Presenter() {
        (void)device.waitIdle();
        swapchain.reset();
    }

    [[nodiscard]] bool open() {
        if (!window.create(kW, kH)) {
            return false;
        }
        rhi::SwapchainDesc sd{};
        sd.extent = {kW, kH};
        sd.preferredFormat = rhi::Format::BGRA8_UNORM;
        sd.vsync = false;
        window.describe(device, sd);
        auto res = device.createSwapchain(sd);
        if (!res) {
            std::printf("[INFO] createSwapchain: %s\n", res.status().message.c_str());
            return false;
        }
        swapchain = res.takeValue();
        return true;
    }

    // A frame of a host: a new swapchain when it is asked for, then an image cleared and presented.
    [[nodiscard]] Status frame() {
        if (swapchain->needsResize()) {
            if (Status st = swapchain->resize({kW, kH}); !st.isOk()) {
                return st;
            }
        }
        auto acq = swapchain->acquireNextImage(2'000'000'000ull);
        if (!acq) {
            return acq.status();
        }
        const rhi::TextureHandle img = acq.value().texture;
        auto cmd = device.beginCommandList(rhi::QueueType::Graphics).takeValue();
        barrier(*cmd, img, rhi::TextureLayout::Undefined, rhi::TextureLayout::TransferDst);
        cmd->clearColorTexture(img, rhi::TextureLayout::TransferDst, {});
        barrier(*cmd, img, rhi::TextureLayout::TransferDst, rhi::TextureLayout::PresentSrc);
        if (auto sub = device.submit(std::move(cmd)); !sub) {
            return sub.status();
        }
        Status st = swapchain->present(acq.value().imageIndex);
        window.pump();
        return st;
    }

    static void barrier(rhi::CommandList& cmd, rhi::TextureHandle tex, rhi::TextureLayout from,
                        rhi::TextureLayout to) {
        rhi::TextureBarrierDesc b{};
        b.texture = tex;
        b.srcStage = rhi::PipelineStage::AllCommands;
        b.srcAccess = rhi::AccessFlags::MemoryWrite;
        b.dstStage = rhi::PipelineStage::AllCommands;
        b.dstAccess = rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite;
        b.oldLayout = from;
        b.newLayout = to;
        rhi::BarrierBatch batch{};
        batch.textureBarriers.push_back(b);
        cmd.pipelineBarrier(batch);
    }
};

// RHI B15
void surfaceLostInResize(rhi::Device& device) {
    // Lost and found so by a surface query, then by the creation of the new swapchain
    for (const bool inQuery : {true, false}) {
        gFake = {};
        Presenter p(device);
        CYVEYL_CHECK(p.open());
        if (p.swapchain == nullptr) {
            return;
        }
        CYVEYL_CHECK(p.frame().isOk());
        (inQuery ? gFake.capabilities : gFake.creation) = VK_ERROR_SURFACE_LOST_KHR;
        const Status lost = p.swapchain->resize({kW, kH});
        CYVEYL_CHECK(lost.code == StatusCode::SwapchainOutOfDate);
        CYVEYL_CHECK(p.swapchain->surfaceLost());
        gFake = {};
        // The surface is gone for good: only a new swapchain on a new one presents
        CYVEYL_CHECK(!p.swapchain->resize({kW, kH}).isOk());
        CYVEYL_CHECK(p.swapchain->acquireNextImage(0u).status().code ==
                     StatusCode::SwapchainOutOfDate);
        Presenter again(device);
        CYVEYL_CHECK(again.open() && again.frame().isOk());
    }

    // Any other failure of the creation: the old swapchain is retired, the next resize() starts
    // from the surface alone.
    gFake = {};
    Presenter p(device);
    CYVEYL_CHECK(p.open());
    if (p.swapchain == nullptr) {
        return;
    }
    CYVEYL_CHECK(p.frame().isOk());
    gFake.creation = VK_ERROR_INITIALIZATION_FAILED;
    CYVEYL_CHECK(!p.swapchain->resize({kW, kH}).isOk());
    CYVEYL_CHECK(gFake.oldSwapchain != VK_NULL_HANDLE);
    CYVEYL_CHECK(!p.swapchain->surfaceLost());
    CYVEYL_CHECK(p.swapchain->needsResize());
    CYVEYL_CHECK(p.swapchain->acquireNextImage(0u).status().code == StatusCode::SwapchainOutOfDate);
    gFake = {};
    CYVEYL_CHECK(p.frame().isOk()); // resizes first
    CYVEYL_CHECK(gFake.creations == 1u && gFake.oldSwapchain == VK_NULL_HANDLE);
}

// RHI B16
void suboptimalForEver(rhi::Device& device) {
    gFake = {};
    Presenter p(device);
    CYVEYL_CHECK(p.open());
    if (p.swapchain == nullptr) {
        return;
    }
    gFake.suboptimal = true;
    gFake.capabilityQueries = 0u;
    constexpr u32 kFrames = 200u;
    for (u32 f = 0u; f < kFrames; ++f) {
        CYVEYL_CHECK(p.frame().isOk());
    }
    std::printf("[INFO] always suboptimal: %u frames, %u new swapchains, %u surface queries\n",
                kFrames, p.swapchain->recreationCount(), gFake.capabilityQueries);
    CYVEYL_CHECK(p.swapchain->recreationCount() == 1u);
    CYVEYL_CHECK(gFake.capabilityQueries < kFrames);

#if defined(_WIN32)
    // The surface changes: reports count again
    p.window.resize(kW + 40u, kH + 20u);
    for (u32 f = 0u; f < kFrames; ++f) {
        const Status st = p.frame();
        CYVEYL_CHECK(st.isOk() || st.code == StatusCode::SwapchainOutOfDate);
    }
    CYVEYL_CHECK(p.swapchain->extent().width == kW + 40u);
    CYVEYL_CHECK(p.swapchain->extent().height == kH + 20u);
    CYVEYL_CHECK(p.swapchain->recreationCount() <= 3u);
#endif
    gFake = {};
}

// RHI B10
void presentWaitAfterResize() {
    VkPhysicalDevicePresentWaitFeaturesKHR waitFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
    waitFeat.presentWait = VK_TRUE;
    VkPhysicalDevicePresentIdFeaturesKHR idFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    idFeat.presentId = VK_TRUE;
    idFeat.pNext = &waitFeat;
    rhi::DeviceDesc dd{};
    dd.applicationName = "CyveylSwapchainRegression.PresentWait";
    dd.headless = false;
    dd.instanceExtensions = test::TestWindow::extensions();
    test::applyValidationPolicy(dd);
    dd.hostDeviceRequest = [&](const rhi::HostDeviceQuery&) {
        rhi::HostDeviceRequest req{};
        req.extensions = {VK_KHR_PRESENT_ID_EXTENSION_NAME, VK_KHR_PRESENT_WAIT_EXTENSION_NAME};
        req.featureChain = &idFeat;
        return req;
    };
    auto res = rhi::createVulkanDevice(dd);
    if (!res || !res.value()->capabilities().hasPresentWait) {
        std::printf("[INFO] no VK_KHR_present_wait: waitForPresent() is not tested\n");
        return;
    }
    const auto device = res.takeValue();
    {
        Presenter p(*device);
        CYVEYL_CHECK(p.open());
        if (p.swapchain == nullptr) {
            return;
        }
        for (u32 f = 0u; f < 3u; ++f) {
            CYVEYL_CHECK(p.frame().isOk());
        }
        const u64 last = p.swapchain->presentState().lastPresentId;
        CYVEYL_CHECK(last == 3u && p.swapchain->presentState().presentsInFlight() > 0u);
        CYVEYL_CHECK(p.swapchain->resize({kW, kH}).isOk());
        const Status waited = p.swapchain->waitForPresent(last, 300'000'000ull);
        std::printf("[INFO] waitForPresent(an id of the old swapchain): %s\n",
                    statusCodeName(waited.code));
        CYVEYL_CHECK(waited.isOk());
        CYVEYL_CHECK(p.swapchain->presentState().presentsInFlight() == 0u);
        // The next ones are waited for
        CYVEYL_CHECK(p.frame().isOk());
        CYVEYL_CHECK(p.swapchain->presentState().presentsInFlight() == 1u);
        CYVEYL_CHECK(p.swapchain->waitForPresent(last + 1u, 2'000'000'000ull).isOk());
        CYVEYL_CHECK(p.swapchain->presentState().presentsInFlight() == 0u);
    }
    CYVEYL_CHECK(device->validationErrorCount() == 0u && device->validationWarningCount() == 0u);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rhi::DeviceDesc dd{};
    dd.applicationName = "CyveylSwapchainRegression";
    dd.headless = false;
    dd.instanceExtensions = test::TestWindow::extensions();
    test::applyValidationPolicy(dd);
    auto res = rhi::createVulkanDevice(dd);
    if (test::isMissingMandatoryValidation(res)) {
        return test::kSkipExitCode;
    }
    if (!res) {
        std::printf("[SKIP] no presenting device: %s\n", res.status().message.c_str());
        return test::kSkipExitCode;
    }
    auto device = res.takeValue();
    {
        Presenter probe(*device);
        if (!probe.open()) {
            std::printf("[SKIP] no window or surface\n");
            return test::kSkipExitCode;
        }
    }
    presentWaitAfterResize();
    installFakeDriver();
    surfaceLostInResize(*device);
    suboptimalForEver(*device);

    CYVEYL_CHECK(device->waitIdle().isOk());
    const u64 errors = device->validationErrorCount();
    const u64 warnings = device->validationWarningCount();
    CYVEYL_CHECK(errors == 0u && warnings == 0u);
    std::printf("[Swapchain] validation errors=%llu warnings=%llu -> %s\n",
                static_cast<unsigned long long>(errors), static_cast<unsigned long long>(warnings),
                gFailures == 0 ? "PASSED" : "FAILED");
    return gFailures == 0 ? 0 : 1;
}
