// Creates one compute pipeline from a SPIR-V file with Cyveyl's RHI and reports the result. Run
// once per file: a crash of the driver's shader compiler only ends that process.
#include "cyveyl/Cyveyl.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace cyveyl;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: probe <file.spv>\n");
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    if (!f) {
        std::printf("%s NOFILE\n", argv[1]);
        return 2;
    }
    const auto size = static_cast<size_t>(f.tellg());
    std::vector<u32> words(size / 4u);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words.size() * 4u));

    // First OpEntryPoint (opcode 15): execution model, id, literal name.
    std::string entry;
    u32 model = ~0u;
    for (size_t i = 5; i < words.size();) {
        const u32 count = words[i] >> 16u;
        const u32 op = words[i] & 0xFFFFu;
        if (count == 0u) {
            break;
        }
        if (op == 15u && count >= 4u) {
            model = words[i + 1];
            entry = reinterpret_cast<const char*>(&words[i + 3]);
            break;
        }
        i += count;
    }
    if (model != 5u) { // GLCompute only
        std::printf("%s SKIP-not-compute(model %u)\n", argv[1], model);
        return 0;
    }

    rhi::DeviceDesc dd{};
    dd.applicationName = "CyveylSpirvProbe";
    dd.enableValidation = false;
    dd.headless = true;
    auto dev = rhi::createVulkanDevice(dd);
    if (!dev) {
        std::printf("%s NODEVICE %s\n", argv[1], dev.status().message.c_str());
        return 3;
    }
    auto device = dev.takeValue();
    rhi::ShaderDesc sd{};
    sd.stage = rhi::ShaderStage::Compute;
    sd.spirv = words;
    sd.entryPoint = entry;
    sd.debugName = argv[1];
    auto sh = device->createShader(sd);
    if (!sh) {
        std::printf("%s SHADER-FAIL %s\n", argv[1], sh.status().message.c_str());
        return 4;
    }
    auto pipe = device->createComputePipeline({sh.value(), "probe"});
    if (!pipe) {
        std::printf("%s PIPELINE-FAIL %s\n", argv[1], pipe.status().message.c_str());
        return 5;
    }
    std::printf("%s OK (%s)\n", argv[1], entry.c_str());
    (void)device->waitIdle();
    return 0;
}
