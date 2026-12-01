// Link contract with the Cyngine foundation: CySokl (base types) and CySkalyr (deterministic maths).
// Checks that the headers Cyveyl is compiled against match the libraries it is linked with, that
// a single CySokl is in the process, and that Cyveyl's translation units and the CySkalyr library
// are both compiled without floating-point contraction or fast-math.

#include <cyskalyr/batch/Dispatch.h>
#include <cyskalyr/core/Approx.h>
#include <cyskalyr/core/Version.h>
#include <cysokl/platform/Cpu.h>
#include <cysokl/types/Version.h>

#include <cstdio>

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] CySkalyrLinkContracts.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

void printVersion(const char* what, const cysokl::Version& v) {
    std::printf("[INFO] %-40s %u.%u.%u\n", what, static_cast<unsigned>(v.major), static_cast<unsigned>(v.minor),
                static_cast<unsigned>(v.patch));
}

} // namespace

int main() {
    printVersion("CySkalyr headers", cyskalyr::kCySkalyrVersion);
    printVersion("CySkalyr library", cyskalyr::linkedVersion());
    printVersion("CySokl headers", cysokl::kCySoklVersion);
    printVersion("CySokl library", cysokl::linkedVersion());
    printVersion("CySokl the CySkalyr library was built with", cyskalyr::builtAgainstCySoklVersion());

    CYVEYL_CHECK(cyskalyr::linkedVersion() == cyskalyr::kCySkalyrVersion);
    CYVEYL_CHECK(cysokl::linkedVersion() == cysokl::kCySoklVersion);
    CYVEYL_CHECK(cyskalyr::builtAgainstCySoklVersion() == cysokl::linkedVersion());
    CYVEYL_CHECK(cyskalyr::kCySkalyrVersion.isCompatibleWith(cysokl::Version{0, 8, 0}));
    CYVEYL_CHECK(cysokl::kCySoklVersion.isCompatibleWith(cysokl::Version{0, 2, 0}));

    // Bit-exact results need the same rules on both sides of the library boundary.
    CYVEYL_CHECK(cyskalyr::floatEnvironmentIsStrict());
    CYVEYL_CHECK(cyskalyr::libraryFloatEnvironmentIsStrict());

    std::printf("[INFO] CPU %s, kernel tier %s, fused kernels %s\n", cysokl::cpuInfo().brand,
                cysokl::toString(cyskalyr::activeKernelBackend()),
                cyskalyr::fusedKernelsAvailable() ? "available" : "unavailable");

    if (gFailures != 0) {
        std::fprintf(stderr, "Cyveyl CySkalyrLinkContracts FAILED (%d failures)\n", gFailures);
        return 1;
    }
    std::printf("Cyveyl CySkalyrLinkContracts PASSED\n");
    return 0;
}
