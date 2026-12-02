#include "debug/Trace.h"

static_assert(CYVEYL_TRACE_ENABLED == 0);
CYVEYL_TRACE_VALUE_DEFINE(kValue, "Cyveyl.Disabled", "count", UInt64);

int main() {
    int evaluations = 0;
    CYVEYL_TRACE_SCOPE(++evaluations);
    CYVEYL_TRACE_VALUE(kValue, ++evaluations);
    CYVEYL_TRACE_LOG(Error, ++evaluations, ++evaluations);
    return evaluations == 0 ? 0 : 1;
}
