#pragma once

#ifndef CYVEYL_TRACE_ENABLED
#define CYVEYL_TRACE_ENABLED 0
#endif

#if CYVEYL_TRACE_ENABLED
#include <CyInsightLib/Macros.hpp>
#if !CYINSIGHTLIB_ENABLED
#error "CYVEYL_TRACE requires an enabled common CyInsightLib runtime"
#endif
#define CYVEYL_TRACE_SCOPE(name) CYI_SCOPE(name)
#define CYVEYL_TRACE_LOG(level, category, message) CYI_LOG(level, category, message)
#define CYVEYL_TRACE_VALUE_DEFINE(id, name, unit, type) CYI_VALUE_DEFINE(id, name, unit, type)
#define CYVEYL_TRACE_VALUE(id, value) CYI_VALUE_SET(id, value)
#else
#define CYVEYL_TRACE_SCOPE(...) ((void)0)
#define CYVEYL_TRACE_LOG(...) ((void)0)
#define CYVEYL_TRACE_VALUE_DEFINE(...) static_assert(true, "")
#define CYVEYL_TRACE_VALUE(...) ((void)0)
#endif
