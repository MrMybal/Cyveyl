#pragma once

// Cyngine: what the library has to say goes to its host instead of stderr.
//
//   cyveyl::setLogSink(&sink, user);     // before the device is created
//
// Without a sink the messages go to stderr, as they did. The sink may be called from any thread
// that uses the library; `message` is valid during the call only.

#include <cstdint>

namespace cyveyl {

enum class LogLevel : std::uint8_t {
    Info = 0,
    Warning,
    Error,
};

using LogSink = void (*)(LogLevel level, const char* message, void* user);

void setLogSink(LogSink sink, void* user = nullptr) noexcept;

namespace detail {
// printf-like. One line, no trailing newline.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
void log(LogLevel level, const char* format, ...) noexcept;
} // namespace detail

} // namespace cyveyl
