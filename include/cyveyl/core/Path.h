#pragma once

// File paths and text. A path given or returned as text (std::string, std::string_view, messages,
// debug names) is UTF-8 on every system, like the text of CySokl and Cyprisme. Do not use
// std::filesystem::path(std::string) and path.string() for that: on Windows they go through the
// code page of the system, which reads UTF-8 as other letters, and path.string() throws when a
// letter is not in it.

#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

namespace cyveyl {

// The path as UTF-8 text. Never throws for its letters: what has no UTF-8 form (half of a UTF-16
// pair, accepted by Windows in a file name) becomes '?'.
[[nodiscard]] inline std::string pathToUtf8(const std::filesystem::path& path) {
    try {
        const std::u8string text = path.u8string();
        return std::string(text.begin(), text.end());
    } catch (const std::exception&) {
        std::string text;
        for (const auto unit : path.native()) {
            text += (unit > 0 && unit < 128) ? static_cast<char>(unit) : '?';
        }
        return text;
    }
}

// The path of a UTF-8 text. Text that is not UTF-8 is read in the system's own encoding: a caller
// that gives path.string() keeps its file.
[[nodiscard]] inline std::filesystem::path pathFromUtf8(std::string_view text) {
    try {
        return std::filesystem::path(std::u8string(text.begin(), text.end()));
    } catch (const std::exception&) {
        return std::filesystem::path(text);
    }
}

} // namespace cyveyl
