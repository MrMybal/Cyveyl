#pragma once

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace cyveyl {

enum class StatusCode : std::uint32_t {
    Ok = 0,
    InvalidArgument,
    OutOfBounds,
    NotFound,
    IoError,
    AllocationFailed,
    OutOfDeviceMemory,
    DeviceCreationFailed,
    DeviceLost,
    UnsupportedFeature,
    ShaderCompileFailed,
    InvalidSpirv,
    PipelineCreationFailed,
    GraphCycle,
    GraphInvalidState,
    SwapchainOutOfDate,
    ValidationError,
    InternalError,
    Timeout, // a bounded wait ended before its condition (e.g. Swapchain::waitForPresent)
};

[[nodiscard]] constexpr const char* statusCodeName(StatusCode code) noexcept {
    switch (code) {
    case StatusCode::Ok:
        return "Ok";
    case StatusCode::InvalidArgument:
        return "InvalidArgument";
    case StatusCode::OutOfBounds:
        return "OutOfBounds";
    case StatusCode::NotFound:
        return "NotFound";
    case StatusCode::IoError:
        return "IoError";
    case StatusCode::AllocationFailed:
        return "AllocationFailed";
    case StatusCode::OutOfDeviceMemory:
        return "OutOfDeviceMemory";
    case StatusCode::DeviceCreationFailed:
        return "DeviceCreationFailed";
    case StatusCode::DeviceLost:
        return "DeviceLost";
    case StatusCode::UnsupportedFeature:
        return "UnsupportedFeature";
    case StatusCode::ShaderCompileFailed:
        return "ShaderCompileFailed";
    case StatusCode::InvalidSpirv:
        return "InvalidSpirv";
    case StatusCode::PipelineCreationFailed:
        return "PipelineCreationFailed";
    case StatusCode::GraphCycle:
        return "GraphCycle";
    case StatusCode::GraphInvalidState:
        return "GraphInvalidState";
    case StatusCode::SwapchainOutOfDate:
        return "SwapchainOutOfDate";
    case StatusCode::ValidationError:
        return "ValidationError";
    case StatusCode::InternalError:
        return "InternalError";
    case StatusCode::Timeout:
        return "Timeout";
    }
    return "Unknown";
}

struct Status {
    StatusCode code = StatusCode::Ok;
    std::string message;

    [[nodiscard]] static Status ok() noexcept {
        return Status{};
    }

    [[nodiscard]] static Status error(StatusCode errCode, std::string msg = {}) {
        return Status{errCode, std::move(msg)};
    }

    [[nodiscard]] bool isOk() const noexcept {
        return code == StatusCode::Ok;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return isOk();
    }
};

template <typename T>
class Result {
public:
    Result(T value) noexcept(std::is_nothrow_move_constructible_v<T>)
        : storage_(std::move(value)) {}

    Result(Status err) : storage_(std::move(err)) {
        assert(std::get<Status>(storage_).code != StatusCode::Ok);
    }

    [[nodiscard]] static Result<T> error(StatusCode code, std::string msg = {}) {
        return Result<T>(Status::error(code, std::move(msg)));
    }

    [[nodiscard]] bool hasValue() const noexcept {
        return std::holds_alternative<T>(storage_);
    }

    [[nodiscard]] bool isOk() const noexcept {
        return hasValue();
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return hasValue();
    }

    [[nodiscard]] T& value() noexcept {
        assert(hasValue());
        if (!hasValue()) {
            std::fprintf(stderr, "[FATAL] Result::value() called on error: %s (%s)\n",
                         statusCodeName(std::get<Status>(storage_).code),
                         std::get<Status>(storage_).message.c_str());
            std::fflush(stderr);
        }
        return std::get<T>(storage_);
    }

    [[nodiscard]] const T& value() const noexcept {
        assert(hasValue());
        if (!hasValue()) {
            std::fprintf(stderr, "[FATAL] Result::value() called on error: %s (%s)\n",
                         statusCodeName(std::get<Status>(storage_).code),
                         std::get<Status>(storage_).message.c_str());
            std::fflush(stderr);
        }
        return std::get<T>(storage_);
    }

    [[nodiscard]] T&& takeValue() noexcept {
        assert(hasValue());
        if (!hasValue()) {
            std::fprintf(stderr, "[FATAL] Result::takeValue() called on error: %s (%s)\n",
                         statusCodeName(std::get<Status>(storage_).code),
                         std::get<Status>(storage_).message.c_str());
            std::fflush(stderr);
        }
        return std::move(std::get<T>(storage_));
    }

    [[nodiscard]] Status status() const {
        if (hasValue()) {
            return Status::ok();
        }
        return std::get<Status>(storage_);
    }

    [[nodiscard]] StatusCode code() const noexcept {
        if (hasValue()) {
            return StatusCode::Ok;
        }
        return std::get<Status>(storage_).code;
    }

private:
    std::variant<T, Status> storage_;
};

} // namespace cyveyl
