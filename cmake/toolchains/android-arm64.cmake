# Offline Android ARM64-v8a Vulkan 1.3 + VK_KHR_ray_query toolchain wrapper for Cyveyl
if(NOT DEFINED ANDROID_NDK)
    if(DEFINED ENV{ANDROID_NDK_HOME})
        set(ANDROID_NDK "$ENV{ANDROID_NDK_HOME}")
    elseif(DEFINED ENV{ANDROID_NDK_ROOT})
        set(ANDROID_NDK "$ENV{ANDROID_NDK_ROOT}")
    elseif(DEFINED ENV{ANDROID_NDK})
        set(ANDROID_NDK "$ENV{ANDROID_NDK}")
    endif()
endif()

if(NOT ANDROID_NDK OR NOT EXISTS "${ANDROID_NDK}/build/cmake/android.toolchain.cmake")
    message(FATAL_ERROR
        "Cyveyl Android toolchain requires ANDROID_NDK_HOME (or -DANDROID_NDK=...) pointing to a local Android NDK.")
endif()

# try_compile projects re-read this file without the -D cache: forward the NDK path to them.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ANDROID_NDK)

set(ANDROID_ABI "arm64-v8a" CACHE STRING "Android ABI")
set(ANDROID_PLATFORM "android-33" CACHE STRING "Android API level (Vulkan 1.3+)")
set(ANDROID_STL "c++_static" CACHE STRING "Android C++ STL")

include("${ANDROID_NDK}/build/cmake/android.toolchain.cmake")
