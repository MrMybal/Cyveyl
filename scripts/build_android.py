#!/usr/bin/env python3
"""Offline Android ARM64-v8a cross-compilation script for Cyveyl (Vulkan 1.3 + VK_KHR_ray_query)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-compile Cyveyl for Android ARM64-v8a")
    parser.add_argument("--ndk", default=os.environ.get("ANDROID_NDK_HOME", ""))
    parser.add_argument("--cyprisme-android-prefix", default="", help="Installed Cyprisme Android ARM64 prefix")
    parser.add_argument("--cyskalyr-android-prefix", default="", help="Installed CySkalyr Android ARM64 prefix")
    parser.add_argument("--cysokl-android-prefix", default="", help="Installed CySokl Android ARM64 prefix")
    parser.add_argument("--abi", default="arm64-v8a")
    parser.add_argument("--api", default="android-33")
    parser.add_argument("--build-dir", default=str(ROOT / "build" / "android-arm64"))
    args = parser.parse_args()

    if not args.ndk or not (Path(args.ndk) / "build" / "cmake" / "android.toolchain.cmake").exists():
        print(
            "[INFO] Android NDK not detected (set ANDROID_NDK_HOME or pass --ndk <path>). "
            "Toolchain file cmake/toolchains/android-arm64.cmake is ready for offline ARM64 builds.",
            file=sys.stderr,
        )
        return 2

    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("cmake not found in PATH")

    cmd = [
        cmake,
        "-S", str(ROOT),
        "-B", args.build_dir,
        "-G", "Ninja",
        f"-DCMAKE_TOOLCHAIN_FILE={ROOT / 'cmake' / 'toolchains' / 'android-arm64.cmake'}",
        f"-DANDROID_NDK={args.ndk}",
        f"-DANDROID_ABI={args.abi}",
        f"-DANDROID_PLATFORM={args.api}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCYVEYL_BUILD_TESTS=OFF",
        "-DCYVEYL_BUILD_SANDBOX=OFF",
    ]
    prefixes = [p for p in (args.cyprisme_android_prefix, args.cyskalyr_android_prefix, args.cysokl_android_prefix) if p]
    if prefixes:
        cmd.append("-DCMAKE_PREFIX_PATH=" + ";".join(prefixes))
        cmd.append("-DCMAKE_FIND_ROOT_PATH=" + ";".join(prefixes))

    subprocess.run(cmd, cwd=ROOT, check=True)
    subprocess.run([cmake, "--build", args.build_dir, "--parallel"], cwd=ROOT, check=True)
    print(f"[PASS] Cyveyl Android {args.abi} ({args.api}) built at {args.build_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
