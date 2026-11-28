#!/usr/bin/env python3
"""Offline cross-platform build helper for Cyveyl (zero network fetches)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_cmake() -> str:
    found = shutil.which("cmake")
    if found:
        return found
    vs_cmake = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )
    if vs_cmake.exists():
        return str(vs_cmake)
    raise RuntimeError("cmake executable not found in PATH or standard VS 2022 location")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Cyveyl offline via CMake")
    parser.add_argument("--preset", default="windows-x64-tests", help="CMake configure preset")
    parser.add_argument("--config", default="Release", choices=["Release", "Debug"])
    parser.add_argument("--examples", action="store_true", help="Enable CYVEYL_BUILD_EXAMPLES")
    parser.add_argument("--sandbox", action="store_true", help="Enable CYVEYL_BUILD_SANDBOX")
    parser.add_argument("--measurements", action="store_true", help="Enable CYVEYL_BUILD_MEASUREMENTS")
    parser.add_argument("--install-prefix", default="", help="Optional cmake --install prefix")
    args = parser.parse_args()

    cmake = find_cmake()
    build_dir = ROOT / "build" / args.preset

    cfg_cmd = [cmake, "--preset", args.preset]
    if args.examples:
        cfg_cmd.append("-DCYVEYL_BUILD_EXAMPLES=ON")
    if args.sandbox:
        cfg_cmd.append("-DCYVEYL_BUILD_SANDBOX=ON")
    if args.measurements:
        cfg_cmd.append("-DCYVEYL_BUILD_MEASUREMENTS=ON")

    subprocess.run(cfg_cmd, cwd=ROOT, check=True)
    build_cmd = [cmake, "--build", str(build_dir), "--config", args.config]
    if os.name == "nt":
        build_cmd += ["--", "/m:4"]
    else:
        build_cmd += ["--parallel"]
    subprocess.run(build_cmd, cwd=ROOT, check=True)

    if args.install_prefix:
        subprocess.run(
            [cmake, "--install", str(build_dir), "--config", args.config, "--prefix", args.install_prefix],
            cwd=ROOT,
            check=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
