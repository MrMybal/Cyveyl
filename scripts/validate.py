#!/usr/bin/env python3
"""Automated Cyveyl validation pipeline: manifest SHA-256, RHI header isolation, CTest + Validation Layers."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    vs_dir = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
    )
    cand = vs_dir / (name + (".exe" if os.name == "nt" else ""))
    if cand.exists():
        return str(cand)
    raise RuntimeError(f"Tool '{name}' not found")


def verify_third_party_manifest() -> None:
    manifest_path = ROOT / "third_party" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = 0
    for comp in data.get("components", []):
        notice = comp.get("noticePath")
        if notice and not (ROOT / notice).exists():
            raise RuntimeError(f"Missing third-party license notice: {notice}")
        for entry in comp.get("files", []):
            rel = entry["archivePath"]
            p = ROOT / rel
            if not p.exists():
                raise RuntimeError(f"Missing vendored file: {rel}")
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if digest.lower() != entry["sha256"].lower():
                raise RuntimeError(f"SHA-256 mismatch for {rel}")
            checked += 1
    if checked == 0:
        raise RuntimeError("third_party/manifest.json verified 0 files!")
    print(f"[PASS] third_party/manifest.json verified ({checked} vendored files SHA-256 OK)")


def verify_rhi_header_isolation() -> None:
    forbidden = re.compile(r'#\s*include\s*[<"](vulkan/|volk\.h|vk_mem_alloc\.h)')
    interop_include = re.compile(r'#\s*include\s*[<"][^>"\n]*VulkanInterop\.h[>"]')
    include_dir = ROOT / "include"
    opt_in_interop = include_dir / "cyveyl" / "interop" / "VulkanInterop.h"
    leaks = []
    for h in include_dir.rglob("*.h"):
        # Native host integration explicitly opts into Vulkan; every other public
        # header must remain backend-neutral, including its transitive includes.
        if h == opt_in_interop:
            continue
        text = h.read_text(encoding="utf-8")
        if forbidden.search(text) or interop_include.search(text):
            leaks.append(str(h.relative_to(ROOT)))
    if leaks:
        raise RuntimeError(f"Public Vulkan header leak detected in: {', '.join(leaks)}")
    print("[PASS] RHI isolation audit: backend-neutral public headers; VulkanInterop.h is opt-in")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Cyveyl validation suite")
    parser.add_argument("--build-dir", default=str(ROOT / "build" / "windows-x64-tests"))
    parser.add_argument("--config", default="Release")
    parser.add_argument("--vk-layer-path", default=os.environ.get("VK_LAYER_PATH", ""))
    parser.add_argument("--run-examples", action="store_true")
    parser.add_argument("--run-sandbox-headless", action="store_true")
    parser.add_argument(
        "--allow-skips",
        action="store_true",
        help="Do not fail when GPU tests are skipped (exit 77: missing validation layers or ray query)",
    )
    args = parser.parse_args()

    verify_third_party_manifest()
    verify_rhi_header_isolation()

    env = os.environ.copy()
    if args.vk_layer_path:
        env["VK_LAYER_PATH"] = args.vk_layer_path

    ctest = find_tool("ctest")
    build_dir = Path(args.build_dir)
    result = subprocess.run(
        [ctest, "--test-dir", str(build_dir), "-C", args.config, "--output-on-failure"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    print(result.stdout, end="")
    print(result.stderr, end="")
    if result.returncode != 0:
        raise RuntimeError(f"CTest failed (exit {result.returncode})")
    skipped = [line.strip() for line in result.stdout.splitlines() if "***Skipped" in line]
    if skipped and not args.allow_skips:
        raise RuntimeError(
            f"{len(skipped)} GPU test(s) skipped (missing Vulkan validation layers or ray query): "
            "the '0 validation errors' criterion is not established. Install the Vulkan SDK / set "
            "--vk-layer-path, or pass --allow-skips explicitly."
        )

    bin_dir = build_dir / args.config
    ext = ".exe" if os.name == "nt" else ""
    if args.run_examples:
        for ex in (
            "cyveyl_example_headless_pathtrace",
            "cyveyl_example_cygamesdk_viewport",
            "cyveyl_example_multiscale_planet",
        ):
            exe = bin_dir / f"{ex}{ext}"
            subprocess.run([str(exe)], cwd=ROOT, env=env, check=True)
    if args.run_sandbox_headless:
        sb = bin_dir / f"cyveyl_sandbox{ext}"
        subprocess.run([str(sb), "--headless", "--frames", "4"], cwd=ROOT, env=env, check=True)

    print("[PASS] Cyveyl full validation succeeded with 0 errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
