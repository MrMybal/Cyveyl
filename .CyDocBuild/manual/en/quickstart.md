---
id: quickstart
title: Build your first viewport
description: Configure the dependencies, build on Windows and launch the sandbox.
section: Guides
parent: overview
order: 1
revision: 1
previous: overview
next: sandbox
---

## Prepare the tools {#requirements}

Use CMake 3.24+, a C++20 compiler and Python 3. The Windows presets select Visual Studio 2022 x64. For a portable build, install Ninja and a suitable compiler. Install a Vulkan driver meeting the [device requirements](doc:overview#platforms).

Build and install Cyprisme for the same architecture and configuration first. Its package must provide `Cyprisme::Runtime`; the examples, sandbox and GPU tests also use `Cyprisme::Cook`. The optional glTF loader is built only when `Cyprisme::Gltf` is available.

Install Slang locally to compile the rendering shaders. Set `SLANG_DIR` to its SDK root, or put `slangc` on PATH. A Vulkan SDK can also provide the compiler. The core libraries can compile without Slang, but running the renderer requires matching shader binaries or a compiler. Install the Khronos validation layers if you leave validation enabled.

## Build on Windows {#windows}

From the Cyveyl source root, set `CYPRISME_PREFIX` to your installed Cyprisme prefix. The following paths are examples to adapt:

```powershell
$env:CYPRISME_PREFIX = 'C:/SDK/Cyprisme'
$env:SLANG_DIR = 'C:/SDK/slang'
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
```

CMake uses the vendored Vulkan headers, volk and VMA without downloading them. Dependencies and toolchains must already be installed. The command builds Release libraries, the sandbox, examples, measurements and test executables under `build/windows-x64-tests/`.

```powershell
./build/windows-x64-tests/Release/cyveyl_sandbox.exe
```

The sandbox opens a demo scene. See its [controls and modes](doc:sandbox). For an offscreen run:

```powershell
./build/windows-x64-tests/Release/cyveyl_sandbox.exe --headless --frames 4
```

## Portable and Android builds {#portable}

With Ninja, a local Slang installation and a matching Cyprisme prefix:

```sh
cmake --preset portable-tests -DCMAKE_PREFIX_PATH=/opt/cyprisme -DCYVEYL_BUILD_EXAMPLES=ON -DCYVEYL_BUILD_SANDBOX=ON
cmake --build --preset portable-tests
```

On non-Windows systems the sandbox has no native window implementation; use `--headless`. For Android, put CMake and Ninja on PATH and supply a local NDK plus an Android ARM64 Cyprisme installation:

```sh
python scripts/build_android.py --ndk /opt/android-ndk --cyprisme-android-prefix /opt/cyprisme-android
```

This produces libraries, not an Android application or a window integration.

## Install the SDK {#install}

```sh
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

The prefix receives headers, static libraries, CMake exports, shader sources, license notices and the complete manual under `share/Cyveyl/Documentation/`. Application deployment must also supply its shader binaries and runtime resources. Continue with [application integration](doc:integration).
