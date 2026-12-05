# Quest 3 / Adreno 740: why Cyveyl's GPU passes fail

Open work, separate from the CySkalyr migration. Cyveyl 1.0.0, 2.0.0, 2.0.1 and 2.3.0 behave the same
way: in 2.3.0 every test that creates the renderer's pipelines (the 11 new ones included) crashes in
the same compiler, see `results/tests-2.3.0.txt`.

## What is known (2026-12-01)

- On the Quest 3, **13 of the 19 tests crash** when their pipelines are created. The crash is in
  `/vendor/lib64/libllvm-qgl.so`, the shader compiler of the Adreno driver (null pointer
  dereference): see `results/crash-and-neural.txt`.
- The tests that pass are `contracts`, `cyskalyr_link_contracts`, `neural_contracts`,
  `upload_formats` and `rhi_headless`. `neural_op_parity` fails on two F16 convolutions (1 and 3
  values out of tolerance; every F32 case passes). See `results/tests-2.0.x.txt`.
- **The same 16 compute shaders crash the compiler with the 1.0.0 SPIR-V and with the 2.0.0
  SPIR-V** (`results/probe-1.0.0.txt`, `results/probe-2.0.0.txt`): `ClusterCull`, `ClusterCullPass1`,
  `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`,
  `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`,
  `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`.
- In the same part of the list, 15 compute shaders create their pipeline: `AutoExposure`,
  `AutoExposureHistogram`, `AutoExposureReduce`, `Bloom`, `ComputeFill`, `FsrRcasSharpen`,
  `FsrTemporalUpscale`, `FxaaLensFx`, `HizDownsample`, `IblPrefilterIrradiance`,
  `IblPrefilterSpecular`, `JointBilateralSpatial`, `JointBilateralTemporal`, `LightShafts`,
  `MotionBlur`.
- **Not probed**: the compute shaders after `MotionBlur` in alphabetical order, and the graphics
  stages. Both sweeps lost the headset (it rebooted) while probing `NnConv2dCoopMatF16.cs.spv`, a
  cooperative-matrix shader that the Adreno 740 does not support. The neural runtime never loads it
  there (`VK_KHR_cooperative_matrix` is absent).
- Not established: what the 16 failing shaders have in common.

## Rules

- **Warn the owner before running any GPU probe on the headset.** It rebooted twice during these
  sweeps, and other agents run their tests on it.
- Do not probe `NnConv2dCoopMatF16.cs.spv` on a device without `VK_KHR_cooperative_matrix`.
- No validation layer: neither the NDK nor the headset has `VK_LAYER_KHRONOS_validation`. Build the
  Android tests with `-DCYVEYL_ENABLE_VALIDATION=OFF`, or they exit with 77 (skipped).

## How the results were produced

### The tests

The tests look for their shaders at the host paths compiled into them (`CYVEYL_SOURCE_DIR`,
`CYVEYL_SHADER_BINARY_DIR`, `CYPRISME_SHADERS_DIR`, `CYPRISME_SHARED_HEADERS_DIR`, for example
`<build-host-path>`). On Android these are relative paths, so the same tree is recreated under the
directory the tests run from:

1. Configure `build/quest3-gpu` with the Android toolchain (`cmake/toolchains/android-arm64.cmake`),
   the Android prefixes of Cyprism, CySkalyr and CySokl, `-DCYVEYL_BUILD_TESTS=ON
   -DCYVEYL_ENABLE_VALIDATION=OFF` and the Windows `slangc` (SPIR-V does not depend on the host),
   then build.
2. On the headset, under `/data/local/tmp/cyveyl-q3`: `bin/` holds the 19 test executables, and
   `<compiled-source-root>/shaders`, `<compiled-build-root>/shaders`, and
   the two Cyprism directories hold copies of the host directories. A Windows `tar` drops the `D:`
   prefix: create `D:` on the device and move the tree into it.
3. `run-tests.sh` (copy it with LF line endings) runs every test with `TMPDIR` set and prints
   `name result seconds`.

### The probe

`probe/` builds `cyveyl_spirv_probe` against an installed Android Cyveyl prefix. It creates **one
compute pipeline** from one `.spv` file with Cyveyl's RHI (validation off) and exits with 0, or 2 to 5
for a file, device, shader or pipeline error. A driver crash ends only that process (139).
The entry point is read from the file's first `OpEntryPoint`. Graphics stages are skipped.

Run it **one file per adb call** and keep the results on the host as you go: when the headset
reboots, the remaining calls fail with "no devices" and the results so far are kept.

```sh
adb shell "cd /data/local/tmp/cyveyl-q3 && ./cyveyl_spirv_probe spv/Gtao.cs.spv; echo \$?"
```

## Suggested next steps

1. Reduce one failing shader (`Gtao` or `MipFeedback`, both small) until the instruction that
   crashes the compiler is found, and compare with a passing one (`HizDownsample`).
2. Then decide: rewrite the pattern in the shaders, change a Slang option, or report it to Meta with
   the reduced SPIR-V.
3. Separately, find why the F16 convolutions of the neural runtime exceed their tolerance on Adreno
   (two of about twenty cases).
