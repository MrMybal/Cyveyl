---
id: materials
title: Create OpenPBR materials
description: Build material parameters and share the same shading model across render modes.
section: Rendering
parent: rendering
order: 4
revision: 1
previous: rendering
next: render-graph
---

## Add a material {#builder}

Include `cyveyl/scene/Material.h` or the umbrella header. `MaterialBuilder` produces the material data consumed by `GpuScene::addMaterial`. The returned index can be assigned to `InstanceDesc::materialIndex`.

```cpp
const auto gold = scene.addMaterial(
    cyveyl::scene::MaterialBuilder{}
        .baseColor(0.98f, 0.78f, 0.30f)
        .metallic(1.0f)
        .roughness(0.16f)
        .build());
```

Use a dielectric base with a coat for ceramic-like surfaces, or metallic weight and base color for conductors. Texture management is provided by `TextureManager`. The current optional glTF scene loader creates default OpenPBR colors; it does not transfer a complete glTF texture/material setup.

## Understand the shared BSDF {#bsdf}

Raster resolve, hybrid lighting and both path tracers evaluate the Slang `OpenPbrSlab` model. It includes anisotropic GGX, rough diffuse, conductor tint, multiple-scattering compensation, coat, thin-film interference and fuzz. Different visibility, sampling and reconstruction methods can still produce different images.

`ISlab` defines evaluation, sampling, directional albedo and emission. `VerticalLayer<Top, Bottom>` composes layers; `HorizontalMix<A, B>` blends slab models. These are shader-side compile-time interfaces, not a graphical material editor.

## Compare a surface {#compare}

Start with the same camera, lighting and exposure in raster and offline modes. Let the offline image accumulate before comparing it. Disable temporal history after changing the setup and inspect world normals if a surface shades unexpectedly. Check texture color space, UVs and roughness before increasing the sample count.
