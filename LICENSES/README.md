# Bullet 4 Licenses & Third-Party Notices

Bullet 4 is primarily licensed under the **[Apache License, Version 2.0](../LICENSE)**
([`Apache-2.0.txt`](Apache-2.0.txt)).

Individual source files, third-party libraries, ported algorithms, and bundled
sample assets included in this repository retain their original copyright notices
and permissive licenses as listed below.

## Core & Ported Source Code in This Repository

| Component | Path(s) | Copyright / Attribution | License | Full Text |
|---|---|---|---|---|
| Bullet 4 | `src/`, `examples/`, `extras/`, `test/` | NVIDIA CORPORATION & AFFILIATES; Bullet 4 / Erwin Coumans & contributors | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |
| Bullet 3 heritage (OpenCL→CUDA pipeline, CPU collision/BVH, OpenGL visualizer, sponge FEM) | `src/bullet4/`, `examples/visualizer/opengl/`, `examples/sponge/Sponge.cu` | Erwin Coumans, Gino van den Bergen, Takahiro Harada (AMD), Nathanael Presson, Ole Kniemeyer (MAXON), Xuchen Han (Google Inc.) | Zlib | [`Zlib.txt`](Zlib.txt) |
| Tiny Differentiable Simulator visualizer math & callbacks | `examples/visualizer/math/tiny/`, `examples/visualizer/opengl/` | Copyright 2020 Google LLC | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |
| Box3D ported kernels & solver concepts | `src/bullet4/rigidbody/kernels/` | Copyright (c) 2026 Erin Catto | MIT | [`Box3D-MIT.txt`](Box3D-MIT.txt) |
| Jolt Physics GJK / EPA / convex manifold ports | `src/bullet4/narrowphase/gjk/{convex_contact_jolt,epa_jolt,gjk_jolt,convex_support}.h` | Copyright 2021 Jorrit Rouwe (Jolt Physics Library) | MIT | [`JoltPhysics-MIT.txt`](JoltPhysics-MIT.txt) |
| MuJoCo Warp GJK distance port | `src/bullet4/narrowphase/gjk/gjk_mujoco.h` | Copyright 2025 The Newton Developers (MuJoCo Warp) | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |
| SDF-DCD collision kernels | `src/bullet4/narrowphase/kernels/sdf_collision_cuda.cu` | Copyright (c) 2026 Chris Giles | MIT | [`SDF-DCD-MIT.txt`](SDF-DCD-MIT.txt) |
| NeDO cloth optimizer equations | `examples/sponge/MMP_ClothNeDO.cu` | Zhou et al., Neural Deformable Optimizer | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |
| Procedural Chess Set (Path Tracer) | `examples/browser/samples/b4_pt_procedural.h` | Copyright (c) 2026 NVIDIA (Warp-OptiX) | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |

## Third-Party Libraries in `third_party/`

| Library | Path | Copyright / Attribution | License | Full Text |
|---|---|---|---|---|
| Dear ImGui 1.92.7 | `third_party/dear_imgui/` | Copyright (c) 2014-2026 Omar Cornut | MIT | [`DearImGui-MIT.txt`](DearImGui-MIT.txt) |
| Google FlatBuffers | `third_party/flatbuffers/` | Copyright 2014-2025 Google Inc. | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |
| `stb_image` & `stb_image_write` (+ `imstb_*.h`) | `third_party/stb_image/`, `third_party/dear_imgui/imstb_*.h` | Copyright (c) 2017 Sean Barrett | MIT / Unlicense | [`stb-MIT-Unlicense.txt`](stb-MIT-Unlicense.txt) |
| `tinyobjloader` (v2) | `third_party/tinyobjloader/` | Copyright (c) 2012-2018 Syoyo Fujita and contributors | MIT | [`tinyobjloader-MIT.txt`](tinyobjloader-MIT.txt) |
| `bullet_wavefront` (`tinyobjloader` v0.x) | `third_party/bullet_wavefront/` | Copyright (c) 2012-2013 Syoyo Fujita | BSD-2-Clause | [`bullet_wavefront-BSD-2-Clause.txt`](bullet_wavefront-BSD-2-Clause.txt) |
| GLAD, Khronos headers & `linmath.h` | `third_party/glad/` | The Khronos Group Inc.; David Herberth (GLAD); Wolfgang Draxinger (`linmath.h`) | MIT / CC0 / WTFPL | [`glad-Khronos-MIT.txt`](glad-Khronos-MIT.txt) |
| Optional X11 headers | `third_party/optionalX11/` | The Open Group; Digital Equipment Corporation; Silicon Graphics Computer Systems, Inc. | MIT / X11 | [`optionalX11-MIT-OpenGroup.txt`](optionalX11-MIT-OpenGroup.txt) |

## Bundled Sample Assets & Embedded Data

| Asset | Path | Copyright / Attribution | License | Full Text |
|---|---|---|---|---|
| SDF-DCD Gear mesh & distance field | `examples/assets/sdf_dcd/` | Copyright (c) 2026 Chris Giles | MIT | [`SDF-DCD-MIT.txt`](SDF-DCD-MIT.txt) |
| Unitree G1 29-DOF URDF & STL meshes | `examples/assets/unitree_g1/` | Copyright (c) 2016-2022 Unitree Robotics | BSD-3-Clause | [`Unitree-G1-BSD-3-Clause.txt`](Unitree-G1-BSD-3-Clause.txt) |
| Open Sans Regular (compressed UI font) | `examples/visualizer/opengl/tiny_open_sans_compressed.h` | Steve Matteson / Ascender Corp (Google Fonts) | Apache-2.0 | [`Apache-2.0.txt`](Apache-2.0.txt) |
| NIST Task Board threaded nut & bolt convex pieces | `examples/nist_nutbolt/data/` | Parametric ISO metric thread geometry exported from `assembly-nist` / NIST Assembly Task Board 1 | Apache-2.0 / Public Domain | [`Apache-2.0.txt`](Apache-2.0.txt) |

## Optional Runtime-Downloaded Assets (Not Bundled)

For meshes and path-tracer archives fetched on demand from upstream servers at
runtime (including Pollen Robotics Microduck meshes under **CC BY-NC-SA 4.0**
and Morgan McGuire Computer Graphics Archive models under **CC BY 3.0 / 4.0 / CC0**),
see [`Runtime-Downloaded-Assets.md`](Runtime-Downloaded-Assets.md).
