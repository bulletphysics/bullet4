# Bullet 4 native examples

Start with the [C++ and CUDA quickstart](../docs/bullet4quickstart.md).
Use the [Example Browser](browser/README.md) to switch between Microduck
Downhill Ski, trained robotics policies (Wuji Hand 2, NVIDIA Dex, MimicKit
DeepMimic, CartPole), Piper arm manipulation, deformable foam/cloth/reduced
models, thin plates, SDF-DCD gears, threaded parts, massive-scale benchmarks,
and 11 native C++/CUDA Path Tracer scenes. Run `--list` to see your build's samples.

## Build from the Bullet 4 root

```sh
cmake -S . -B build-cpu -DB4_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target headless_boxes minimal_broadphase bullet4_example_browser -j
./build-cpu/examples/headless_boxes
./build-cpu/examples/broadphase/minimal_broadphase
./build-cpu/examples/browser/bullet4_example_browser --list
./build-cpu/examples/browser/bullet4_example_browser --sample CartPole --offline --headless --steps 15
```

For CUDA, configure a separate tree. The visualizers are part of Bullet 4.
Desktop windows require OpenGL. Use headless options for physics checks.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target bullet4_example_browser render_boxes sdf_gear_board nist_nutbolt -j
./build-cuda/examples/browser/bullet4_example_browser --sample "NIST Nut & Bolt" --viewer pathtracer
./build-cuda/examples/nist_nutbolt --check
```

| Find an example | What to try |
|---|---|
| [Headless boxes](render_boxes/headless_boxes.cpp) and [render_boxes](render_boxes/) | Inspect contact count and settling, switch renderers, profile a stack |
| [Broadphase](broadphase/) | `minimal_broadphase` and `cd_broadphase_benchmark` isolate pair generation |
| [Gear board](sdf_gear/) and [NIST](nist_nutbolt/) | Compare convex and distance field contacts or check a threaded engagement |
| [Deformable demos](#deformable-demos) | Try cloth, pinching, a Piper grasp and a reduced modal benchmark |
| [Sponge](sponge/README.md) | Compare full FEM with 24 elastic modes on CUDA |
| [Native learning](cpp_rl/README.md) | Train CartPole, MicroDuck or Wuji, build the Wuji and Dex evaluators |
| [Example Browser samples](#example-browser-samples) | All 29 built-in scenes: Microduck Ski, Robotics, Deformables, Complex Shapes, Massive Scale, Path Tracer |
| [Browser](browser/README.md) and [visualizers](visualizer/) | Embed the C++ UI or [build it for WebAssembly](../docs/bullet4quickstart.md#run-in-a-web-browser) |
| [G1 and boxes](tds_g1_boxes/), [G1 Newton](tds_g1_newton/), [tds_bake](tds_bake/README.md) | Run articulated robots and generate specialized dynamics with TDS |

The [Metamorphysics catalog](https://github.com/bulletphysics/metamorphysics/blob/main/examples/README.md)
covers Python bindings and samples. The legacy `HelloWorldCUDA.cpp` is outside
the current CMake targets. Use `headless_boxes` for a first program.

## Example Browser samples

`bullet4_example_browser` registers 29 built-in samples across six categories
(see [browser/README.md](browser/README.md) for controls, recording/replay,
and WebAssembly builds). Pass `--sample NAME` to launch any entry directly.

### Games
- **[Microduck Downhill Ski](browser/samples/microduck_ski/README.md)** ([`b4_sample_microduck_ski.cpp`](browser/samples/b4_sample_microduck_ski.cpp)) — Default native startup sample: bit-exact port of the [metamorphysics.ai](https://metamorphysics.ai) ski game with shared online top-10 leaderboard (`--offline` disables network); fetches Pollen Robotics CC BY-NC-SA 4.0 meshes at runtime into `~/.cache/bullet4_assets`.

### Robotics
- **Wuji Hand 2** ([`b4_sample_wuji_hand.cpp`](browser/samples/b4_sample_wuji_hand.cpp)) — In-hand cube reorientation with pre-trained RL policy (CUDA policy grid + Bullet 4 ABA fallback, right-mouse picking).
- **NVIDIA Dex** ([`b4_sample_nvidia_dex.cpp`](browser/samples/b4_sample_nvidia_dex.cpp)) — Rizon 4s + Sharpa Wave pre-trained RL policy inserting FMB `peg93` into `board571` (CUDA policy + Bullet 4 fallback).
- **Piper ImGui** ([`b4_sample_piper_imgui.cpp`](browser/samples/b4_sample_piper_imgui.cpp)) — AgileX Piper 6-DOF arm and parallel-jaw gripper picking a 2 cm cube via a live editable ImGui state machine.
- **Sponge Rub** ([`b4_sample_sponge_rub.cpp`](browser/samples/b4_sample_sponge_rub.cpp)) — Tetrahedral deformable foam sponge wiping a bent steel bar with Mouse, Piper gripper, or Wuji Hand 2.
- **MimicKit DeepMimic** ([`b4_sample_deepmimic.cpp`](browser/samples/b4_sample_deepmimic.cpp)) — DeepMimic humanoid spin kick with pre-trained `[1024, 512]` CUDA policy + 240 Hz contact physics + screen-space white reference skeleton overlay (plus CPU clip playback fallback).
- **CartPole** ([`b4_sample_cartpole.cpp`](browser/samples/b4_sample_cartpole.cpp)) — Embedded pre-trained policy (up to 1,024 tiled GPU rollouts, centered close-up view) + live headless PPO training, TensorBoard curves, and policy snapshot comparison.

### Deformables
See [Deformable demos](#deformable-demos) below: **Piper Deformable Grasp**, **Reduced Deformables**, **Volumetric Deformables**, and **Deformable Cloth**.

### Complex Shapes & Precision
- **Thin Plates (DAT + Compounds)** ([`b4_sample_thin_plates.cpp`](browser/samples/b4_sample_thin_plates.cpp)) — Thin 33/193-hull compound dinner plates with Planar Divide & Truncate (DAT), speculative contacts, and manifold reduction.
- **SDF-DCD Connected Gears** ([`b4_sample_sdf_gears.cpp`](browser/samples/b4_sample_sdf_gears.cpp)) — Fixed-root 1-DOF ABA gear trains with gold idlers, violet Z-compounds, Giles & Andrews SDF-DCD or 41-hull convex collision, right-drag gear turning, and motorized Gear 0 with auto-reverse (3 s default).
- **NIST Nut & Bolt** ([`b4_sample_nist.cpp`](browser/samples/b4_sample_nist.cpp)) — Threaded ISO metric nut & bolt engagement (`N4`–`N16`) with interactive twisting hand.
- **Formula Terrain & Anisotropic Friction** ([`b4_sample_formula_terrain.cpp`](browser/samples/b4_sample_formula_terrain.cpp)) — Analytical winding snow hill (`setExternalContacts`) comparing anisotropic ski sleds against isotropic boxes and spheres.

### Massive Scale
- **PEEL Dominoes Ring Grid** ([`b4_sample_dominoes_cairns.cpp`](browser/samples/b4_sample_dominoes_cairns.cpp)) — Concentric PEEL domino spirals starting at `1x1` (3,200 dominoes) and scalable up to `20x20` (1.28M+ bodies on LBVH/DBVH).
- **Convex Stone Cairns** ([`b4_sample_dominoes_cairns.cpp`](browser/samples/b4_sample_dominoes_cairns.cpp)) — 45 distinct lumpy convex stones per tapering 9-course cairn, tiled up to 11,520 convex hulls.
- **Stress Stack** ([`b4_sample_dominoes_cairns.cpp`](browser/samples/b4_sample_dominoes_cairns.cpp)) — Scalable `X × Y × Z` staggered rigid-body stack benchmark (64,000+ bodies on CUDA).

### Path Tracer (C++/CUDA & Metal)
Native C++ port ([`b4_sample_pathtracer.cpp`](browser/samples/b4_sample_pathtracer.cpp), [`b4_pt_procedural.h`](browser/samples/b4_pt_procedural.h), [`b4_pt_loaders.h`](browser/samples/b4_pt_loaders.h)) of all 11 `TinyPathTracer` scenes — automatically enables `TinyPathTracer` with **Auto upscale** on by default:
- **Built-in procedural (zero download):** `Marble Atrium`, `Hotel Lobby`, `Chess Set` (`Wood` and `Glass & Gold` modes).
- **Cached / runtime-downloaded with live ImGui progress bar** (from original upstream URLs into `~/.cache/tinyopengl3/casual-effects`): `Cornell Box 2026` (glTF + 4K EXR, 4 reference views via `F`, `Env Rotation`, `Sky Scale`), `Holiday Still Life` (glTF + Stanford bunny), `Cornell Box` (6 variants), `Crytek Sponza`, `Mori Knob`, `Fireplace Room`, `Living Room`, and `Amazon Bistro` (1.4 GB, click-to-confirm). See [LICENSES/Runtime-Downloaded-Assets.md](../LICENSES/Runtime-Downloaded-Assets.md).

## Deformable demos

The [Example Browser](browser/README.md) includes scenes ported from Bullet 3's
[DeformableDemo](https://github.com/bulletphysics/bullet3/tree/master/examples/DeformableDemo)
and [ReducedDeformableDemo](https://github.com/bulletphysics/bullet3/tree/master/examples/ReducedDeformableDemo).
Use the CPU build from above or substitute `build-cuda`. For the original
meshes and precomputed modes, point `BULLET3_DATA` at your Bullet 3 data folder.

```bash
export BULLET3_DATA="$PWD/../bullet3/data"
viewer=./build-cpu/examples/browser/bullet4_example_browser
"$viewer" --sample "Reduced Deformables"
"$viewer" --sample "Volumetric Deformables"
"$viewer" --sample "Deformable Cloth"
"$viewer" --sample "Piper Deformable Grasp"
```

| Sample | Try this in the UI |
|---|---|
| [Reduced Deformables](browser/samples/b4_sample_reduced_deformables.cpp) | In **Torus Grid Benchmark**, switch **Solver** between Reduced Modal, Full Corotated FEM and Full Neo-Hookean FEM. Use **Mode Visualizer** to inspect individual deformation patterns. |
| [Volumetric Deformables](browser/samples/b4_sample_deformables.cpp) | Compare the two material laws on a falling block, a tangled cube, a collision or a pinch. |
| [Deformable Cloth](browser/samples/b4_sample_deformables.cpp) | Try anchors, friction, draping and self-collision. Change grid resolution and bending stiffness. |
| [Piper Deformable Grasp](browser/samples/b4_sample_piper_deformable_grasp.cpp) | Choose a soft cube, reduced cube, ball, torus, banana or cloth. Compare which shapes the gripper can hold. |

To repeat the torus comparison from a shell or an agent, pass the zero-based
menu indices with `--param`. Check the solver name, object count and time per
step in each line of output. The three runs select reduced modal, corotational
FEM and Neo-Hookean FEM in that order.

```bash
viewer=./build-cpu/examples/browser/bullet4_example_browser
for solver in 0 1 2; do
  "$viewer" --sample "Reduced Deformables" --param "Scene=0" \
    --param "Solver=$solver" --headless --steps 60
done
```

Headless mode enables offline behavior. The [loader](browser/samples/b4_deformable_common.h)
can use procedural geometry and fallback modes. For comparisons, match the
actual mesh, mode count and number of objects across runs. A modal basis
limits the number of deformation coordinates to update. That can save time
over many RL rollouts. Compare grip stability and slip against full FEM, then
time the whole task. See the [fixed sponge benchmark](sponge/README.md)
to isolate material cost.

## Optional TDS examples

With a sibling checkout of Tiny Differentiable Simulator, add the TDS path to
your CPU or CUDA configuration. Here the Newton example runs on CPU without
the default push at frame 90. Expect a pelvis height near 0.79 m at three seconds.

```sh
cmake -S . -B build-cuda -DB4_TDS_DIR="$PWD/../tiny-differentiable-simulator"
cmake --build build-cuda --target tds_g1_boxes tds_g1_newton -j
./build-cuda/examples/tds_g1_newton --headless --backend cpu --num-worlds 4 --frames 180 --push-at -1
```

## Unitree G1 and box towers

`tds_g1_boxes` starts 16 independent worlds. Each G1 stands under joint
position control, takes a ball hit from behind and extends its arms into a
stack of eight boxes. The default `--backend aba` uses the Bullet 4
articulated body solver. TDS parses the G1 URDF and loads the STL visuals
directly from `examples/assets/unitree_g1`. Keep those assets in place after building.

```sh
./build-cuda/examples/tds_g1_boxes --num-worlds 1 --fall
./build-cuda/examples/tds_g1_boxes --num-worlds 4 --no-ball --show-proxies
./build-cuda/examples/tds_g1_boxes --screenshot g1.png --screenshot-frame 162
./build-cuda/examples/tds_g1_boxes --headless --num-worlds 4096 --frames 300
```

`--fall` releases joint control after five seconds. `--feet-only` restricts
robot collisions to the eight foot spheres and requires the ABA backend.
The viewer runs at 60 Hz with six physics substeps per frame. Use
`--no-realtime` to remove the display rate limit. The headless benchmark
defaults to 360 frames and skips the first ten in its timing for longer runs.

Right-drag a robot link, box or ball. Left-drag looks around from the eye,
middle-drag pans, and the wheel zooms. Fly with **WASD** and **Q/E**.
Hold **Shift** to fly faster. In CUDA builds, **M** cycles through individual
GPUs. `--move-at 30:1,60:0` moves the whole simulation between GPUs.

### Optional `tds_bake` backend

To enable `--backend tds_bake`, initialize TDS's two pinned code generation
dependencies and rebuild. These commands work for an existing build too.

```sh
git -C ../tiny-differentiable-simulator submodule update --init third_party/CppAD third_party/CppADCodeGen
cmake -S . -B build-cuda -DB4_TDS_DIR="$PWD/../tiny-differentiable-simulator" -DB4_G1_TDS=ON
cmake --build build-cuda --target tds_g1_boxes -j16
./build-cuda/examples/tds_g1_boxes --backend tds_bake --num-worlds 1 --fall
```

CMake runs [tds_bake](tds_bake/) on [g1_external.json](tds_g1_boxes/g1_external.json)
and compiles the generated dynamics into the viewer. Keep
`g1_external/kernels.json` in the build directory. Bullet 4 still
solves contacts. With this backend, right-dragging works on the boxes and
balls only. The same build option works with `-DB4_CPU=ON`.

## Gear board

`sdf_gear_board [gears [behind [above]]]` defaults to `10 0 0`. The first
argument counts gears in one two-row train. The other two count extra boards
in depth and height. A gold idler connects each vertical pair. The violet
shafts connect depth layers. Right-drag a gear face around its peg to turn
the train. The title shows the selected gear while you drag. Only the
grabbed gear receives a point constraint. The others
turn through tooth contacts, with no motors.

```sh
./build-cuda/examples/sdf_gear_board 10 1 1
./build-cuda/examples/sdf_gear_board --viewer pathtracer
./build-cuda/examples/sdf_gear_board 10 1 1 --check
./build-cuda/examples/sdf_gear_board --collision convex --check
./build-cuda/examples/sdf_gear_board 40 20 30 --headless --steps 240
```

CMake extracts the original `examples/assets/sdf_dcd/gear.npz` into
`gear_asset/` in the build directory. Keep that directory in place when
running the executable. The native loader reads the mesh, voxel field,
contact seeds and inertia directly. The default `--collision sdf` uses
the voxel field. `--collision convex` uses a hub and two prisms per tooth.
The Python-only Newton viewer and collision backend and `--module-dir`
are unavailable in this build.

`--check` drags and releases the first gear, checks the linked gears and
axle drift, then repeats with contacts disabled. `--headless` measures idle
physics after 20 warmup frames. The defaults are four collision refreshes
per frame and two joint iterations. Use `--profile` for synchronized
timings or `--profile-gpu` for CUDA event timings. In the CUDA viewer,
`--device 1` selects GPU 1. Press **M** or pass `--move-at 30:1,60:0` to
move the whole scene between devices.

## Box pile

The default scene has 40 × 40 × 40 dynamic boxes on a static cube. Pass grid
dimensions in X, Y, Z order. The simulation advances by 1/60 s per frame by
default, independent of display refresh. Use `--help` to see the solver,
timing, display and capture options.

```sh
./build-cuda/examples/render_boxes 10 20 10 --vsync
./build-cuda/examples/render_boxes 10 10 10 --steps 120 --screenshot boxes.png
./build-cuda/examples/render_boxes 20 20 20 --orbit 15 --video boxes.mp4 --video-frames 300
./build-cuda/examples/render_boxes --headless --warmup 20 --steps 240
./build-cuda/examples/render_boxes 8 16 8 --headless --push-iterations 8 --relax-iterations 8 --nesterov
./build-cuda/examples/render_boxes 8 16 8 --pgs-classic --solver-iterations 8 --nesterov
```

`--nesterov` enables momentum on PGS contact impulses. It keeps the iteration
budget fixed. Manifold PGS needs at least three sweeps in one push or relax
phase. Classic PGS uses `--solver-iterations`. Compare runs with and without
the flag at the same simulated time using median frame time, pile height and
final RMS box speed.

## Viewer controls and capture

Left-drag to orbit, middle-drag to pan, and use the wheel or Ctrl+right-drag
to zoom. Right-drag a box to pull it with a point-to-point constraint.
Press Esc to close. `--viewer pathtracer` uses TinyPathTracer on the OpenGL
GPU. The first run can take about a minute to compile and cache its kernels.
Use `--pathtracer-scale 0.5` for half resolution. Video capture requires
`ffmpeg` with H.264 encoding on PATH and a new output filename.

For offscreen rendering on Linux with EGL, set `B4_VIEWER_EGL_DEVICE=0`
and use a frame limit or a screenshot. Set `B4_PATHTRACER_CUDA_DEVICE` if
the CUDA index of that GPU differs from the EGL index. `--headless`
benchmarks physics alone and never creates an OpenGL context.

To test right-dragging and camera controls through the window callbacks
without sending input to the desktop, configure with `-DB4_TEST_EGL_DEVICE=0`,
build `test_gear_mouse` and `test_g1_mouse`, then run
`ctest --test-dir build-examples -R mouse` in a standalone `cmake -S examples -B build-examples` build.

## Devices and synchronization

With the default CUDA build, the simulation stream writes positions and
orientations into the mapped OpenGL instance buffer. `--cpu-sync` uploads
them through host memory for comparison. The viewer also uses host uploads
when CUDA cannot register the OpenGL buffer.

```sh
./build-cuda/examples/render_boxes 60 60 60 --gpus all
./build-cuda/examples/render_boxes 30 30 30 --move-at 30:1,60:0+1,120:0
```

`--gpus 1` selects GPU 1. `--gpus 0,1` or `--gpus all` splits a pile along X.
Adjacent GPUs simulate overlapping bands and exchange the authoritative body
states after each physics step. The bands have fixed membership until a device
switch. The final stray count reports unshared bodies that moved near a cut.
The split solver can give different trajectories from a single GPU. Press
**M** to cycle between individual GPUs and all GPUs. Switching preserves
poses and velocities, rebuilds contact caches and releases any mouse grab.

CPU physics uses a separate build and uploads transforms through host memory.
It works without a CUDA toolkit. Switching between the CPU and CUDA engines
requires starting the corresponding executable.

```sh
cmake -S . -B build-cpu -DB4_TDS_DIR="$PWD/../tiny-differentiable-simulator" -DB4_CPU=ON
cmake --build build-cpu --target render_boxes sdf_gear_board tds_g1_boxes -j16
./build-cpu/examples/render_boxes 10 10 10
./build-cpu/examples/sdf_gear_board
./build-cpu/examples/tds_g1_boxes --num-worlds 1
```

## Coupled primal Newton contacts

Use `render_boxes --solver primal_newton` for two-body rigid contacts on CPU or CUDA. See the [solver guide](../src/bullet4/rigidbody/primal_newton.md) for settings, examples, tests and limits.
