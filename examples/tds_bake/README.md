# Native tds_bake

Generate batched dynamics kernels from a robot URDF or a TDS world JSON
file. The tool uses TinyDifferentiableSimulator's C++ world generator,
CppADCodeGen, kernel loader and batch runner. It builds without Python,
OpenGL, Metamorphysics or a CUDA compiler.

## Build

Use a sibling TDS checkout. Initialize the code generation dependencies,
then build the native CLI from the Bullet 4 root.

```sh
git -C ../tiny-differentiable-simulator submodule update --init third_party/CppAD third_party/CppADCodeGen
cmake -S . -B build-cpu -DB4_CPU=ON -DB4_TDS_DIR="$PWD/../tiny-differentiable-simulator" -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target tds_bake -j4
```

For the Python API see [Metamorphysics tds_bake](https://github.com/bulletphysics/metamorphysics/tree/main/bindings/tds/tds_bake).
The CLI can generate CUDA sources on a CPU build. Running them requires a suitable CUDA setup.

## Start with a URDF

```sh
./build-cpu/examples/tds_bake bake ../tiny-differentiable-simulator/data/laikago/laikago_toes_zup.urdf --backend serial
./build-cpu/examples/tds_bake bench ../tiny-differentiable-simulator/data/laikago/laikago_toes_zup.urdf --backend cuda --num-worlds 1 1024 4096
./build-cpu/examples/tds_bake example ../tiny-differentiable-simulator/data/piper/piper_description.urdf --fixed-base > piper.json
./build-cpu/examples/tds_bake info piper.json --json
```

A direct URDF input describes one floating robot at the origin with a
1/360 s timestep and external contacts. Use `--fixed-base` for an anchored
arm. The external solver generates `predict`, `articulation` and `advance`
kernels for coupling to a contact engine. In a standalone benchmark of
this mode the robot moves without contacts. Use `--solver tds` for TDS
contact dynamics.

## Experimental Nesterov momentum

Pass `--nesterov` with a standalone TDS world, or set `contact.nesterov` to
`true` in its JSON. This bake-time option is off by default. It works with
separate and fused kernels. The first two sweeps use ordinary PGS. Compare
the error at a smaller iteration budget before deciding whether it saves time.

```sh
./build-cpu/examples/tds_bake bench examples/tds_bake/box_ball.json --backend serial --nesterov
```

Python accepts `tds_bake.World(solver="tds", nesterov=True)`. For external
contacts set `world.set_pgs(nesterov=True)` on the MMP world instead.

## Describe a world

Use `example` to convert a URDF into editable JSON. Add the starting pose,
joint targets, gains, timing and other bodies there. The tool accepts the
TDS `tds_world` version 1 format. See [the G1 world](../tds_g1_boxes/g1_external.json)
for PD control and [box_ball.json](box_ball.json) for two primitive bodies
on a ground plane. URDF paths can be absolute or relative to the JSON file,
its `data/` subdirectory, the current directory, `TDS_DATA_PATH`, the
repository's `assets/` directory or TDS's `data/` directory.

```sh
./build-cpu/examples/tds_bake bake examples/tds_bake/box_ball.json --backend serial cuda --precision float double
./build-cpu/examples/tds_bake bench examples/tds_bake/box_ball.json --backend openmp --num-worlds 256 --frames 100
./build-cpu/examples/tds_bake bake examples/tds_g1_boxes/g1_external.json --sources-only --output build-cpu/g1
./build-cpu/examples/tds_bake info build-cpu/g1
```

## Outputs and reuse

* `bake` generates `kernels_cpu.cpp`, `kernels_cuda.cu`, `kernels.json`
  and `resolved.json`. By default it also compiles and loads CUDA float
  kernels with NVRTC. Use `--device N` to select a GPU. The serial and
  OpenMP backends use the C++ compiler selected by CMake. OpenMP needs
  compiler support at configure time.
* `--sources-only` skips compilation. The [G1 viewer](../tds_g1_boxes/)
  uses this mode in CMake and links the generated code into the executable.
* `info` displays the bodies and kernel sizes. `info --json` prints the
  machine-readable layout, including array dimensions, initial state,
  actuator order and link names.
* `bench` compiles any missing kernels, runs one warmup frame and measures
  the requested batches. An existing generated directory can be used as
  input to `info`, `bake` or `bench`.
* `list` shows the native cache in `~/.cache/tds_bake/native/`, or
  `$TDS_BAKE_CACHE/native/`. The cache key includes the world, URDF
  contents and `--max-segment-kb`. Use `--force` after changing the code
  generator. Use a separate `--output DIR` per world for explicit paths.
