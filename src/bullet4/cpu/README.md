# Bullet 4 on the CPU

The CPU backend runs shared physics kernels using a multithreaded host runtime.
It also provides native CPU paths for common operations such as contact solving.
A CPU build requires no CUDA driver, toolkit or GPU.

```bash
cmake -S . -B build-cpu -DB4_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target headless_boxes -j
./build-cpu/examples/headless_boxes
```

See the [native guide](../../../docs/bullet4quickstart.md) and
[runtime switches](../../../docs/env_vars.md). For CPU training and inference
use [native PPO](../../../extras/mmp_ppo/README.md).

## Use the engine from Python

Install [Metamorphysics](https://github.com/bulletphysics/metamorphysics/blob/main/docs/quickstart.md#3-check-the-installation)
and create `mmp.World(device="cpu")`. A CUDA build includes a second CPU
engine by default (`MMP_BUILD_CPU_ENGINE`). A CPU-only installation exposes
the same import through a shim.

[The frontend](https://github.com/bulletphysics/metamorphysics/blob/main/bindings/world_frontend.py)
selects the native engine. For supported scenes, `world.to("cpu")` rebuilds
the world and transfers state. Reacquire pointers and recreate device-specific
objects after a move. `movable=False` disables this facility. A
[split world](https://github.com/bulletphysics/metamorphysics/blob/main/bindings/world_split.py)
partitions a scene across multiple GPUs. The CPU is a single device.

## Threads, and serial or parallel stages

The CPU worlds of a process share one pool of threads; `set_cpu_options` sets it and how a step uses it, from either
module (it goes to the CPU engine), between steps:

```python
mmp.set_cpu_options(threads=1)                    # one thread: e.g. many processes of one robot each
mmp.set_cpu_options(threads=0, spin_us=200)       # the hardware's threads, the default spin
mmp.set_cpu_options(broadphase="kernels")         # 'auto' (the default), 'serial' or 'kernels'; also midphase, robots
print(mmp.cpu_options())                          # {'threads': 64, 'spin_us': 200, 'broadphase': 'kernels', ...}
```

* `threads` counts the caller. Zero restores the hardware default.
* `spin_us` sets how long an idle thread spins for the next launch before it sleeps (default 200).
* `broadphase`, `midphase`, `robots`: a stage's serial path, by the calling thread with no barriers or pool (the
  fastest for one robot or a small scene), or its kernels on all the threads (for thousands of bodies). `auto`
  chooses by the scene: the SAP sweep serially up to 2048 AABBs, the compound midphase up to 4096 pairs, and on
  one thread always. For robots, `auto` is a robot to a thread (on all the threads from four robots, their colours'
  solve from eight), `serial` every robot by the calling thread, `kernels` the GPU's warp kernels.

Historical measurements of `render_boxes.py --cpu` on a Threadripper 9970X, ms per frame (1/60 s, 4 solver sub-steps), the defaults:

| boxes | 32 threads | 1 thread |
|---|---|---|
| 1,000 | 1.20 | 1.59 |
| 4,096 | 2.43 | 8.24 |
| 64,000 | 70 | 329 |

One A2 on the ViSiR parkour course (parkour.py, TGS 4 x 4 sub-steps): 0.124 ms a 20 ms control step, on one thread
or 32 (MuJoCo C 3.14: 0.174 ms).

See [the runtime switches](../../../docs/env_vars.md) for thread defaults, spin time and stage selection.

## How one source runs on both

* **Kernels stay in their .cu files.** With `B4_CPU=ON` every `.cu` is compiled as C++ (`B4_CPU_CU_SOURCE` marks it
  as a file with kernels, as nvcc's `__CUDACC__` would), against `cpu/include`, which stands in for the CUDA headers:
  `cuda_runtime.h` (qualifiers, vector types, `threadIdx` & co., atomics on host atomics, warp collectives, intrinsics,
  and the runtime API on host memory), `cuda.h`, `cuda_pipeline.h`, `cooperative_groups.h`, `cuda/atomic`, and the
  parts of CUB used.
* **Launches** are `B4_LAUNCH(kernel, grid, block[, shared[, stream]])(args...)`
  ([shared/launch.h](../shared/launch.h)): exactly `kernel<<<...>>>(args...)` in CUDA builds; a call of the
  launcher in `cpu_runtime.cpp` on the CPU. `B4_LAUNCH_COOP` marks a kernel whose threads wait for each other.
* **Blocks run in parallel** on a pool of threads (`set_cpu_options(threads=...)`, default: the hardware's), one block
  per thread at a time. Workers spin briefly between launches (`spin_us`, default 200), then sleep. A launch is done when
  its blocks are, whoever ran them, so a worker that wakes late (or that other programs on the machine deschedule)
  does not hold it up: blocks are claimed from one atomic word holding the launch's generation, block count and next
  block.
* **A block's threads** run one after another (`B4_LAUNCH`). For `B4_LAUNCH_COOP` they run on fibers (a few
  instructions to switch on x86-64, ucontext elsewhere; `B4_CPU_FIBER_STACK_KB`, default 256) that switch where CUDA
  synchronizes - `__syncthreads()`, `__syncwarp()`, shuffles, ballots, cooperative-groups tiles - with CUDA's meaning:
  a warp collective completes when every lane of its mask has arrived, a barrier when every thread of the block has
  (exited threads count as arrived). A fiber runs threads until one waits, so a block whose threads never wait costs
  no switching. A barrier reached in an `B4_LAUNCH` kernel stops the program with a message saying so.
* **`__shared__`** variables are per OS thread (`static thread_local`); dynamic shared memory is
  `B4_DYNAMIC_SHARED(type, name)`.
* **Streams and events** complete as work is issued; **CUDA graphs** are not captured (`B4_HAS_CUDA_GRAPHS` is 0);
  **CUB's** device sort and scan are host code (stable, as CUB's).

## Single kernels of a CUDA world on the CPU

The CUDA engine can run chosen kernels of a world on the CPU - this engine's build of them, on managed memory - for
debugging: `metamorphysics.enable_kernel_switch()`, then `set_kernel_device("integrateTransformsKernelImpl", "cpu")`,
or `B4_CPU_KERNELS="pattern,..."` in the environment. Each launch site of this engine registers its CPU variant when
the module loads, and the CUDA module runs a launch's through it. How, and what cannot switch: [kernel_switch.md](kernel_switch.md).

## Where the CPU backend chooses differently

The kernels are the same; where a block whose threads wait for each other, or a pass over memory a GPU hides, is
expensive on a CPU, the CPU backend does as Box3D does (Erin Catto's, https://github.com/erincatto/box3d, is the model):

* **The contact solver** ([cpu_contact_solver.h](cpu_contact_solver.h)): the manifolds in colours instead of the
  spatial cells, as Box3D's constraint graph - no two manifolds of a colour share a dynamic body. A manifold of two
  dynamic bodies takes the first of 20 colours that has neither, one against a static body the last of 22 (counting
  down) that lacks its body, the rest the overflow, solved in order - every step, over the determinism-sorted
  manifolds, so the colours are the same every run (`colourContacts` in
  [gpu_pgs_contact_solver_cuda.cpp](../rigidbody/gpu_pgs_contact_solver_cuda.cpp)). The step - the bodies prepared,
  the manifolds prepared, per sub-step the velocities, warm start, push and relax over the colours and the
  positions, the impulses stored, the bodies finalized - is Box3D's solver stages: one parallel region
  (`mmp_cpu::runStages`), each thread starting at its share of a stage's blocks, so a colour's manifolds stay with
  the thread that prepared them. A colour is solved eight manifolds at a time, one per AVX2 lane, from constraints
  laid out so (`solveManifold`'s math, lane by lane); the overflow by `solveManifold` itself. The results do not
  depend on the number of threads. `B4_CPU_SOLVER_KERNELS=1` runs the kernels instead (a launch per colour and
  pass, a thread per manifold), as robots, the split push and joints of other solvers (DVI) always do;
  `B4_COLOUR_CONTACTS=0` solves by cells, as on a GPU. `B4_CPU_SOLVER_SCALAR=1` keeps the stages but solves every
  manifold with `solveManifold`, so the results are the kernels' bit for bit - checked with and without joints -
  where the eight-wide arithmetic rounds otherwise.
* **Soft joints** (the default PGS joints, and the dissipation group of DVI joints) are stages of the same region,
  interleaved with the contact passes as the kernels interleave them: per sub-step a warm start, the biased solves
  between the pushes, the unbiased ones after the relax passes, each a copy of the bodies for the joints, the joint
  batches' cells colour by colour, and the velocities copied back; with joints the normal impulses' sums are taken
  once per sub-step, as the kernels do. The pipeline describes its prepared batches (`cpu_joints.h`,
  `setCpuJoints`); a single grab joint copies only its two bodies. `ragdolls.py --check` (6,144 bodies, 5,120
  hinges): 12.7 ms a frame on 8 threads, 10.7 on 12, against 30 with the kernels (GPU: 3.8); about half of the
  single-threaded time is the joints' own math (`solveSoftJoint`). `constraints.py --check`: 2.2 s instead of 13.
* **Batching and the joints' cells**, a cell to a thread instead of a block of fibers that switch at every barrier
  (`createBatchesSerialImpl` in [batching_kernels_fast_cuda.cu](../rigidbody/kernels/batching_kernels_fast_cuda.cu),
  `solveSoftJointCellsSerialImpl` in [soft_joint_solver_cuda.cuh](../rigidbody/kernels/soft_joint_solver_cuda.cuh)):
  the same batches - each the greedy maximal set in descending index, as the kernel's sub-rounds find it - and a
  cell's joints solved batch after batch, so the results are the GPU kernels' bit for bit (`ragdolls.py` with the
  kernels' sub-steps: 30 instead of 420 ms a frame on 8 threads). `B4_CPU_CELL_KERNELS=1` runs the kernels. The
  prefix scan over the cells' counts (`prefix_scan_cuda`) is one pass, about 1 ms a step less in any scene with
  joints.
* **The narrowphase of two hulls** (`hullHullContactsCpu` in
  [sat_clip_hull_contacts_cuda.h](../narrowphase/kernels/sat_clip_hull_contacts_cuda.h)): a pair's separating
  axis tests, clipping and reduction to four points in one go, on its vertices transformed once and projected eight
  at a time, instead of the GPU's seven passes over all pairs; MPR's point only where those find none (where the GPU
  keeps it); the manifolds written in the pairs' order, so the determinism sort finds them in order. The axes,
  depths, clipping and reduction are the GPU's, but for one fix: a face of the second hull that separates the pair
  separates it (the GPU's `findSeparatingAxisVertexFaceKernel` leaves such a pair to the edge test, `hasSeparatingAxis`
  4). `B4_CPU_HULL_KERNELS=1` runs the GPU's kernels.
* **Contact recycling before the narrowphase**, as in Box3D's collide step: the solver reuses a manifold while its pair
  has barely moved since it was built (`recycles` in
  [pgs_manifold_kernels_cuda.cu](../rigidbody/kernels/pgs_manifold_kernels_cuda.cu)), and on the CPU the narrowphase
  asks that test first ([cpu_recycle.h](cpu_recycle.h)), so a resting pile skips most separating axis tests. A
  recycled pair's contact is the manifold the solver reuses (its anchors carried by the bodies, its separations
  updated), so it is recycled whether or not this step's narrowphase would have found it touching - on the GPU only
  if it did.
* **The broadphase** is SAP, as on a GPU (`broadphase="lbvh"` runs on the CPU too); SAP uses
  `computePairsKernelOriginalImpl` (each thread its own sweep) instead of the shared-memory tile kernel.
* **The determinism sort** leaves contacts that are in its order already as they are (the hull narrowphase says when
  they are).
* The build targets AVX2 and FMA (`B4_CPU_ARCH`, default `x86-64-v3`; `native`, or empty for the compiler's
  default), `__forceinline__` forces inlining, and `fminf`/`fmaxf` are inline for the kernels.
* `render_boxes.py --batching` defaults to `serial` (a thread per cell) instead of `parallel`.
* Rendering has no CUDA/OpenGL interop: the world's sync kernels (`sync_transforms_to_vbo`, the linked transforms,
  the robot visuals) write host arrays laid out as pytinyopengl3's instance buffer, and the instances they wrote go
  into the renderer and up to OpenGL. The windowed examples draw through
  [viewer_sync.py](https://github.com/bulletphysics/metamorphysics/blob/main/examples/python/common/viewer_sync.py), which picks that path or the interop
  from the device the world is on in each frame, so a world moved to the CPU while the window is open (M, or
  `--move-at 30:cpu`) still draws. `render_boxes.py --cpu-sync` reads every body back instead, for comparison.

## Profiling

`--profile` (`metamorphysics.profile_start`) gives the zone hierarchy as on a GPU - every kernel runs as it is
launched, so a zone's time is its kernels' own - and, on the CPU, a table of every kernel: time per frame, launches,
blocks per launch, threads per block, cooperative or not. `metamorphysics.cpu_kernel_profile()` returns the same.

## Historical measurements

The following measurements predate the repository split and several CPU
optimizations. Use the current samples to measure your own scene. The
[historical kernel inventory](kernels.md) uses the earlier source names.

Solved by cells (`B4_COLOUR_CONTACTS=0`), `render_boxes.py`'s scene matches the GPU to float rounding: 512 boxes
over 60 steps differ by at most 5e-5 in position; in an 8000-box pile the difference grows as the pile's own
sensitivity does (a 1e-6 perturbation of the GPU run grows more). Coloured, the solver takes the manifolds in another
order, a valid Gauss-Seidel order of its own. Use `B4_CROSS_PLATFORM_DETERMINISTIC=ON` for the deterministic CPU configuration. Picking (raycast,
point-to-point drag, release) works the same.

These historical headless runs used a 12-core Ryzen 9 3900X with 12 threads
and an earlier dynamic AABB tree. The table gives mean milliseconds per
step over 240 steps after 20 warm-up steps. Today's CPU builds support
a dynamic BVH as well as SAP. Measure the selected broadphase explicitly.

| boxes | GPU (RTX 5090) | CPU backend |
|---|---|---|
| 1000 | ~1 | 1.2 |
| 8000 | 2.6 | 5.2-5.5 |
| 32768 | | 30.3-31.2 |
| 64000 | 4 | 92 |

(Before the CPU backend's own paths: 9.4, 25, 97 and 225 ms.) Single-threaded the CPU backend took 49 ms at 8000
boxes; at 1000 boxes the stages' handovers (about 130 a step) cost more than the work.
