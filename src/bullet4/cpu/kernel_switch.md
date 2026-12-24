# Per-kernel CPU/GPU switching

A debugging tool: the CUDA engine runs a world as usual, but chosen kernels run on the CPU - the CPU engine's build of
the same kernel, on the same memory - so a kernel can be compared, stepped through in a host debugger, or given
printf's and asserts, inside an otherwise unchanged GPU step. The choice is made at each launch, by kernel name, and
can change between steps.

```python
import metamorphysics as mmp
mmp.enable_kernel_switch()                          # before the worlds: their memory must be reachable from the CPU
world = mmp.World(max_bodies=16, device="cuda")
world.set_gravity([0, 0, -9.81])
world.add_body(1, [0, 0, 1], shape=world.register_sphere_shape(0.05))
world.finalize()
mmp.set_kernel_device("integrate*", "cpu")          # integrateVelocitiesKernel, integratePositionsKernel, ...
mmp.set_kernel_device("sap_kernels_cuda.cu:*", "cpu")   # every kernel the file launches
world.step(1 / 60)
for site in mmp.kernel_switch_report(): print(site)  # every launch site seen: where it ran, how often, and why
mmp.set_kernel_device("*", "cuda")                  # back to the GPU (the default for every kernel)
```

`kernel_devices()` lists the rules, `clear_kernel_devices()` forgets them, `kernel_switch_reset()` zeroes the report's
counts, `enable_kernel_switch(False)` turns the switch off (launches straight to the GPU again; memory already managed
stays so). From the environment, for an unchanged script:
`B4_CPU_KERNELS="integrate*,sap_kernels_cuda.cu:*" python examples/python/render_boxes.py --headless --steps 5` (enables the switch at import and sends
those kernels to the CPU); `B4_KERNEL_SWITCH=1` enables it with every kernel on the GPU.

Without the switch nothing changes: a launch is the `kernel<<<...>>>` it was, behind one branch on a global flag
(bit-identical results; the step's time unchanged, measured below).

## Design

### Where the CPU variants live: in the CPU engine, beside the CUDA module

Every kernel is already built for both devices: the CUDA module `metamorphysics` has the CUDA build, the CPU engine
`metamorphysics_cpu` (built beside it from the same sources, `cpu/README.md`) the host build. Rather than compile the
CPU variants into the CUDA module a second time, the CUDA module calls the CPU engine's.

Compiling them into one binary would put the CPU backend's stand-in `cuda_runtime.h` and the real one in the same
link: the same names for different things (`float4`, `dim3`, `threadIdx`, `atomicAdd`, `cudaMalloc` - C++ functions
in the stand-in, C functions in the runtime - and every inline helper of the shared headers, compiled once with nvcc's
host pass and once with the stand-in's definitions), an ODR violation the linker resolves by picking one copy of each
inline function at random - AVX2 code of the CPU build for the CUDA host code, or the other way round. Keeping them
apart would mean renaming every namespace and global helper of the CPU build. Two shared objects do that for free:
pybind11 modules are built with hidden symbols and loaded `RTLD_LOCAL`, so each keeps its own `float4`, its own
runtime, its own thread pool. The only thing that crosses is a small C table (`mmp_switch::CpuKernels`,
[shared/kernel_switch.h](../shared/kernel_switch.h)), which the CPU engine hands to the CUDA module as a capsule
(`metamorphysics_cpu._kernel_switch_cpu`) when the switch is enabled. Settings the kernels read from `__device__`
globals (`set_use_mpr_contact_point`) reach the CPU engine as they do for a CPU world: `World`'s `_engine` replays them.

### Which CPU kernel belongs to a launch: the launch site

`B4_LAUNCH(kernel, grid, block, shared, stream)(args...)` identifies its launch by the source: the file's base name,
the line and the kernel as spelled (`#kernel`), the same text in both builds - the key, a 64-bit hash of the three - and
the argument list's *signature*: for each argument (decayed) its size, alignment and kind (pointer, float, signed or
unsigned integer, enum, class) and, for a pointer, its pointee's kind and constness. The signature catches a launch
whose arguments differ between the builds (an `#ifdef B4_CPU` inside the argument list) and tells apart the
instantiations of a template launch site whose argument types differ (`fill<int>` and `fill<float>`). Instantiations
with the same argument types (`solvePassKernel<PassType>` launched from a function template over `PassType`) are told
apart by the function the launch is in: the launch's lambda is a local class of it, so its type's name (`typeid`)
names that function with its template arguments, which demangled reads the same in both builds once what each build
spells its own way is set aside - the lambda itself, nvcc's names for anonymous namespaces, the lambdas' numbers
([kernel_switch_context.h](../shared/kernel_switch_context.h)). Only a site with several candidates compares them.

In the CPU engine each launch site instantiation registers itself when the module loads: `B4_LAUNCH` there makes a
`CpuVariant<...>` whose static member's initializer records `{key, signature, cooperative, name, file, line, context,
run}`,
`run` unpacking the arguments from an array of pointers (as `cudaLaunchKernel` takes them) into the kernel's call. It
needs the kernel's closure without an instance (the closure of `[&] (auto&&... a) { kernel(a...); }`, which captures
nothing when `kernel` names a function): an empty closure type has one value, which `stateless<C>()` provides. A site
whose kernel is a variable (the SDF narrowphase picks `collideKernel<N>` from a table) captures it, and does not
register. Registration costs the CPU engine about 400 small records at import, nothing per launch.

Not every launch has a CPU variant it can be matched with, and those run on the GPU (the report says why):

* *ambiguous*: several CPU variants of one site with the same signature in the same function instantiation (a
  site in a header that several .cu files include, each registering it; none so far).
* *no CPU variant*: the site is not in the CPU engine (the neural clock's tensor-core kernels; a launch inside
  `#ifndef B4_CPU`), or captures its kernel.
* *signature differs*: the two builds pass different arguments.
* *device memory*: a pointer argument points to memory the CPU cannot reach (see below).

### The launch: one branch when off

In CUDA builds `B4_LAUNCH` becomes

```cpp
::mmp_switch::launch<false>(#kernel, __FILE__, __LINE__,
    [&](const ::mmp_switch::Config& c, auto&&... a) { kernel<<<c.grid, c.block, c.shared, c.stream>>>(a...); },
    grid, block, shared, stream)(args...)
```

whose call is `if (g_on && route(...)) return; gpu(config, args...)`: with the switch off (`g_on`, a hidden global, false)
exactly the launch it was, the configuration and arguments converted as `<<<>>>` converts them. `route` (out of line
and cold, in `.text.unlikely`; one per launch site) is the switch: it finds the site's record once (by key, signature
and the function the launch is in), and at each launch checks
the site's choice against the rules (`set_kernel_device`, patterns matched with `fnmatch` against the kernel's name and
against `file:name`; the last matching rule wins; re-evaluated when the rules change) and counts the launch.

### Memory both can reach: managed memory, while the switch is enabled

A kernel on the CPU dereferences the engine's device pointers, so memory the switch may hand to the CPU must be
managed (`cudaMallocManaged`): reachable from the host and the device, its pages moving to whichever touches them.
Plain device memory is faster on the GPU and cannot be reached from the CPU, so managed memory is used only while the
switch is enabled - which is why it must be enabled before the worlds are made (`enable_kernel_switch()`, or the
environment at import). The CUDA module is linked with `--wrap=cudaMalloc,--wrap=cudaMallocAsync,--wrap=cudaFreeAsync`:
every allocation of the engine, its bindings and its examples' kernels goes through
`__wrap_cudaMalloc` (kernel_switch_bindings.cpp), which allocates managed memory while the switch is enabled and is
`cudaMalloc` otherwise - without an edit at each of the dozen allocation sites, nor at the ones being added. Growable
buffers stop reserving virtual address space (`b4_CudaVmm::get` returns none: `cuMemMap`'d memory cannot be made
managed) and grow by reallocation, as with `B4_VMM=0`.

Memory from elsewhere stays device memory: worlds made before the switch was enabled, OpenGL buffers mapped for the
renderer, Warp arrays given to the engine. Before running a kernel on the CPU the switch asks the runtime where each
pointer argument points (`cudaPointerGetAttributes`); a kernel given device memory runs on the GPU instead (pointers
inside structs are not checked). Pinned host memory (the read-back counts) is reachable from both already.

The cost: a GPU kernel on managed memory runs at the speed of device memory once its pages are on the device; each
change of side moves the pages touched (page faults, then migration at PCIe speed), so a step with a kernel on the CPU
is slow in proportion to what that kernel touches. No prefetching is done: this is a tool for finding bugs, and the
migrations are on demand.

### Synchronization at a switched launch

The launch that goes to the CPU first waits for the device (`cudaDeviceSynchronize` on the current device: its inputs
may come from any stream), then runs every block on the CPU engine's threads (`mmp_cpu::run`, as a launch of the CPU
engine), and returns when they are done. Work issued after it - on any stream - starts after it, and finds its results
(managed pages written by the host move back on the device's first touch). Asynchronous host work in flight
(callbacks) is not waited for.

### Atomics and cooperative kernels on host data

While a kernel runs on the CPU the device is idle, so its atomics only race with each other: the CPU engine's host
atomics on the managed pages, as on a CPU world. No system-scope atomics between the CPU and the GPU are needed. A
cooperative kernel (`B4_LAUNCH_COOP`) runs as fibers, as in the CPU engine; CUB's block algorithms inside kernels are
the CPU engine's. CUB's device-wide algorithms (`cub::DeviceRadixSort`, `cub::DeviceScan`) are called from host code,
not through `B4_LAUNCH`, and stay on the GPU.

### CUDA graphs

A captured graph would replay the GPU launches it recorded, and a launch that waits for the device cannot be captured
at all. `B4_HAS_CUDA_GRAPHS` is false at run time while the switch is enabled (`!mmp_switch::g_on`; it was the
constant 1 in CUDA builds), so the step graph and the graph regions launch directly. The step is then a little slower
on the GPU - a launch per kernel - and its results the same.

### The CPU engine's own host stages

The about 150 `#ifdef B4_CPU` lines in the engine (about 64 branches) choose differently for the CPU where a CPU
does better: the contact solver's colour stages (`cpu/cpu_contact_solver.*`), serial batching, the hull-hull
narrowphase in one pass, the tree broadphase, contact recycling, the determinism sort's shortcut. With the switch
those stay as the CUDA build has them: the CUDA module runs its GPU host path, and each of that path's kernels can go
to the CPU on its own. Making a CPU stage a run-time choice of the CUDA engine is a separate step per stage (its host
code compiled into the CUDA module beside the GPU path, given managed memory, chosen by a switch like the kernels'),
and is not done: those stages exist for speed, and the switch is for checking kernels.

## Files

* [shared/launch.h](../shared/launch.h): `B4_LAUNCH` in both builds;
  [shared/kernel_switch.h](../shared/kernel_switch.h): the site key, the signature, the C table, the CPU
  engine's registration (`CpuVariant`) and the CUDA launch (`Launch`, `route`);
  [shared/kernel_switch_context.h](../shared/kernel_switch_context.h): the function a launch is in.
* [parallel/kernels/kernel_switch_cuda.cu](../parallel/kernels/kernel_switch_cuda.cu) (host
  code beside the kernels, so whatever links them links it) and its header
  [parallel/kernel_switch_cuda.h](../parallel/kernel_switch_cuda.h): the CUDA side - the
  sites' records, the rules, the launch on the CPU, the report.
* [cpu/cpu_runtime.cpp](cpu_runtime.cpp): the CPU engine's registry (`cpuKernels`).
* [kernel_switch_bindings.cpp](https://github.com/bulletphysics/metamorphysics/blob/main/bindings/kernel_switch_bindings.cpp): the Python API,
  the environment, the `cudaMalloc` wrappers; the module's CMakeLists.txt links them (`--wrap`) and links the CPU
  engine's library whole, so that every launch site registers - also those of kernels the CPU engine's own paths
  replace with host code (the prefix scan), which the CUDA engine launches.

## Historical results

These observations come from an earlier test harness. For the current build,
check the launch report above before comparing timings.

`test_kernel_switch.py`'s scenes (boxes on a plate as `render_boxes.py`'s: PGS manifold solver, SAP): a step launches
44 sites, and every one runs on the CPU when asked. Each kernel alone on the CPU, 60 steps of spinning boxes landing,
against the all-GPU run:

* bit for bit: 41 of the 44, among them the integration (`integrateVelocitiesKernel`, `integratePositionsKernel`),
  the AABB update, every SAP kernel (the shared-memory pair search as fibers), the prefix scan, the radix sort's
  block sort, the batching, the SAT and MPR kernels, the contact reduction, the determinism sort's keys and
  reordering, the solver's prepare, push, store and finalize passes;
* to rounding (up to 3e-5 m): `findClippingFacesKernelImpl`, `solvePassKernel<PASS_WARM_START>` and
  `solvePassKernel<PASS_RELAX>` - nvcc and the host compiler contract their multiply-adds differently.

A pile of 108 boxes with a chain of 8 soft-jointed links swinging into it (60 steps, LBVH or SAP; the GPU gives the
same result run after run): 68 sites with LBVH (51 with SAP), every one of them on the CPU when asked, the soft joints'
cells (`solveSoftJointCellsImpl<32>`, cooperative) among them. Alone on the CPU, 9 of them change the result: the
three above, the other SAT and clipping kernels (`findSeparatingAxisVertexFaceKernelImpl`,
`findSeparatingAxisEdgeEdgeKernelImpl`, `clipFacesAndFindContactsKernelImpl`), `prepareContactsKernel`,
`storeImpulsesKernel` and the joints' cells - by rounding, which the pile then grows to centimetres. (Bit-for-bit
agreement would take the same arithmetic on both: `--fmad=false` for nvcc and `-ffp-contract=off` for the host
compiler, as the DAT kernels are built, and the CPU's `rsqrtf`, `sinf`, ... rounding as CUDA's do.)

With the switch on and every kernel on the GPU the results are bit for bit those without it (managed memory, no step
graph). Every kernel on the CPU: about 40 ms a step for 108 boxes (the CPU kernels take a few; the rest is waiting for
the device and pages moving back and forth), within 1e-4 m of the GPU run after 90 steps; 0.3 s a step for the pile
with the chain.

When the switch is off, against main without it (11ba325; interleaved runs, two RTX 5090s, a quiet machine): the
results are the same bit for bit (boxes falling and piled, a pile with a jointed chain, SAP and LBVH, after 120 and
180 steps), and the times are the same - `render_boxes.py 64 64 64 --steps 300 --gpus 0 --no-vsync` (262k boxes,
windowed) 10.90 against 10.96 ms a frame (step and sync; 0.99), headless on GPU 1 14.04 against 14.04 (1.00);
`dominoes.py --headless --steps 3000` (5,120 dominoes, launch-bound) 0.68-0.69 ms a step both (1.00);
`cairn.py --headless --steps 600` 1.981 both (1.00). The launch is kernel<<<>>>'s code plus a compare and a branch on
a global; the switch's code is out of line, in `.text.unlikely`.

## What remains

* **Other scenes under the switch.** The CPU engine registered 422 launch site instantiations (every kernel of the
  engine and the module at the time: DVI, M-ABD - since removed -, articulations and robots, DAT, SDF, cloth, ...);
  the switch was run on the box scenes above (PGS, SAP and LBVH, joints). A sweep like `test_kernel_switch.py`'s -
  each kernel of a scene alone on the CPU, compared bit for bit with the GPU - over the examples' scenes would find
  the kernels whose CPU build differs (or fails), which is what the switch is for.
* **The CPU engine's host stages as run-time choices** (the ~64 `#ifdef B4_CPU` branches above): each would be
  compiled into the CUDA module beside the GPU path (they are host code over the same buffers, so with managed
  memory they can run there), chosen by a switch like the kernels' - a stage name (`cpu-contact-solver`,
  `cpu-batching`, `cpu-hull-narrowphase`, `cpu-prefix-scan`, `tree-broadphase`), set as the kernels are. Their
  helpers would need the CPU build's runtime (`mmp_cpu::runStages`, `parallelFor`): either the CUDA module links a
  second copy of the CPU runtime under another namespace, or - simpler, as the kernels do - the CPU engine exports
  each stage through the same table, the CUDA side passing its buffers' pointers. Not started.
* Kernels in a variable: the SDF narrowphase picks `collideKernel<lanes, cache>` from two tables of six; a launch per
  instantiation (as `findCompoundPairsKernelImpl` now does) would make it switchable.
* Kernels given memory the CPU cannot reach (a world made before the switch, OpenGL buffers, Warp arrays): they stay
  on the GPU, reported. Copying such a buffer to the host and back around a CPU launch would need the size of what
  the kernel touches, which a pointer does not give.
* CUB's device-wide sort and scan: host calls into CUB, not launches; the CPU engine's stand-ins could be offered
  the same way (`cub::DeviceRadixSort` on the CPU, behind a wrapper of the CUDA module's calls).
* Scenes split across GPUs (`device="all"`): each GPU's thread would wait for its own device before a CPU kernel and
  the CPU engine runs launches from two threads one after the other; not tested.
* Prefetching (`cudaMemPrefetchAsync`) around a CPU launch, to move the pages in bulk instead of on faults; and a
  per-kernel profile of the CPU side in `profile_report` (the CPU engine's own kernel profile covers the launches it
  ran while profiling is on there).
