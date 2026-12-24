# Bullet 4 environment variables

Bullet 4 reads every variable below at run time, so you can change one without a rebuild. Most are cached at first use.
The defaults (all variables unset) are the tested configuration: CI sets none of them, and the determinism hashes
in CI and the sample-browser results assume the defaults.

How to read the tables:

- **Values**: what the parser accepts, and in bold, what happens when the variable is unset. "0/1" means `atoi() != 0`.
  "presence" means any value turns it on, `0` included.
- **Backend**: `CPU` is the `-DB4_CPU=ON` build, `CUDA` is the default build, and `both` is both builds. CPU-only reads
  sit in `#ifdef B4_CPU`, in `cpu/`, or behind a CUDA feature that the CPU build compiles to a no-op (graphs, VMM).
- **Kind**: *kill switch* turns off a default-on feature, *experiment* opts into another path, *tuning* changes speed
  or memory but not the algorithm, and *debug-output* prints or dumps.
- **Read**: *once* means it is cached in a function-local `static` at first use, so `setenv()` after that does nothing.
  Set it before the process starts. *per call* means it is read again each time the code runs.
- **Site**: `file:line` of the `getenv`. Paths are relative to `src/bullet4/`. The files are:
  `narrowphase/`: convex_hull_contact_cuda.cpp; `narrowphase/kernels/`: sat_clip_hull_contacts_cuda.cu, sat_cuda.cu;
  `rigidbody/`: gpu_narrow_phase_cuda.cpp, gpu_rigid_body_pipeline_cuda.cpp, gpu_pgs_contact_solver_cuda.cpp,
  gpu_pgs_constraint_solver_cuda.cpp, gpu_dvi_solver_cuda.cpp, gpu_articulations_cuda.cpp, solver_cuda.cpp;
  `rigidbody/kernels/`: pgs_manifold_kernels_cuda.cu, dvi_solver_cuda.cu, primal_newton_cuda.cu,
  articulation_kernels_cuda.cu, batching_kernels_fast_cuda.cu, joint_solver_cuda.cu;
  `cpu/`: cpu_runtime.cpp, cpu_contact_solver.cpp; `parallel/`: cuda_array.h, async_counts_cuda.h.

## Collision: broadphase, midphase, narrowphase

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_SAT_CACHE | 0/1; **unset/empty: setSatCache (on)** | Hull-hull SAT tests last step's cached axis first | both | kill switch | once | convex_hull_contact_cuda.cpp:122 |
| B4_SAT_GAUSS_MAP | 0/1/2, **1** | Gauss-map edge pruning in hull SAT; 2 forces it on every hull | both | kill switch / experiment | once, when the first hull is added | gpu_narrow_phase_cuda.cpp:284 |
| B4_HULL_CONTACT | `gjk`, or anything else means SAT; **unset/empty: setHullContactMethod (SAT)** | Hull-hull: SAT+clipping, or GJK/EPA (the Jolt port's manifold) for every hull pair | both | experiment | once | convex_hull_contact_cuda.cpp:175 |
| B4_GJK_THREADS | int, clamped to ≥64, **4096** | Threads/workspaces (~25 KB each) of the GJK/EPA hull kernel | CUDA (CPU only with B4_CPU_HULL_KERNELS=1) | tuning | once | convex_hull_contact_cuda.cpp:774 |
| B4_CAPSULE_HULL | `box3d`\|`gjk`\|`spheres` or 0\|1\|2; **unset: setter (box3d)** | Capsule-vs-hull: Box3D's, Bullet's GJK/EPA (1 point), or 3 spheres | both | experiment | once | convex_hull_contact_cuda.cpp:278 |
| B4_ONE_SIDED_MESHES | 0/1; **unset: setOneSidedMeshes (off)** | No mesh-triangle contact for bodies behind the triangle | both | experiment | once | convex_hull_contact_cuda.cpp:275 |
| B4_CLIP_BOX3D | 0/1, **1** | 0: old hull clip, A's face is always the reference | CPU only (CUDA always uses Box3D's rule) | kill switch | once | sat_clip_hull_contacts_cuda.cu:232 |
| B4_COMPOUND_SAT_WARP | 0/1; **CPU 0, CUDA 1** | Compound child-pair SAT: a warp per pair, or a thread | both | tuning | once | sat_cuda.cu:2096 (CPU), :2098 (CUDA) |
| B4_CPU_HULL_KERNELS | 0/1, **0** | 1: hull pairs by the GPU SAT/clip kernels, with no SAT cache | CPU | experiment | once | convex_hull_contact_cuda.cpp:307 |
| B4_CONCAVE_HULL_CPU | 0/1, **1** | Hull-vs-mesh pairs in concaveHullContactsCpu (0: the kernels) | CPU | kill switch | once | convex_hull_contact_cuda.cpp:602 |
| B4_CPU_PRIMITIVES_FUSED | 0/1, **1** | Sphere/capsule/plane pairs done in the CPU hull pass (0: kernel) | CPU | kill switch | once | sat_clip_hull_contacts_cuda.cu:2737 |
| B4_CPU_CONCAVE_SPHERES_FUSED | 0/1, **1** | Sphere/capsule-vs-mesh pairs in the CPU concave pass (0: kernel) | CPU | kill switch | once | sat_clip_hull_contacts_cuda.cu:3561 |
| B4_CPU_SAT8 | 0/1, **1** | 8-wide SIMD SAT for hull-vs-mesh-triangle pairs (0: one axis) | CPU | kill switch | once | sat_clip_hull_contacts_cuda.cu:3562 |
| B4_ROBOT_PAIRS | 0/1, **1** | SAP tests only isolated robots' candidate pairs (0: full sweep) | both | kill switch | once | gpu_rigid_body_pipeline_cuda.cpp:1931 |
| B4_ACTIVE_BODIES | 0/1, **1** | LBVH broadphase/AABBs/solver skip non-moving bodies | both (LBVH only) | kill switch | once, applied in each pipeline ctor | gpu_rigid_body_pipeline_cuda.cpp:120 |

## Solver: contacts

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_ROBOT_BATCHING | 0/1, **0** | 1: robot-only contacts are still cell-sorted and batched | both | experiment | once | gpu_pgs_contact_solver_cuda.cpp:1057 |
| B4_COLOUR_CONTACTS | 0/1, **1** | Manifold model colours contacts as a graph (0: spatial cells, as on GPU) | CPU | kill switch | per call | gpu_pgs_contact_solver_cuda.cpp:1074 |
| B4_GPU_COLOUR_CONTACTS | 0/1, **0** | 1: GPU graph colouring (≤16 colours + serial overflow), not cells | CUDA | experiment | per call | gpu_pgs_contact_solver_cuda.cpp:1099 |
| B4_GPU_WARM_BY_BODIES | 0/1, **1** | Warm start applied per body at integration (0: 8-launch warm pass) | CUDA | kill switch | once | gpu_pgs_contact_solver_cuda.cpp:1848 |
| B4_COOP_SOLVER | 0/1, **0** | 1: all sub-steps in one cooperative grid.sync kernel (slower) | CUDA | experiment | once | pgs_manifold_kernels_cuda.cu:1999 |
| B4_CPU_SOLVER_KERNELS | 0/1, **0** | 1: runs the GPU solver kernels, not the cpu ContactSolver stages | CPU | experiment | once | gpu_pgs_contact_solver_cuda.cpp:1617 |
| B4_CPU_SCALAR_STAGES | 0/1, **1** | Settings without 8-lane support run as scalar stages (0: kernels) | CPU | kill switch | once | gpu_pgs_contact_solver_cuda.cpp:1624 |
| B4_CPU_SOLVER_SCALAR | 0/1, **0** | 1: stages solve one manifold at a time, with no SIMD and no islands | CPU | experiment | once | cpu_contact_solver.cpp:1129 |
| B4_CPU_ISLANDS | 0/1/2, **1** | Island-group solve: 0 never, 1 with >1 thread, 2 always | CPU | kill switch | once | cpu_contact_solver.cpp:1136 |
| B4_CPU_CELL_KERNELS | 0/1, **0** | 1: GPU cell-batching and soft-joint-cell kernels, not serial loops | CPU | experiment | once (each site) | batching_kernels_fast_cuda.cu:494, joint_solver_cuda.cu:1042 |
| B4_CPU_NATIVE_DETERMINISM_SORT | 0/1, **1** | Determinism sort of contacts on the host (0: radix-sort kernels) | CPU | kill switch | once | gpu_pgs_contact_solver_cuda.cpp:742 |
| B4_DETERMINISM_CUB | 0/1, **1** | Determinism sort by CUB 64-bit onesweep (0: 4-bit radix passes) | CUDA (CPU only when native sort is 0) | kill switch | once | gpu_pgs_contact_solver_cuda.cpp:791 |

## Solver: joints, DVI, articulations (robots)

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_SOFT_JOINT_COLOURS | 0/1, **1** | Soft joints solved by greedy graph colours (0: spatial cells) | both | kill switch | once | gpu_pgs_constraint_solver_cuda.cpp:231 |
| B4_SOFT_JOINT_ALL_COLOURS | 0/1, **1** | ≤128 joints: one 8-warp pass over active cells (0: off) | CUDA | kill switch | once | gpu_pgs_constraint_solver_cuda.cpp:122 |
| B4_DISABLE_FUSED_DVI | presence, **unset** | Set: no fused joint-only DVI solve kernel | both | kill switch | per call | gpu_dvi_solver_cuda.cpp:655 (graph key :543) |
| B4_DISABLE_SMALL_DVI_FUSION | presence, **unset** | Set: no fused small (≤64) factor+invert kernel in DVI | both | kill switch | per call | dvi_solver_cuda.cu:958 (keys gpu_dvi_solver_cuda.cpp:544,633) |
| B4_FUSED_PUSHES | 0 turns it off, **on** | 0: no fused (isolated) robot push iterations | CUDA (CPU forces 0) | kill switch | once | gpu_articulations_cuda.cpp:2376 |
| B4_FACTOR_ROWS | 0 turns it off, **on** | 0: fused pushes don't use factor-coordinate rows | CUDA (needs fused pushes) | kill switch | once | gpu_articulations_cuda.cpp:2377 |
| B4_FUSED_WARM_START | 0 turns it off, **on** | 0: robot warm start not fused into the first push pass | both | kill switch | once | gpu_articulations_cuda.cpp:2387 |
| B4_FACTORS_T | 0 turns it off, **on** | 0: no transposed factors/axes for external-engine robots | both | kill switch | once | gpu_articulations_cuda.cpp:1669 |
| B4_ARTICULATION_GLOBAL_ROWS | 0/1, **0** | 1: robot passes read rows from global memory, not registers | CUDA (CPU robot kernels/cells) | experiment (testing) | once (each site) | articulation_kernels_cuda.cu:4599,4639,4673,5143 |
| B4_ROBOT_HALF_WARPS | int; **unset: auto**; 0 never, >0 always | Two robots per warp in the robot solve passes | CUDA (CPU robot kernels) | tuning | once | articulation_kernels_cuda.cu:4645,4675 |
| B4_PREPARE_ROWS_WARP | 0/1; **CPU 0, CUDA 1** | Robot contact rows: a warp per side, or a thread per row (CPU: a loop) | both | tuning | once | articulation_kernels_cuda.cu:4756 (CPU), :4758 (CUDA) |
| B4_PREPARE_ROWS_EXTERNAL_WARP | 0 turns it off, **on** | 0: external robots' factors not staged in warp shared memory | both (warp rows path) | tuning | once | articulation_kernels_cuda.cu:4787 |
| B4_ASSEMBLE_WARPS | 0/1; **CPU 0, CUDA 1** | Robot manifold assembly: warps, or a thread per manifold | both | tuning | once | articulation_kernels_cuda.cu:4867 (CPU), :4869 (CUDA) |
| B4_COLOUR_BLOCKS | `1` = one block, any other value = many; **unset: many if >2048 robots** | Robot dynamic colouring: one block, or multi-block rounds | both | tuning | once | articulation_kernels_cuda.cu:4995 |

## CPU threading and CPU stage paths

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_CPU_THREADS | int >0; **physical cores** | Initial thread-pool size, caller thread included | CPU | tuning | once (pool start) | cpu_runtime.cpp:692 |
| B4_CPU_SMT | 0/1, **0** | 1: the default thread count uses all logical CPUs | CPU | tuning | each defaultThreads() call | cpu_runtime.cpp:569 |
| B4_CPU_SPIN_US | µs ≥0, **200** | Idle worker spin time before sleeping | CPU | tuning | once (pool start) | cpu_runtime.cpp:694 |
| B4_CPU_FIBER_STACK_KB | KB, clamped to ≥16, **256** | Fiber stack size for cooperative (barrier/warp) kernels | CPU | tuning | once | cpu_runtime.cpp:234 |
| B4_CPU_SAP_KERNELS | 1 kernels, 0 serial; **unset/empty: auto** | SAP sweep path; auto is serial up to 2048 AABBs | CPU | tuning | once (first use) | cpu_runtime.cpp:835 (getenv :828) |
| B4_CPU_MIDPHASE_KERNELS | 1 kernels, 0 serial; **unset/empty: auto** | Compound midphase path; auto is serial up to 4096 pairs | CPU | tuning | once (first use) | cpu_runtime.cpp:836 (getenv :828) |
| B4_CPU_ROBOT_KERNELS | 1 kernels; 0 or **unset: auto** | 1: robots on GPU warp kernels; auto means a robot per thread | CPU | tuning | once (first use) | cpu_runtime.cpp:837 (getenv :828) |

## CUDA graphs, counts and memory

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_STEP_GRAPH | 0/1, **1** | Captures the whole step as one CUDA graph | CUDA | kill switch | once | gpu_rigid_body_pipeline_cuda.cpp:823 |
| B4_DISABLE_SOLVER_GRAPHS | presence, **unset** | Set: no cached CUDA graphs for solver iteration loops | CUDA | kill switch | per call | gpu_pgs_contact_solver_cuda.cpp:479,1964,2008; gpu_pgs_constraint_solver_cuda.cpp:375; gpu_dvi_solver_cuda.cpp:659; primal_newton_cuda.cu:979 |
| B4_STEPS_IN_FLIGHT | int clamped 1..8, **2** | Steps queued on the device; capacities lag counts by this many | CUDA (CPU only when exact counts are off) | tuning | once | async_counts_cuda.h:84 |
| B4_EXACT_COUNTS | 0/1; **CPU 1, CUDA 0** | Sizes stages by this step's exact counts (waits) vs lagged capacities | both | kill switch (CPU) / debug (CUDA) | once | gpu_rigid_body_pipeline_cuda.cpp:708 (CPU), :710 (CUDA) |
| B4_VMM | 0 turns it off, **on if the driver supports it** | 0: no virtual-memory address ranges; buffers grow by realloc | CUDA | kill switch | once per device | cuda_array.h:310 |
| B4_GROW_IN_PLACE | 0 turns it off, **on** | 0: growing arrays reallocate, not map in place (needs VMM) | CUDA | kill switch | once | cuda_array.h:462 |

## Mass and center of mass

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_COM_OFFSET | 0/1; **unset/empty: setCenterOfMassOffsets (on)** | Bodies simulated at the shape COM (0: body origin is the COM) | both | kill switch | once (used at registration + step) | gpu_rigid_body_pipeline_cuda.cpp:189 |
| B4_INERTIA | `exact` (`auto`, `shape`) \| `aabb`; **unset: setInertiaModel (exact)** | Exact shape inertia, or a local-AABB box (spheres/capsules stay exact) | both | experiment | once (used at body registration) | gpu_rigid_body_pipeline_cuda.cpp:1329 |

## Debug and diagnostics

| Variable | Values (default) | What it changes | Backend | Kind | Read | Site |
|---|---|---|---|---|---|---|
| B4_SAT_CACHE_STATS | int n, **0 (off)** | Prints SAT-cache hit counts every n steps (syncs; skipped in capture) | CUDA | debug-output | once | convex_hull_contact_cuda.cpp:820 |
| B4_DEBUG_CCD | presence, **unset** | Prints each swept-CCD pre-pass hit | both | debug-output | once | gpu_rigid_body_pipeline_cuda.cpp:4707 |
| B4_LOG_ALLOCS | MB threshold, **unset (off)** | Logs allocations ≥N MB, with caller offsets, to stderr | both (VMM "map" lines CUDA only) | debug-output | once | cuda_array.h:205 |
| B4_STEP_GRAPH_DUMP | directory, **unset (off)** | Writes `<dir>/step_graph_<n>.txt` node dumps of captured steps | CUDA | debug-output | once | gpu_rigid_body_pipeline_cuda.cpp:973 |
| B4_STEP_GRAPH_DUMP_FROM | int, **20** | First step-capture index to dump | CUDA | debug-output | once | gpu_rigid_body_pipeline_cuda.cpp:974 |
| B4_STEP_GRAPH_DUMP_COUNT | int, **6** | Number of captures to dump | CUDA | debug-output | once | gpu_rigid_body_pipeline_cuda.cpp:975 |
| B4_FULL_SORT | presence, **unset** | Set: the contact cell radix sort uses all 32 key bits | both | experiment (debug) | per call | solver_cuda.cpp:218,220 |

## examples/ and test/

None of these are read by the library.

| Variable | Read by | Effect (default) |
|---|---|---|
| B4_VIEWER_EGL_DEVICE | examples/common/demo_viewer.h:109 | EGL device for headless viewers (unset: no EGL; throws if built without EGL) |
| B4_PATHTRACER_CUDA_DEVICE | examples/common/demo_viewer.h:124 | Path tracer's CUDA device (unset: the EGL device, else 0) |
| TDS_BAKE_CACHE | examples/tds_bake/tds_bake.cpp:131 | Bake cache dir + `/native` (unset: `$HOME/.cache/tds_bake/native`) |
| HOME | examples/tds_bake/tds_bake.cpp:132 | Base of the default bake cache (unset: the temp dir) |
| TDS_DATA_PATH | examples/tds_bake/tds_bake.cpp:139 | Extra search root for TDS data files |
| ASSEMBLENIST_DIR | examples/nist_nutbolt/export_nist_nutbolt.py:45 | assembly-nist checkout, if `--assemblenist` is not given |

- `examples/CMakeLists.txt:189` sets `B4_VIEWER_EGL_DEVICE=${B4_TEST_EGL_DEVICE}` for the ctests
  `sdf_gear_board_mouse` and `tds_g1_boxes_mouse`.
- No source under `test/` calls `getenv`. `test/gjk/CMakeLists.txt:63-64,164` reads `$ENV{HOME}` at configure time
  for the default `JOLT_DIR` and `BULLET_DIR`.
- These are **not** environment variables: `B4_CPU`, `B4_CROSS_PLATFORM_DETERMINISTIC`, `B4_CPU_DISABLE_SIMD` and
  `B4_CPU_ARCH` are CMake options; `B4_SAT_CACHE_SLOP` and `B4_CU_ONE_SIDED_SLOP` are `#define`s.

## Overlaps with setter APIs: which one wins

| Variable | Setter | Winner | Note |
|---|---|---|---|
| B4_SAT_CACHE | b4_GpuNarrowPhaseCUDA::setSatCache | env, if non-empty | getSatCache() reports the effective (env) value |
| B4_HULL_CONTACT | setHullContactMethod | env, if non-empty | Only the literal `gjk` selects GJK: `=1` or `=GJK` forces SAT |
| B4_CAPSULE_HULL | setCapsuleHullMode | env, if valid | getCapsuleHullMode() returns the setter's value, not the env's. An empty string forces box3d |
| B4_ONE_SIDED_MESHES | setOneSidedMeshes | env, if set | getOneSidedMeshes() ignores the env. An empty string forces two-sided |
| B4_COM_OFFSET | b4_GpuRigidBodyPipelineCUDA::setCenterOfMassOffsets | env, if non-empty | The getter reports the env. Decide before registering bodies |
| B4_INERTIA | setInertiaModel | env, if `exact`/`auto`/`shape`/`aabb` | getInertiaModel() returns the setter's value. Bad values warn and fall back to the setter |
| B4_EXACT_COUNTS | setExactCounts | CUDA: OR of env and setter. CPU: env only | On CPU, setExactCounts() has no effect. On CUDA, `=0` can't undo setExactCounts(true) |
| B4_STEP_GRAPH | setUseStepGraph | AND | Either one off disables step capture |
| B4_ACTIVE_BODIES | setTrackActiveBodies | setter | The env only gives the value at pipeline construction |
| B4_CPU_THREADS, B4_CPU_SPIN_US | mmp_cpu::setThreads / setSpinMicroseconds (`set_cpu_options`) | setter | The env gives initial values. setThreads(≤0) re-reads B4_CPU_SMT |
| B4_CPU_{SAP,MIDPHASE,ROBOT}_KERNELS | mmp_cpu::setPath (`set_cpu_options`) | setter | The env gives initial values |

## Risky defaults and gotchas

- **Presence-only flags fire on `0`.** `B4_DISABLE_SOLVER_GRAPHS=0`, `B4_DISABLE_FUSED_DVI=0`,
  `B4_DISABLE_SMALL_DVI_FUSION=0`, `B4_FULL_SORT=0` and `B4_DEBUG_CCD=0` all turn their flag *on*. Unset them instead.
- **`B4_LOG_ALLOCS=0` logs every allocation**, because the threshold becomes 0 MB.
- **One name, two defaults.** `B4_EXACT_COUNTS` is on for CPU and off for CUDA. `B4_COMPOUND_SAT_WARP`,
  `B4_PREPARE_ROWS_WARP` and `B4_ASSEMBLE_WARPS` are 0 on CPU and 1 on CUDA. Setting any of them forces both backends
  the same way, which is not the tested configuration for one of the two.
- **`B4_EXACT_COUNTS` is off by default on CUDA.** Capacities follow counts from earlier steps, so when many contacts
  appear at once, pairs beyond the lagging capacity are dropped for a step (see gpu_rigid_body_pipeline_cuda.h:99).
  Hosts that read back every step should call setExactCounts(true).
- **`B4_CLIP_BOX3D=0` changes contacts on CPU only.** CUDA always uses Box3D's rule, so the two backends diverge.
- **`B4_STEPS_IN_FLIGHT` sets the capacity lag.** CUDA results are deterministic for a given value. Changing the value
  can change which steps overflow.
- **`B4_GJK_THREADS` has a memory cost.** The default is 4096 workspaces of ~25 KB, about 100 MB of GPU memory, allocated once
  any GJK hull pair exists. Values below 64 are clamped to 64.
- **`B4_SAT_GAUSS_MAP` takes effect when hulls are registered.** Hulls added before it is read keep their edge records,
  and changing it mid-process does nothing.
- **`B4_COLOUR_BLOCKS=0` means many blocks.** Only the literal `1` selects the single-block colouring.
- **Most variables are read once.** Variables marked *once* are cached in a `static` at first use, often inside a
  template or kernel wrapper. Tests that `setenv()` between cases do not switch paths.
- **CPU and CUDA builds compile different reads.** The reads inside `#ifdef B4_CPU` do not exist in CUDA builds at
  all, and the CPU build compiles the CUDA-only graph and VMM paths to no-ops. Setting a variable for the other
  backend does nothing.
