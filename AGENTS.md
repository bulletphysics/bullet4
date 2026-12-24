# Bullet 4 — Agent & Contributor Guidelines

Start with the [C++ and CUDA guide](docs/bullet4quickstart.md) and [sample catalog](examples/README.md).
Native RL exporters, trainers and inference libraries live in [examples/cpp_rl](examples/cpp_rl/README.md).

Bullet 4's physics core is in `src/bullet4/`. Keep its zero-STL, no-exceptions rules scoped to the core.
The separate [native PPO library](extras/mmp_ppo/README.md) trains and runs policies on CUDA and CPU.
Its CUDA build can use CUTLASS. The Example Browser, OpenGL and TinyPathTracer are in `examples/`.
Python bindings, the PPO wrapper and curriculum helpers live in the sibling Metamorphysics repository.

Claude Code reads this file through `CLAUDE.md` (`@AGENTS.md`). Longer explanations: `docs/agent_gotchas.md`.
Every runtime switch (`B4_*` environment variables): `docs/env_vars.md`.

## Zero-STL Core Primitives (Use These, Not STL)

| Instead of STL | Use Bullet 4 primitive | Header |
|---|---|---|
| `std::vector<T>` | `b4_Array<T>` (`size`, `empty`, `data`, `begin`/`end`, `back`, `reserve`, `resize`, `resizeNoInit`, `push_back`) | `bullet4/common/array.h` |
| `T* + size_t` / `std::span` | `b4_Span<T>` (non-owning, host + `__device__`) | `bullet4/common/span.h` |
| `std::unordered_map` / `std::map` | `b4_HashMap<K, V>` (flat, deterministic insertion-order iteration) | `bullet4/common/hash_map.h` |
| `std::string` | `b4_String` (backed by `b4_Array<char>`, zero-alloc empty, `format`) | `bullet4/common/string.h` |
| per-step `malloc` / temp `vector` | `b4_TempAllocator` + `b4_TempScope` (O(1) arena bump allocator) | `bullet4/common/temp_allocator.h` |
| `std::sort` / `std::stable_sort` | `b4_Sort` / `b4_StableSort` (cross-platform deterministic) | `bullet4/common/sort.h` |
| `throw std::...` | `b4_Status` + `b4_ReportError` / `b4_GetLastErrorStatus` | `bullet4/common/status.h` |
| `std::unique_ptr` / `std::shared_ptr` | **Forbidden.** Flat arrays, handles, or explicit owner `delete` | — |
| `dynamic_cast` / `typeid` | **Forbidden (`-fno-rtti`).** Virtual kind enum + `static_cast` | — |

## Core Engineering Principles

1. **Explicit memory control (no hidden allocations):** Never allocate on the heap inside `stepSimulation()` or CUDA-graph-captured paths; route host allocations through `b4_AlignedAlloc` / `b4_Array` / `b4_TempAllocator` and device allocations through `b4_CudaArray`.
2. **Zero smart pointers, zero RTTI (`-fno-rtti`), zero exceptions (`-fno-exceptions`), zero STL containers:** Enforced globally across 100% of `src/bullet4/` by `python3 src/lint_core.py` and default CMake flags.
3. **Cross-platform & cross-compiler determinism (`-DB4_CROSS_PLATFORM_DETERMINISTIC=ON`):** Keep CPU math strictly IEEE-754 (`-ffp-contract=off` / `/fp:precise`, no approximate `rcp`/`rsqrt`, `bullet4/common/deterministic_math.h`, `b4_FpControlGuard`, portable `bullet4/cpu/simd8.h`).
4. **Hybrid Google3 code style:** `snake_case` filenames under `src/bullet4/<module>/`, `b4_*` symbols, `B4_*` macros, `.clang-format` (`BasedOnStyle: Google`, `ColumnLimit: 120`, `SortIncludes: false`; format only touched lines).
5. **Removed on purpose — do not reintroduce:** MPR, M-ABD, the unit-sphere SAT fallback
   (`findSeparatingAxisUnitSphereKernel`), and `B4_INERTIA_BULLET`.

## Build, Lint & Verify

```bash
python3 src/lint_core.py

# CPU build (cross-platform deterministic, -fno-rtti)
cmake -S . -B build-cpu -G Ninja -DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure

# CUDA build
cmake -S . -B build-cuda -G Ninja -DB4_CPU=OFF
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

Build traps:
- One source tree builds both backends. Build and test **both** before calling a change done.
- `src/bullet4/CMakeLists.txt` GLOBs sources. After anyone adds or removes a `.cu`/`.cpp`, re-run `cmake` in **every**
  build dir that compiles this tree, including the sample plugins. Otherwise you get stale objects, or a `dlopen`
  failure on an undefined symbol.
- "CMAKE_C_COMPILER not set" from a fresh `cmake -G Ninja` usually means `ninja` is not on `PATH`. It lives in the
  conda env (`bullet4_mmp_release`). Activate the env or pass `-DCMAKE_MAKE_PROGRAM=`.
- The GJK/EPA headers (`narrowphase/gjk/*`) are Bullet's own GJK/EPA, which is the base, plus ports of Jolt and
  MuJoCo Warp; `gjk_common.h` explains the lineage. They match their originals only without fused multiply-adds, so
  the kernels that include them (`convex_distance*`, `mesh_query_cuda.cu`, `support_contacts_cuda.cu`) are compiled
  with `--fmad=false` (CUDA) and `-ffp-contract=off` (CPU). Add any new kernel of that kind to those lists in
  `src/bullet4/CMakeLists.txt`.
- The standalone Jolt comparison in `test/gjk` needs `../JoltPhysics`. The main CTest suite includes the
  dependency-free `test_gjk_within`, broadphase, narrowphase, solver and determinism tests.
- The built-in viewers work without TDS. Set `-DB4_TDS_DIR=/path/to/tiny-differentiable-simulator` for G1 examples.
- With `BULLET4_BUILD_PPO=ON`, run `ctest --test-dir build-cpu -R ppo_convergence --output-on-failure`
  and the corresponding CUDA test. CartPole in the Example Browser exercises policy playback and live training.
- CI (`.github/workflows/ci.yml`) hard-codes 4 FNV determinism hashes. A change to a default solver or contact path
  changes them. Update them once two compilers agree, and say so in the change description.

## API conventions that bite (rigidbody/, narrowphase/)

- **Center-of-mass offsets are ON by default** (`b4_GpuRigidBodyPipelineCUDA::setCenterOfMassOffsets`).
  - Public poses, joint pivots and `setBodyMassProperties(center)` use the body frame; internal state is at the COM.
  - Code that reads or writes raw body buffers must call `setCenterOfMassOffsets(false)`. The samples backend, the
    Jolt/PEEL bridges and the Metamorphysics `World` all do.
  - `B4_COM_OFFSET=0/1` overrides the setter. It is read once per process.
  - A new offset is applied at the next `stepSimulation`/`computeAabbs` or by `applyCenterOfMassOffsets()`. Robot link
    proxies stay centered.
- **Inertia:** the default is `B4_INERTIA_EXACT` (`AUTO`/`SHAPE` are aliases); the only other mode is `B4_INERTIA_AABB`.
  Exact mass properties are in `geometry/mass_properties.{h,cpp}`. A frontend with its own inertia must overwrite it
  after registering the body. Inversion needs a scale-relative singularity test: a 19 g body has det(I) ≈ 1e-12.
- **Upload/readback asymmetry:** `writeAllBodiesToGpu` uploads every body and every inertia, while
  `readbackAllBodiesToCpu` copies only the bodies. To change one body, use `setBodyPose` / `setBodyVelocity`. Before the
  first upload the device arrays are empty, so check `getNumBodiesGpu()` first.
- **Contacts (`b4_Contact4`, `getContactsCPU`):** `m_worldNormalOnB` points **from B to A**, the points are on B, and
  `.w` is the separation (Box3D's manifold normal is A→B). `clippingFaces[i].y` carries flag bits
  (`B4_CLIP_HULL_REFERENCE`, `B4_CLIP_EDGE_CANDIDATE`): mask them off before using it as a face index.
- **Shapes:**
  - The native capsule lies along local **+Z**.
  - Support shapes (`narrowphase/gjk/convex_support.h`, ported from Jolt) use **+Y** for capsules, tapered capsules
    and cylinders.
  - Materials are one friction/restitution per body, multiplied per pair, so store sqrt(mu). There are no per-shape or
    per-triangle materials.
- **Hull limits:** `b4_Config` sizes the narrowphase (`m_maxConvexShapes`, `m_maxFacesPerShape` = 12 by default,
  vertices, unique edges). A hull over a limit fails to register **silently** with -1, so size the config from the
  input, as `query/shape_pair_query_cuda.cpp` does.
- **Hull data:** `b4_ConvexPolyhedronData::m_extents` is never set outside `TEST_INTERNAL_OBJECTS`, so don't scale
  epsilons by it (you get inf). Use the local AABB or the vertex width. `b4_ConvexUtility` merges near-coplanar faces
  (dot > 0.999), so its faces are not exactly planar. For volume, inertia or exact planes use
  `b4_ConvexHullComputer`.
- **Support shapes for GJK/EPA contacts** (`setCollidableSupportShape`):
  - Call it right after `registerConvexHullShape`, before any body or compound uses that collidable: it enlarges
    the collidable's AABB.
  - `convexRadius` must be at most min(r, h).
  - It applies only to hull/box pairs; every other pair uses the tessellated hull.
  - Pick the method with `setHullContactMethod` / `B4_HULL_CONTACT=sat|gjk`.
- **Joints** (zero angle and target conventions):
  - Hinge, spherical and D6 angles are measured from `m_relTargetAB` (body-relative `qA^-1 * qB`).
  - `set*Limits` / `*Spring` re-capture that reference from the current pose, so call `setMotorTarget(uid, nullptr,
    relT)` after them. Use relT = frameA.q * conj(frameB.q) for Jolt/Box3D frames, and pick the hemisphere of
    qA^-1 qB.
  - `createFixedConstraint` takes the **world-frame** `qA * qB^-1` at the pose to freeze.
  - A D6 `setMotorTarget` takes `frame0 * frame1^-1` (PhysX's rest pose).
  - `createWheelConstraint` enables the limit whenever lower <= upper and the spring whenever hertz > 0. Its suspension
    axis is A's Y and its spin axis is Z (Box3D uses X and Z).
  - Soft joints are rebuilt whenever any joint is added or removed, and gear/rack drift references restart then.
  - A soft joint is **silently ignored** if either body is a Featherstone robot link. Build that joint into the robot.
- **Robots (Featherstone ABA):**
  - The limits are `kMaxBodies` 288 (a ball joint counts as 3), `kMaxDofs` 512 and `kMaxChain` 32 (deeper chains
    use slower global scratch). Primal Newton errors out on deep robots.
  - Put a virtual fixed base at the anchor, never far from the links.
  - Contact rows are built once per step. For long or fast chains, enable `setResponseEverySubstep` and
    `setResponseBeforeRelax`.
  - Ball-joint armature must be isotropic. See `docs/agent_gotchas.md` for float32 precision and energy jumps.

## CUDA and CPU backend traps

- **CUDA graphs:** nothing in a captured path may allocate, sync, or copy to the host. Guard debug readbacks with
  `cudaStreamIsCapturing`.
- **Stack memory:** never put a big struct (such as the 25 KB `b4_gjk::ContactWorkspace`) on a kernel's stack. The
  runtime reserves stack × every resident thread, which turned 0.7 GB into 6.4 GB. Use a global workspace with a fixed
  number of persistent threads (`supportContactsKernel`, `B4_GJK_THREADS`).
- **Registers:**
  - The soft-joint cell kernels sit at 129 registers.
  - EPA in a kernel cost 162 registers and 7 KB of stack, so template it on `kEpa` and launch that variant only on
    request.
  - Check with `cuobjdump --dump-resource-usage` against a build of the reverted code.
  - `solveManifold` must keep its by-value `ContactConstraint` copy: working in place slowed every solve pass by
    5–28%.
- **Host/device helpers:**
  - `b4_cuQuatMul` / `b4_cuQuatRotate` are device-only. Host+device code uses the `b4_gjk` ops (`B4_GJK_HD`).
  - Guard `atomicCAS` in headers that host `.cpp` files include with `#if defined(__CUDACC__) || defined(B4_CPU)`.
  - Forward-declare global types at global scope: a declaration inside `namespace b4_cuda` names a different type.
- **CPU backend:**
  - A new per-body solver property or a cooperative kernel can silently drop the CPU onto fiber-emulated GPU kernels,
    2.5–18× slower. Re-time the CPU after such changes, and keep `maxManifoldsPerPair = 0` on the CPU.
  - `b4_Array::resize` reserves exactly n, so arrays that grow every step copy every step. Use geometric growth
    (`growTo` in `cpu/cpu_contact_solver.cpp`).
  - Size per-step arrays from the body count, not only on a dirty flag, because samples add bodies later.
  - `Float8::setLane` in hot loops stalls on store forwarding; use `transposeIn8`.
- **`B4_*` environment switches** (`docs/env_vars.md` lists all 63):
  - Most are read once into a `static`, so `setenv()` mid-process does nothing.
  - The env overrides the matching setter. `getCapsuleHullMode`, `getOneSidedMeshes` and `getInertiaModel` still
    report the setter's value.
  - `B4_DISABLE_*`, `B4_FULL_SORT` and `B4_DEBUG_CCD` fire on any value, `0` included.
  - 23 switches exist only in the CPU build (e.g. `B4_CLIP_BOX3D`). A few have different defaults per backend
    (`B4_EXACT_COUNTS`).
- **Opt-in only:** `B4_GPU_COLOUR_CONTACTS` (1.9–31× slower when colours overflow) and `B4_COOP_SOLVER` (2.5×
  slower) stay off by default.

## Verifying a change

- Run `ctest` in both build directories and smoke-test `examples/headless_boxes` in each.
- CPU results are bit-identical across thread counts. Compare 1T and 8T, and run once with `MALLOC_PERTURB_=0` and
  once with `85` to catch reads of uninitialized memory.
- CUDA and CPU differ on restitution scenes (different sweep order), so don't use them as a CPU/CUDA equality check.
- Never leave `B4_COM_OFFSET` or other switches exported while running the tests: `center_of_mass_offsets` fails.
- Profiling graphs: `nsys profile --cuda-graph-trace=node --stats=true` (without it, graph nodes are opaque). Use
  `--force-export=true` if `nsys stats` reads a stale `.sqlite`.
- Print debug output with `fprintf(stderr, ...)`, because some plugin hosts swallow stdout.

## Versioning (lockstep with Metamorphysics)

- Root `VERSION` is Bullet 4's canonical release version in SemVer 2.0 (currently `4.0.0-alpha`), mirrored by
  `B4_BULLET_VERSION` / `B4_VERSION_STRING` in `src/bullet4/common/scalar.h`.
- **Keep Bullet 4 and Metamorphysics in lockstep:** Bullet 4's SemVer maps 1:1 to Metamorphysics's PEP 440 version
  (`4.0.0-alpha` ↔ `4.0.0a0`, `4.0.0-alpha.N` ↔ `4.0.0aN`, `4.0.0-beta.N` ↔ `4.0.0bN`, `4.0.0-rc.N` ↔ `4.0.0rcN`,
  `4.0.0` ↔ `4.0.0`).
- Whenever bumping `bullet4/VERSION`, bump `metamorphysics/VERSION`, `metamorphysics/pyproject.toml`, and
  `src/bullet4/common/scalar.h` in the same release change. Metamorphysics's `CMakeLists.txt` enforces this at
  configure time and fails on mismatch (override only for temporary local dev with `-DMMP_ALLOW_VERSION_MISMATCH=ON`).

## Working alongside other agents

This tree is often edited by several agents at once, and sample browsers build plugins from it.
- Keep the tree compiling between edits, and announce before editing a file another session owns.
- Don't commit, stash, reset or check out unless the user asks you to.
- Before long sweeps, copy binaries and plugins to a frozen directory, because peers rebuild constantly.
- Run CUDA benchmarks one at a time on a GPU nobody else uses (`CUDA_VISIBLE_DEVICES`), and not on the display GPU.
- Interleave A/B runs in the same minutes and take best-of-N, because machine load drifts.

## Coordination with the Jolt comparison (jolt_bullet4_samples)

Read `../jolt_bullet4_samples/jolt_bullet4_suggestions.md` before changing Bullet 4: it ranks missing features by how many of the 145 Jolt samples they unlock, lists measured performance problems, the Bullet 4 API its CUDA/CPU plugins depend on (keep it source-compatible), and a 10-minute validation run (`--run-all 120` on both backends). Keep this tree compiling between edits (those plugins build from it), and append API changes to that file's "Messages" section.
The Box3D (`bullet4_box3d_samples`) and PEEL (`PEEL_PhysX_Edition`) bridges depend on the same API.
