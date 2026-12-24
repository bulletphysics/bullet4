# Bullet 4 gotchas: the longer explanations

`AGENTS.md` lists each trap in one line. This file has the background, and the commands to check each one. Each entry
says where it was found, so you can tell how old it is. Before relying on an entry, check that the file or function
still exists.

## Narrowphase: SAT, Gauss map, SAT cache, GJK/EPA

- **Hull-hull pairs use SAT by default.**
  - Edge-edge axes use Box3D's Gauss-map pruning (`narrowphase/kernels/sat_gauss_map.h`) when
    `6 × edgesA × edgesB < uniqueA × uniqueB × (vertsA + vertsB)`. Otherwise they use the projection test.
  - Cylinders and other many-sided hulls stay on projections, because the Gauss map is slower there.
  - `B4_SAT_GAUSS_MAP=0` turns it off and `=2` forces it. The compound warp kernel uses the same helper.
- **SAT axis cache** (`sat_cache.h`, after Box3D's `b3SATCache`):
  - Entries are keyed by the (min, max) body pair and also store both shape ids. A slot reused by another shape is a
    miss, never a stale hit.
  - On the GPU the cache is one buffer with two halves, chosen by a device parity word, so CUDA graphs keep fixed
    pointers. The CPU uses two tables and clears the one it just read in a parallel pass after the narrowphase.
    A serial clear cost 5% at 8 threads.
  - `B4_SAT_CACHE=0` turns it off. `B4_SAT_CACHE_STATS=n` prints hit rates, and is skipped while a stream is
    capturing.
  - On the CPU, ConvexVsMesh gains nothing from it (perf session, 2026-12-21). Across the 145 Jolt samples, the summed
    step time fell 9% on CUDA and 3.5% on CPU. Hit rates there were 94–99% (Rig Pile, Funnel, Pyramid).
- **GJK/EPA lineage** (`narrowphase/gjk/gjk_common.h`): Bullet 4's GJK and EPA are Bullet's own
  (`gjk_epa_bullet.h`). It comes from Bullet 2's `btGjkPairDetector`, `btVoronoiSimplexSolver` and `btGjkEpa2`, by Erwin
  Coumans and Nathanael Presson, with two Box3D ideas (A's frame, and the search direction from the simplex). The Jolt
  and MuJoCo Warp ports are learnings that improved and sped up that base. Each stays close to its original so it can
  be checked against it.
- **GJK/EPA support shapes** (`support_contacts_cuda.{h,cu}`; Jolt's support shapes, EPA and manifold, ported in
  `narrowphase/gjk/`):
  - The port is bit-identical to Jolt on CPU and GPU only with `--fmad=false` / `-ffp-contract=off`.
  - Each pair needs a 25 KB `ContactWorkspace`. The kernel runs `B4_GJK_THREADS` (4096) persistent threads that
    stride over the pairs, each with its own workspace in global memory: 100 MB in all. As a local variable it was
    6.4 GB of reserved stack.
  - The thread count (1024 to 16384) changed neither speed nor results.
  - The collidable keeps its tessellated hull for the broadphase and for non-hull pairs. Its local AABB is enlarged to
    the support shape's bounds (`b4_gjk::jolt::GetLocalBounds`). Without that, a sphere sat 5 cm deep, because the
    AABB came from the smaller sampled hull.
  - Output follows Bullet 4's convention: the normal points B→A, points are on B, and `w` = signed distance.
- **Contact normal direction:** Jolt's contact normal points A→B, and so does Box3D's. Bullet 4's `b4_Contact4` points
  B→A. Bridges negate it.

### Running the GJK/EPA comparison against Jolt (not in ctest)

```bash
cmake -S test/gjk -B build-cuda/gjk_tests -G Ninja -DCMAKE_BUILD_TYPE=Release   # add -DB4_GJK_TESTS_CUDA=OFF for CPU
cmake --build build-cuda/gjk_tests --target test_convex_contact_jolt -j8
CUDA_VISIBLE_DEVICES=0 build-cuda/gjk_tests/test_convex_contact_jolt --cases 50 --seed 1
```

It needs a JoltPhysics checkout at `../JoltPhysics`.

## Center of mass and inertia

- Jolt's center of mass is not the geometric one: a tapered capsule's lies midway between its caps, and
  `OffsetCenterOfMassShape` moves it. A bridge that places bodies at the source engine's COM and writes raw buffers
  must turn COM offsets off. If it doesn't, the offset is applied twice: the Jolt Tapered Capsule sample error went
  from 0.07 m to 1.27 m.
- The first version of COM offsets read uninitialized memory. The `MALLOC_PERTURB_` comparison in AGENTS.md caught it.

## Robots (Featherstone ABA)

- **Float32 precision:** keep each body's quantities about its own joint point (`robot_dynamics_cuda.cu`, helpers
  `motionTo` / `forceFrom` / `shiftInertia` in `spatial_cuda.h`). Summing articulated inertias about a common base
  point lost 16–38% of D on long chains with heavy end masses.
  - A/B every ABA change on the G1: `examples/tds_g1_boxes --headless`, with `B4_TDS_DIR` pointing at a TDS checkout
    that has `src/newton`.
  - Run the robot tests too.
- **A sudden ~1000× energy jump is not always a bug.** A light chain under a heavy load has a stiff zigzag mode that
  explicit substeps cannot follow.
  - Replay from step N−1 with 16, 64 and 256 substeps. If the energy converges, the time step is the cause.
  - The fix is armature I ≈ outboard mass × L × a × h².
  - Compute energy from `m_robotBodies` (body frames), not from the link/actor arrays, which use another order and
    other frames.
- **Isotropic ball-joint armature:** per-axis values on body-fixed axes drop the gyroscopic ω×(Aω) term and add
  energy: +900 J per substep on a 13-link chain.
- **Stale contact response:** by default J and M^-1 J^T are built once per step. Later substeps and the relax pass
  then use another configuration's response, which adds energy on long or fast chains.
  `setResponseEverySubstep(true)` and `setResponseBeforeRelax(true)` (`gpu_articulations_cuda.h`) fix it.

## Soft joints

- New `SoftJointState` accumulators must be assigned 0 in `prepareSoftJoints`; never multiply them, because new state
  memory is unset. Alternatively, re-apply them in the warm start.
- The cell kernels are at 129 registers.
  - Put new D6 work in **one** `__noinline__` call, made before `solveSoftJoint` loads the bodies. Two call sites, or
    keeping a/b live across a call, add registers.
  - Compare `cuobjdump --dump-resource-usage` on a scratch nvcc build against a reverted copy.

## Performance measurement

- **Step graph:** `captureStep` re-captured the step graph on 468 of 500 steps of ConvexVsMesh, so replay rarely
  happens at steady state. With `--sync-per-step`, `B4_STEP_GRAPH=0` was faster (1,215 vs 1,164 steps/s).
- **Benchmark noise:** Jolt alone drifts between 345 and 397 steps/s at 1 thread on a loaded machine. Interleave
  A/B and Jolt in the same minutes and take best-of-N. On a shared machine, peer builds (LTO, nvcc) can hold the load
  at 20.
- **CPU determinism hash:** `App_PerformanceTest --validate` (BulletPerformanceTest) prints `stateHash`.
  - The ConvexVsMesh CPU reference at e65c6ef is `e8ce0dd9d95458f8`; it must match at 1T and 8T.
  - The older `53b3b966b26ce883` comes back with `B4_COM_OFFSET=0 B4_INERTIA=aabb B4_SAT_GAUSS_MAP=0
    B4_CAPSULE_HULL=spheres B4_SAT_CACHE=0 B4_CLIP_BOX3D=0`.
- **Threads:** the CPU default is the physical core count. `B4_CPU_SMT=1` uses all hardware threads, and 64T was slower
  than 32T.

## Engine bridges (Jolt, Box3D, PEEL sample browsers)

- The sample browsers load `libb4_backend_{cpu,cuda}.so` with `dlopen` and build them from this tree. After a Bullet 4
  change, rebuild the plugins, and re-run `cmake` there first if files were added. The loaders fail loudly when the
  first plugin found does not load; they no longer fall back to a stale copy.
- PEEL links prebuilt libs in `PEEL_Externals/Bullet4`. A layout change in a public header (for example
  `extras/vehicle/raycast_vehicle.h`) needs those libs refreshed.
- Restitution scenes differ between CPU and CUDA (sweep order). Box3D Sphere Stack Restitution shows 0.344 m on CUDA
  and 0.000 on CPU.
- Headless screenshots in the Box3D browser: `B4_VIEWER_EGL_DEVICE=0 ... --screenshot out.png`.
- Jolt browser regression: `--run-all 120` on both backends. It prints `err=mean/max m rot=deg n=N` per sample, and
  `JB4_DISABLE=...` turns off individual bridge mappings for A/B (see that repo's README).
