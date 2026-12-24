# Large-robot path for `b4_GpuArticulationsCUDA` (v1 landed 2026-12-21; v2 proposal)

Status:
- **v1 landed** in bullet4 e65c6ef (2026-12-21, PEEL session). Robots hold up to `robot::kMaxBodies` = 288 bodies
  and `kMaxDofs` = 512 degrees of freedom, at any chain depth, on the existing warp-per-robot path. See §0.
- **v2**, beyond 288 bodies (the block-parallel design of §3), has not started.
- Owner: the PEEL session (assigned by the user, 2026-12-20). The PEEL, Box3D ("Bullet4 improvements plan"),
  performance and Jolt sessions discussed the proposal first. The user asked for it after PEEL's MC-articulation work
  showed the robot size limits.

Edit this file as pieces are claimed or land.

## 0. v1: what landed (2026-12-21)

**Limits.** Small robots keep the fast path unchanged: `kMaxChain` = 32, one warp lane per chain DOF, and rows plus
responses on the stack. Robots deeper than `kMaxChain` take the same kernels with `MaxDepth` 0 (templated). They:
- store a row's J a lane-stride at a time (`Tables::chainStride`);
- keep their responses' outward paths in global scratch: per warp for `prepareRows` (`Tables::rowScratch`), per
  robot for loop and pick rows (`Tables::responseScratch`). `upload()` allocates these only when such a robot exists.

The robot ABA runs up to 9 bodies per lane (`robot::kMaxBodies` = 32 * 9, launched as `launch<9>`). A bigger model
is reported with `b4_ReportErrorf`.

**API changes.**
- `kMaxDofs` 256 → 512.
- `robot::kMaxBodies` = 288.
- `addType(parent, factorIndex, linkDofs, int maxChain = kMaxChain)`: robots from an external engine (tds_bake) stay
  within `kMaxChain`, because their rows in factor coordinates take a lane per chain entry.
- `pickRowFloats(chainStride, maxDofs, maxDepth)`.
- New: `setResponseBeforeRelax(bool)`.
- The Primal Newton solver reports robots deeper than `kMaxChain` as unsupported; use PGS.

**ABA precision fix** (`kernels/robot_dynamics_cuda.cu`, helpers `motionTo` / `forceFrom` / `shiftInertia` in
`kernels/spatial_cuda.h`).
- *Before:* articulated inertias and bias forces were summed about the robot's base point. In float32, a heavy link
  a few metres out (m p^2 ~ 1e4) swamped a capsule's twist inertia (0.002). D was 16-38% off against a
  double-precision recomputation, and the articulated inertias lost definiteness.
- *Now:* every body's quantities are about its own joint point (Featherstone's body coordinates), and each is
  shifted to the parent's point on the way in. RESPONSE converts U back to the robot's reference point, so the
  contact kernels are unchanged.
- *Error now:* about 1e-4 on 4 links + 1000 kg, and 38% → 1.2% on 30 links + 100 kg.
- *Unchanged:* the G1 humanoid examples match to printed precision, except for 0.18 vs 0.19 in a chaotic fall at 6 s.
  `test_articulated_primal_newton` and `test_determinism` are byte-identical.

**Consistent contact rows** (`setResponseBeforeRelax`, together with `setResponseEverySubstep`).
- *Problem:* the relax pass used rows built before integration, i.e. for another configuration. On a long chain in
  heavy sliding contact, that pass added energy every sub-step.
- *Fix:* the option rebuilds the responses and rows after `ADVANCE`. It is opt-in, and costs a second ABA plus a
  row build per sub-step.
- External engines must recompute their factor and axes in their `PREDICT` and `ADVANCE` callbacks to benefit, see
  the header.

**Armature (frontend side).**
- *Problem:* a light chain under a heavy load has a stiff zigzag mode (w^2 ~ 4 T L / I). On impact, explicit sub-steps
  can't follow it: -107 J to 742 kJ in one step.
- *Evidence it is the time step, not a bug:* replayed from the step before, 16, 64 and 256 sub-steps converge
  (-3270, -3313, -3314 J).
- *Fix:* the PEEL bridge adds armature up to (outboard mass) x L x a x h^2 per axis. Ball joints get it isotropic:
  per-axis values on body-fixed axes miss the gyroscopic term and inject energy.
- Details: `PEEL_PhysX_Edition/bullet4_PEEL_limitations.md` §3.9.

**Validation.**
- PEEL's 29-capsule chain under a 100 kg box (90 DOFs deep) runs on Featherstone, `test_bullet4_bridge`
  `TestMCArticulationChainFeatherstoneVsJoints`:
  - joint gap 0.00001 m over 600 steps, against 0.114 m for soft joints;
  - 2.16 ms/step on CPU (joints: 0.49 ms) and 1.8 ms on CUDA (joints: 2.2 ms).
- Chains of 13-30 links under 10-300 kg, and 4-8 links under 1000 kg, stay bounded for 6.6 s.
- CPU results are bit-identical at 1, 3, 8 and 16 threads.

**Not done in v1:**
- robots over 288 bodies (v2);
- plant-rig tests (§3 C (2));
- a large robot pushed by a dynamic rigid-body stack (§3 C (3)).

## 1. Problem (as of 2026-12-20, before v1)

Bullet 4's reduced-coordinate robots (`rigidbody/gpu_articulations_cuda.*`, `kernels/robot_dynamics_cuda.h`,
`kernels/articulation_kernels_cuda.*`) are limited to:

- `kMaxChain = 32` degrees of freedom from the base to any link (a floating base counts 6), and
- `kMaxDofs = 256` per robot,

checked in `addType` / `addRobotModel`, so robots driven by an external engine (tds_bake) hit them too. That allows
at most 32 revolute / 10 ball joints in series with a fixed base (26 / 8 floating).

Why (the implementation, not the algorithm):

- a contact row on a link stores its Jacobian over the link's chain in a fixed `kMaxChain`-float array, and
  `w = M^-1 J^T` over the robot's DOFs (`rows + a * (kMaxChain + maxDofs)`); `responseToImpulse` / `prepareRow`
  keep per-thread arrays sized by the chain (stack/registers);
- each contact pass solves a robot's manifolds with **one warp per robot** (lanes over DOFs, `qd` in shared memory);
- the robot ABA (`robot_dynamics_cuda.h`) also runs one warp per robot.

That suits thousands of small robots stepped together (RL). It rules out one large articulation: PEEL's
`ArticulatedChain_MCArticulation` (30 ball joints, 90 DOFs deep) falls back to soft joints, which stretch 94 mm under
its 100 kg box (`PEEL_PhysX_Edition/bullet4_PEEL_limitations.md` §3.9). A 1,000-link articulation is impossible.

## 2. Evidence that the ABA scales

`~/dev/carsen_kolve/plant_rig_bench/mmp_tds` (report "Plant rigs on tds_bake", 2026-12-11) runs tds_bake's dynamics
for one fixed-base plant of 250 to 10,000 joints on an RTX 5090:

| | plant_10000 free step | with self-collision |
|---|---|---|
| `tree_aba3.cu`: one block, thread per body, level sweeps (`__syncthreads`) | 0.25 ms | (via `tree_contact.cu`) 1.03 ms |
| `tree_sol2.cu`: thread-block cluster (16 SMs), inertias refreshed every 16 steps | 0.044 ms | 0.70 ms |
| MuJoCo-C, one core | 142 ms | 503 ms |

Key techniques: bodies stored breadth-first; leaves-to-root (articulated inertia + bias force) and root-to-leaves
(accelerations, integration, next kinematics) sweeps with a barrier per level; children's results handed to the
parent through shared memory (27 floats; 6 floats when inertias are frozen); a 3-DOF joint per body eliminated as
one 3x3 block; MuJoCo's implicitfast; contact effective mass `A = n^T J M^-1 J^T` from a unit force carried up to
the common ancestor and back down through stored `W = U D^-1`, `D^-1` and rotations (O(depth) per contact, one warp
per contact point). Results match MuJoCo-C (static error, tip drop) and tds_bake's own kernel to float rounding.

Limits of that code as-is: fixed base only; one joint type (three hinges per body); passive springs, no limits,
drives, loops or links fixed to bodies; contacts are MuJoCo soft contacts against static geometry and a kinematic
pusher (no two-way coupling with dynamic rigid bodies, no PGS); `tree_sol2.cu` needs sm_90+ clusters.

## 3. Proposed design (v2: robots beyond 288 bodies)

A **second robot path** inside `b4_GpuArticulationsCUDA`, chosen per model: models within v1's 288 bodies / 512 DOFs keep
today's warp path (unchanged speed for RL); larger models take the large path. The `RobotModel` API stays the same.

### (A) Large-robot dynamics (new file, e.g. `rigidbody/kernels/large_robot_cuda.cu`)

- Port `tree_aba3.cu`'s layout (one block per robot, thread per body, breadth-first body order, level sweeps,
  shared-memory handover) and generalize it to `RobotModel`: revolute / prismatic / ball joints (a ball's axis
  bodies as one 1-3 DOF block), fixed and floating base, links fixed to bodies, armature, damping, effort/speed
  limits, joint stops, PD/velocity control (implicit as today), gravity scale, couplings.
- Levels wider than the block: loop over slices. Deep serial chains get no level parallelism (2 sweeps x depth
  barriers per step), which is fine for PEEL's chains (30 levels) but worth stating.
- Single source with a CPU-backend path (block-level code runs under the fiber emulation; clusters would need a
  block fallback, so start from `tree_aba3`, add a cluster variant later as an optimization).

### (B) Contact coupling with the PGS manifold model (the hard part)

Large-robot rows must not store a fixed chain. Options:

1. **Per-row Gauss-Seidel**: a row's `J qd` from the link's spatial velocity (kept per body, updated by each
   impulse) and its effective mass from the unit-force walk (O(depth)); applying an impulse changes `qd` densely over
   the tree (an outward sweep, O(bodies)). Exact PGS ordering, but O(rows x bodies) per pass.
2. **Batched per pass** (recommended first): each pass computes all of a robot's row impulses against the same
   velocities (exact per-row effective mass from the unit-force walk), accumulates them per link, then one
   leaves-to-root + root-to-leaves sweep gives `delta qd`. O(rows x depth + bodies) per pass; needs under-relaxation /
   the soft-step's compliance for stability (the plant's MuJoCo soft contacts are this, once per step).

Either way the robot keeps acting as "one body" to the colouring: rigid bodies touching it are solved in the same
pass order, so two-way coupling with dynamic rigid bodies is preserved (to be tested: robot vs dynamic box stack).
Touches `articulation_kernels_cuda.*` and possibly the shared `pgs_manifold_kernels_cuda.*` (announce first).

### (C) Routing, integration and validation

- `addRobotModel` / `addType`: route models over 32 / 256 to the large path instead of rejecting them.
- Loops, couplings, picks, trajectories, `ROBOT_*` arrays: same layout for both paths.
- PEEL bridge: drop the 32 / 256 fallback for MC/RC articulations when the large path exists.
- Tests: (1) PEEL's 29-capsule + 100 kg chain (`test_bullet4_bridge` `TestMCArticulationChainFeatherstoneVsJoints`):
  joint gap must be 0 with the box resting on the obstacle; (2) plant_250 / plant_1000 rigs as a bullet4 test
  against MuJoCo-C's static error and tip drop (numbers in the report); (3) a large robot pushing / pushed by dynamic
  rigid bodies; (4) small robots unchanged (`test_new_features`, Wuji / Go2 RL throughput); CPU and CUDA; lint.

## 4. Owners

| Piece | Owner | Status |
|---|---|---|
| v1: deep chains up to 288 bodies / 512 DOFs, ABA precision, consistent rows | PEEL session | landed (e65c6ef) |
| v2 (A) block-parallel large-robot ABA kernel | PEEL session (the user assigned it; perf session declined, busy) | not started |
| v2 (B) contact coupling without fixed chains | PEEL session | not started |
| v2 (C) routing, plant-rig and robot-vs-stack tests | PEEL session | not started |
| `gpu_articulations_cuda.*`, `kernels/articulation_kernels_cuda.*`, `kernels/robot_dynamics_cuda.*` | PEEL session for this work (small exact-match edits; new code in new files) | claimed |

Rules as for the other work: small exact-match edits in shared files, append-only enums/flags, keep the tree
compiling, nobody commits / stashes / reverts in bullet4, announce before touching `pgs_manifold_kernels_cuda.*`,
`gpu_pgs_contact_solver_cuda.*`, `cpu_contact_solver.cpp`.
