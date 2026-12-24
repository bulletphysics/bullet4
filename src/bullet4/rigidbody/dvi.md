# Native CUDA DVI solver

DVI joints have regression coverage for bilateral constraints, motors and heavy chains. World-level DVI contacts remain experimental. They cold-start each step and lack restitution. Measure penetration and slip separately from joint error.

Select `B4_SOLVER_DVI` on `b4_GpuRigidBodyPipelineCUDA`, or
`world.set_solver("dvi")` in Python **before registering bodies**. PGS
remains the default. DVI uses physical shape inertia under the `auto` inertia
model. It has no Newton, Warp, cuSOLVER, or extra library dependency.

```cpp
#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"

pipeline.setSolverType(B4_SOLVER_DVI);
auto& settings = pipeline.getDviSolver()->settings();
settings.iterations = 80;
settings.couplingIterations = 4;
pipeline.stepSimulation(1.f / 240.f);
```

```python
world.set_solver("dvi")
world.set_dvi(iterations=80, coupling_iterations=4, alpha=0.005,
              regularization=1e-6, contact_compliance=0.0)
# Register shapes, bodies and joints, then finalize and step as usual.
print(world.get_dvi())  # Settings, bilateral rows, islands, factor nonzeros.
```

## Per-joint solvers in one world

```python
world.set_solver("dvi")  # Contacts and unassigned joints use DVI.
# After creating joints (these values are constraint UIDs, not array indices):
world.set_joint_solver(shoulder_uid, "dvi")
world.set_joint_solver(elbow_uid, "pgs", iterations=32)
world.set_joint_coupling_iterations(16)  # Default: 4 outer sweeps.
world.finalize()
world.step(1 / 240)
```

Assignments work for point-to-point, fixed, hinge and slider joints, including motors.
They can be changed between steps. `get_joint_solver(uid)` returns the override
and PGS budget; `set_joint_solver(uid, "default")` clears it. Unassigned joints
inherit the world solver (PGS uses four joint iterations). Equal PGS budgets
share a batch; all DVI joints share one sparse solve using `set_dvi()` settings.
Assignments follow UIDs across removal/array compaction. `set_joint_solver`
returns `False` for a missing UID; the getter raises `ValueError`.

**Interaction is bidirectional**, including when two differently assigned
joints share a dynamic body, close a loop, or interact through contacts.
With a DVI or PGS world solver, the pipeline predicts gravity/gyroscopic loads
once, then runs block Gauss–Seidel coupling sweeps over the selected solvers.
For each batch it subtracts that
batch's previous velocity contribution, solves against the latest contributions
of the other batches, and records the replacement. In equations:

```text
v_input = v_current - delta_v_batch
delta_v_batch = solve_batch(v_input) - v_input
v_current = v_input + delta_v_batch
```

For DVI/PGS world solvers, this replacement preserves full per-step motor impulse
bounds instead of adding a fresh torque allowance on every sweep. Poses advance once after all
sweeps, followed by the configured angular damping. PGS batches run in ascending
iteration-budget order, followed by the DVI block, then PGS contacts (if selected),
then custom backends in ID/budget order. DVI contacts stay coupled with the DVI
joint block; PGS contacts form a separate block. Contact properties, including
each backend's existing slop and restitution behavior, are unchanged.

More `set_joint_coupling_iterations()` sweeps reduce splitting error between
backends; they are separate from DVI's *internal* `coupling_iterations`. A
finite number of sweeps is approximate and order-dependent. Splitting a long,
high-mass-ratio mechanism between backends can converge much more slowly than
putting all its joints in DVI. There is no residual-based stopping test or
guarantee that the default eight sweeps suffice for every mechanism.

Explicit routing supports all three built-in world solvers and requires GPU
generic joints. Custom whole-step solvers cannot use this coupling path.
`step()` or `solve_and_integrate()` executes the
routed solve; `solve_joints()` defers it and its iteration argument does not
override per-joint budgets. Mixed mode uses predict-before-solve integration
for every body, including PGS bodies: do not seed an extra gravity kick. Clearing
all assignments restores the world default; PGS still interleaves GPU joints.

### Prismatic joints

`create_slider_constraint(body_a, body_b, pivot_in_a, pivot_in_b, axis_in_a)`
locks the initial relative orientation and the two translations perpendicular
to A's local rail axis. Its coordinate is the signed projection of the world
pivot separation onto that axis. `set_slider_motors(uids, target_positions,
target_velocities, position_gain=0.1, max_force=10, enabled=True)` drives this
coordinate in metres, m/s and newtons. Force impulses are bounded by `max_force*h`
per substep. There are currently no hard travel stops. The API validates solver
UID types separately from hinge motors. The
[Piper example](https://github.com/bulletphysics/metamorphysics/blob/main/examples/python/piper_pick.py) uses sliders
for its two physical gripper jaws.

### DVI/PGS joints with PGS contacts

```python
world.set_solver("pgs")  # Before registering bodies: shape inertia by default.
world.set_pgs(sub_steps=4)
# Create bodies and joints, then assign their UIDs:
world.set_joint_solver(shoulder_uid, "dvi")
world.set_joint_solver(elbow_uid, "pgs", iterations=32)
world.set_joint_coupling_iterations(8)
world.finalize()
world.step(1 / 240)
```

All GPU generic joints participate inside PGS's substeps, including
unassigned joints (PGS, four iterations by default). Explicit routing selects
DVI or an alternative PGS iteration budget per joint. The separate
`solve_joints()` stage defers these joints to `solve_and_integrate()`.

PGS joints follow a prepare / warm-start / solve / relax scheme:

1. Prepare persistent joint state and spatial batches once per full step.
2. Each substep integrates velocities and warm-starts joints and contacts.
3. Interleave joint block iterations with biased contact passes, then integrate
   positions once and interleave contact relaxation with bias-free joint solves.
4. Preserve impulses through these phases and into the next substep/frame.

This path does not construct generic PGS rows. Device joint solves update
anchors, errors and geometry-dependent effective masses from the latest poses,
using 3×3 anchor/orientation blocks and 2×2 perpendicular blocks. Inertia stays
frozen for the frame. Bullet joint-frame conventions and position servos remain.

`set_pgs(joint_hertz=60, joint_damping_ratio=2)` controls the structural
joint spring, with defaults of 60 Hz and damping ratio 2, and frequency cap `0.25 / h`. Zero hertz
selects a hard velocity constraint with no positional bias. Motor targets stay
active during relaxation, and each motor has one force/torque × `h` impulse
budget per substep, including cached impulses. Restitution compression is
counted once per substep.

Each push/relax phase uses the maximum of its contact iteration count, the
largest PGS budget, and `set_joint_coupling_iterations()`. Contact passes
interleave with joint iterations rather than enclosing complete PGS solves.
Lower-budget joint groups and DVI sweeps are distributed through that schedule;
PGS groups receive at least the coupling budget. A zero contact pass count still
disables that contact phase. Final restitution exchanges responses with joints.

The all-PGS push/integrate/relax loop uses a cached CUDA graph, with preparation
outside capture. `set_use_cuda_graph(False)` disables it. `cuda_graph_stats()`
includes this cache and `joint_preparations` (one per current PGS group per
frame, not per iteration/substep). DVI and custom backends retain their
replacement-response solves and motor budgets; their mixed exchanges currently
stream, with DVI's numerical solve retaining its own graph cache. DVI-only
routing retains its existing substep-frozen Jacobians.

PGS owns gravity, damping, gyroscopic loads, contacts, and integration.
Bodies are shared; solvers are assigned to joints, not bodies. Large rotations,
high mass ratios and tightly coupled mechanisms can still require more
substeps or iterations. GPU state exchange requires no host body readback.

The native extension point is `b4_GpuJointSolverCUDA` in
[`gpu_joint_solver_cuda.h`](gpu_joint_solver_cuda.h). Register a non-owned backend
with `pipeline.registerJointSolver(id, backend)` using an ID >= 100, then call
`setJointSolver(uid, id, iterations)`. A backend receives a contiguous device
joint subset and the world's shared bodies/inertias. It updates velocities and
joint flags on the supplied stream, without applying gravity or integrating
poses. The same coupling mechanism exchanges its response with PGS and DVI.
Under PGS it must honor `args.jointBiasScale` (zero in relaxation) and
use `args.timeStep`, which is the substep duration, for motor impulse bounds.
The backend must outlive its registration; Python currently exposes the two
built-in names only.

Routing gathers current device joints every step and scatters results back,
preserving GPU motor updates and breaking flags. Batch layouts are cached until
topology, assignments, or motor row counts change. Coupling stores two linear/
angular velocity arrays per batch (O(batches × bodies)).

Within one PGS push or relax phase the coupling sweeps change velocities
but not poses, so the DVI group re-linearizes and refactors only on the phase's
first sweep (`b4_GpuStepSolverArgsCUDA::jointGeometryUnchanged`); later sweeps
refresh the right-hand sides (`rhs = bias + J v`) and keep the factorization. This is
disabled when any joint has a finite breaking threshold, since a flag change would
invalidate the cached matrix. Motor impulses are warm-started from the previous sweep
(`warm_start_motors`) and the motor iterations exit early at `tolerance`.

## Formulation and reference

The reference is *GPU-Accelerated Multibody Dynamics
with Frictional Contact: A Differential Variational Inequality Solver*,
Sections IV–VI, and `milad_dvi_newton`, branch `origin/milad/dvi-paper`, commit
`6e9b05cf398e67eb9b54ad6a775121dfe394d8f5`. In that repository the relevant files
are `newton/_src/solvers/dvi/solver_dvi.py`,
`numerical_solver/sparse_jacobi.py`, and
`numerical_solver/block_sparse_symbolic.py`. This is an independent native
implementation of that formulation, reusing Bullet's existing joint Jacobians.

The impulse problem is

```text
v_free = v + h M^-1 f_ext
A = J M^-1 J^T + E + rho I
minimize 0.5 lambda^T A lambda + (J v_free + b)^T lambda
subject to unrestricted bilateral impulses,
           bounded motor impulses,
           lambda_n >= 0, ||lambda_t|| <= mu lambda_n for each contact.
```

Joint stabilization uses `b = phi / (h + alpha)`. Contacts use the same
stabilization with penetration slop and a recovery-speed cap; positively
separated speculative contacts instead use `phi/h`. Contact compliance is the
added diagonal `E`, in inverse-mass units, **not** a spring stiffness. Numerical
regularization `rho` must be positive, including for redundant loop closures.

Each step:

1. Refresh world inertia; predict velocities with gravity and the explicit
   Newton–Euler gyroscopic load.
2. Assemble joint rows and three rows per contact point. Initialize impulses
   to zero for this time step.
3. Assemble and factor the bilateral Delassus restriction on the GPU.
4. Alternate bounded-motor Jacobi, direct bilateral solves, and friction-cone
   Jacobi for `coupling_iterations` sweeps (default 2). Each family sees the
   latest contributions of the other families. The factorization is reused.
5. With `post_stabilize_joints=True` (default, matching the reference), solve
   the bilateral rows once more against the final contact impulses. This
   preserves joint consistency at the cost of some contact residual. Disable
   it to study the unmodified block-sweep splitting error.
6. Apply the final combined impulses, process joint breaking, and advance
   positions with the solved velocities and orientations with an exponential
   quaternion update.

Motor target positions/velocities, position gain and torque caps use the
existing `set_hinge_motors()` API; the impulse cap is `h * max_torque`.
Fixed joints, point-to-point joints, hinge axes, disabling/re-enabling joints,
removal, GPU motor updates and finite breaking thresholds are supported.
CPU `b4_TypedConstraint` objects are rejected explicitly.

## Sparse and GPU execution

Performance notes (Piper arms, PGS contacts, DVI joints; 1 arm 49.5 → 6.4 ms/step, 64×64 arms
40.9 → 35 ms/step in double, 24 ms/step with `single_precision=True`). Two regimes:

* **Few islands: latency-bound.** The cost used to be a long chain of tiny dependent kernels, independent of the
  number of arms. The numerical step now avoids launch chains: when a joint-only solve (no DVI contacts) has only
  small islands (≤ 64 bilateral rows, ≤ 64 bodies, ≤ 32 motors, dense A⁻¹), **one kernel does the whole
  coupling loop** with a block per island: motor iterations, the bilateral solve with the island's dense A⁻¹,
  and the scatter, with A⁻¹, the rows and all velocity increments on chip (no global atomics, since islands
  share no dynamic body). Larger islands use separate kernels with the same mathematics (an A⁻¹ mat-vec up to
  160 rows, else dependency-level parallel triangular solves). The factorization is shared across coupling sweeps as above.
* **Many islands: throughput-bound.** With thousands of arms the GPU is full, and then the cost is arithmetic and
  memory traffic. Every kernel scales linearly with islands (profile 32×32 vs 64×64), and per-sweep kernels that
  re-read each island's A⁻¹ and rows every sweep were bandwidth-bound (about 130 MB per sweep at 4096 arms;
  one read per call now). The other limit is **FP64**: consumer GPUs run it at 1/64 of FP32, and the
  double-precision LDL, inversion and mat-vec dominated. `single_precision=True` runs them in float: ~1.5×
  faster at 4096 arms and within 1.5 mm of the double results over a 3 s grasp. Float cannot represent extreme
  mass ratios (the heavy-chain regression test fails), so double stays the default.

Islands are independent by construction (a static body does not connect islands).
Small islands resolve row conflicts with shared-memory atomics inside one block.
Large islands distribute work across blocks and use graph coloring for their
impulse scatter, as described below.

The host prepares a minimum-degree ordering and symbolic fill **only when joint
topology changes**. A shared static body does not join independent islands.
The joint blocks are expanded into a scalar sparse lower triangle, with both
CSR and CSC indexing. Numerical assembly, double-precision LDL factorization
and triangular solves run entirely on the GPU; state and Jacobians remain
single precision. Small islands keep the block-local factorization and dense A⁻¹ path described above.
Large islands group consecutive columns with identical filled suffixes into
supernodes of at most 32 rows, then schedule dependency levels of those blocks.
At each level, warps update all panel entries across the GPU. A block factors
each diagonal tile and solves its rectangular panel. Stream ordering supplies
the global barriers. This replaces two launches per scalar dependency level
with two per supernode level (653 → 42 launches per factorization for a 16×16
hanging cloth).

Factorization also caches each tiny unit-lower tile's inverse and the diagonal
reciprocals, using at most 33 extra scalars per large-island row. Inversion stays
in shared memory before writing the cached tile. Forward/backward triangular
solves use one GPU work queue each: blocks compute external sparse products
and apply these cached tiles with parallel matrix-vector products. The
numerical factorization is still LDL in the selected precision; the large
island's full inverse is never formed.

Only elimination-tree edges need readiness flags: a backward solve waits for
its parent, and a forward solve for its children. The other filled dependencies
are covered transitively. Topological dequeue ensures a block waits only for
already-claimed predecessors; dependencies cannot be trapped in unscheduled
blocks. Device-scope release/acquire flags publish each completed supernode.
The existing CUDA graph cache replays these schedules, and precision defaults remain
double. Parallel reductions may change the last few bits versus the old serial
sum order. With only bilateral rows (no contacts or hinge/slider motor rows),
the internal coupling loop solves once: further sweeps have the same right-hand
side and would only overwrite the same response.

On an RTX 5090, these block-factorization and triangular-solve changes reduced
single hanging-cloth step times from 13.18 → 9.49 ms (16×16), 36.05 → 21.52 ms
(32×32), and 184.13 → 87.46 ms (64×64), compared with the previous scalar-level
factorization and shared-tile triangular solve. These are medians of three
warmed runs, using double precision and unchanged default solver settings;
they exclude rendering and topology setup.

Large-island impulse scattering reuses `CreateBatchesFast`, the existing
deterministic graph coloring, with one thread accumulating all axes of a joint.
Joints in each color share no dynamic body, so scattering uses no floating-point
atomics. Static bodies are excluded. Coloring and its metadata readback happen
only when topology changes, alongside symbolic factorization. Numerical steps
remain on the GPU. Body-conflict colors cannot replace the factor's dependency
levels: elimination fill introduces additional dependencies.

A level with few ready rows still has limited parallelism, so this is not a
claim of full GPU occupancy for arbitrary sparse systems or of matching the
reference's tiled factorization throughput.
Chains use linear factor storage; loop closures may introduce fill.

Contacts never form a dense Delassus matrix. Their impulses scatter into body
velocity increments, which rows gather when evaluating gradients. A common
scalar step for each contact cone is bounded using body incidence counts and
the trace of the contact's effective-mass block. This conservative bound and
`0 < relaxation <= 1` avoid unstable unrestricted Jacobi steps. The cone
projection is Euclidean, including its normal component. Independent scales
followed by Euclidean projection would solve a different stationarity problem.

Once sized, the numerical step has no host readbacks. On a non-default stream it
is cached in CUDA graphs; changes to topology, buffers, time step, gravity or
settings invalidate the relevant cache entries. Set `B4_DISABLE_SOLVER_GRAPHS=1`
to compare direct launches. The pipeline's `set_use_cuda_graph()` setting and
`cuda_graph_stats()` cover its PGS tail and the PGS joint iteration cache,
not DVI's internal cache.
Atomic body accumulation means DVI is not guaranteed bitwise deterministic,
even when contact sorting is enabled. Broadphase/narrowphase still have their
existing count readbacks.

For the stage API, `solve_joints()` is a no-op while built-in DVI is selected;
`solve_and_integrate()` solves both families. This prevents a preceding PGS
joint pass from changing the DVI problem.

## Scope and trade-offs

The contact model is the paper's convex Coulomb relaxation: sliding can produce
artificial normal separation. More coupling sweeps reduce bilateral/contact
splitting error; more Jacobi iterations improve each unilateral solve. Neither
is a substitute for reducing the time step for fast rotations or stiff controls.
There is no residual-based early exit; iteration counts are fixed.

This version cold-starts each time step (except motor impulses across the coupling sweeps of one PGS phase). It does not implement persistent
contact warm starts, restitution, implicit PD inertia augmentation, or new
joint-limit types beyond Metamorphysics's existing joint API. The gyroscopic load
is explicit. It implements the direct/Jacobi path, not APGD or P-SPG-FB. Motor iterations
stop early once every impulse changes by less than `tolerance` (default 1e-5 N·s).

## Examples and validation

From a [Metamorphysics checkout](https://github.com/bulletphysics/metamorphysics)
with the bindings installed, run a stack with `python examples/python/render_boxes.py 3 4 3 --cpu --headless --steps 60 --solver dvi`.
Compare with `--solver pgs` at the same step size. Check the current
[solver implementation](gpu_dvi_solver_cuda.cpp) and [native tests](../../../test/solver/)
when changing settings or adding joint types.
