# Coupled primal Newton contacts

Bullet 4 couples rigid bodies and reduced-coordinate articulations on CPU and
CUDA. Set `pipeline.setSolverType(B4_SOLVER_PRIMAL_NEWTON)` in C++ or
`world.set_solver("primal_newton")` in Python before adding bodies.
PGS remains the default. Both builds use [primal_newton_cuda.cu](kernels/primal_newton_cuda.cu).

## Run the examples

From the Bullet 4 root, build and check a small stack.

```bash
cmake -S . -B build-cpu -DB4_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target render_boxes -j
./build-cpu/examples/render_boxes 3 4 3 --headless --solver primal_newton --steps 240
```

From a [Metamorphysics checkout](https://github.com/bulletphysics/metamorphysics)
with its Python bindings installed, try the coupled robot and block check.

```bash
python examples/python/articulated_primal_newton_demo.py --device cpu
python -I -m pytest -q tests/test_primal_newton.py
```

## Contact model

Each MMP manifold supplies up to four points. For a direction d, the row acts on the
relative velocity at the midpoint of the two contact positions. The two Jacobian
blocks are (d, rA × d) and (−d, −rB × d). A shared dynamic body couples all its
incident contacts. Static and prescribed bodies contribute velocity without acquiring
an impulse. Every active point uses four pyramidal directions n ± μt and n ± μs.
The pair friction is the product of the body coefficients, clamped to [0,10].

The reference acceleration and impedance follow TDS `nw_kbimp` and its pyramidal
row model with impedance ratio 1. With pre-step velocity v, unconstrained prediction
v*, time step h and correction u, the minimized objective in velocity units is

    ½ uᵀ M u + ½ Σᵢ Dᵢ min(0, Jᵢ(u + v* − v) − h a_ref,i)².

The TDS articulated solver factors a tree-structured Hessian. This MMP implementation
uses Newton steps on a general rigid-body contact graph. Each linear solve applies
M + Jᵀ D J over the active rows by gathering velocities and scattering impulses.
Mass-preconditioned conjugate gradients solve that Newton system. A safeguarded
directional derivative search accounts for changing active sets. The inner CG iterations
do not select MuJoCo's separate primal CG algorithm. The implementation uses the same
contact law with a different sparse solve and integration path. Numerical parity with
MuJoCo or the articulated TDS implementation is not assumed.

For positive clearance s (geometric separation minus rest offset), a single soft normal
penalizes closing faster than s/h and has no tangential drag. Frictionless contacts
also use a normal split across four equal weights. The narrow phase must generate a
point before this rule can act. Set the reach above the rest offset. DAT acts after
integration and can also use retained convex child pairs. The solver leaves the original
manifold coordinates intact for DAT. Manifold PGS reduction, recycling and warm starts
do not apply here. Full compound manifolds increase cost and can affect effective stiffness.

```python
world.set_solver("primal_newton")
world.set_primal_newton(iterations=8, cg_iterations=24, tolerance=1e-5,
                        solref=[0.02, 1.0], solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
                        rest_offset=0.001)
world.set_speculative_contacts(convex=0.005)
```

The rest offset defaults to zero. Positive solref entries mean time constant (seconds)
and damping ratio, with a two-step minimum time constant. Nonpositive entries select
direct stiffness and damping. PGS substep and relaxation settings
only configure PGS. For CUDA tests set `MMP_TEST_BACKEND=cuda` and select an available
device using `CUDA_VISIBLE_DEVICES`.

## Integration and limits

* `step`, `solve_and_integrate` and `set_external_contacts` accept MMP rigid manifolds
  independently of the shape that generated them. Device-side valid counts mask capacity
  padding. The iterative kernels reuse buffers and a stream-local CUDA graph for fixed sizes.
  Floating-point atomic sums and global stopping criteria can vary with batch composition.
* Generic joints use the pipeline's alternating coupling sweeps with response replacement.
  PGS handles unassigned joints. Explicit PGS and DVI routing retains the respective
  joint restrictions. Joint motors and limits remain the joint backend's responsibility.
* Native reduced-coordinate articulations (`b4_GpuArticulationsCUDA` — both built-in ABA
  robots and external $M = L^T D L$ robots) are solved **simultaneously** with maximal-coordinate
  rigid bodies inside the same Primal Newton + $M^{-1}$-PCG + safeguarded line search over
  arbitrary Bullet 4 contact manifolds (planes, boxes, spheres, capsules, convex hulls,
  compounds, SDFs, and meshes). Each robot's $M^{-1}$ preconditioner runs in $O(n)$ via
  Featherstone ABA (`U`, `1/D`, base Cholesky factor) with one $M^{-1}$ evaluation per CG
  iteration. Independent PGS solver groups still use manifold PGS; this path has no PGS
  restitution pass, torsional friction, or solver-specific warm start. Whole-step graph
  capture and multi-GPU seams require separate validation.
* The MicroDuck curriculum uses the original TDS articulated `nw_step` for the final
  training stage. Its results predate this two-body implementation.

The regression cases include a closed-form impact, an independent enumeration of
all 16 active sets for a 12-DOF contact, shape pairs, a chain, a frictional stack,
separating motion, speculative clearance, external buffers, mixed joints and invalid settings.
