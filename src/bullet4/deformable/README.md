# Tetrahedral deformables

[Bullet 4's FEM solver](gpu_deformable_solver_cuda.h) adds elastic forces to
particles in a rigid body world. CPU and CUDA builds compile the
[same kernels](kernels/deformable_kernels_cuda.cu) through `B4_LAUNCH_COOP`.
Try the [pinned tetrahedron in Python](https://github.com/bulletphysics/metamorphysics/blob/main/docs/quickstart.md#8-deformables-and-cloth)
or the [native sponge](../../../examples/sponge/README.md).

## Material and state

* The shared [first Piola stress](kernels/deformable_material.h) ports Xuchen Han's Bullet3 `btDeformableNeoHookeanForce` and `btDeformableCorotatedForce`. The fixed-size [sponge example](../../../examples/sponge/Sponge.cu) calls the same stress functions. The example retains its specialized optimizer, reduced modes and learned models.
* Prepare an `b4_DeformableMesh` once from packed xyz rest coordinates, four zero-based indices per element and total mass. The importer fixes inverted rest winding, rejects degenerate elements and distributes each element's mass equally among its four nodes. Connectivity and rest inverses stay immutable. Each instance uses a contiguous range of native bodies in source vertex order.
* The rest graph is colored once on the host. Each color contains tetrahedra with disjoint node sets, so the four nodal contributions can be accumulated without atomic floating-point operations. Each mesh has its own reduction and convergence criterion. The kernel strides over the elements in a color and over the nodes, including meshes larger than one block. One cooperative block per instance favors many independent bodies. A single very large mesh will underutilize a GPU.
* Build `b4_GpuDeformableSolverCUDA` after body registration. Call `solveVelocities` on the current world body buffer immediately before its contact and integration stages. Inverse mass zero fixes a velocity. Rebuild the batch after changing topology, moving a world between devices or changing its body layout. `computeForces` writes a diagnostic device array of packed xyz values in instance and node order.
* The solver applies a linearly implicit step with a positive semidefinite strain-rate tangent K. The velocity increment solves `(M + h(h + damping) K) Δv = h f(x) − h(h + damping) K v` by mass-preconditioned conjugate gradients. The default limit is 16 iterations. The stress matches Bullet's elastic force law. The tangent, stepping, damping and contact resolution are specific to this implementation. Use smaller timesteps for stiff materials and severe compression. The solver does not guarantee positive deformed volumes.

## Which model should I use?

Choose `NeoHookean` for nonlinear stretch and volume response. With
`Corotated` the element rotation is removed before computing elastic strain.
Use the same rest shape, parameters and step size for comparisons. Verify
rest forces, rigid rotations, pinning, internal momentum balance and volume
under the intended loads. Recheck against smaller steps for stiff materials.

The fixed [sponge](../../../examples/sponge/Sponge.cu) also provides a reduced
modal model for fast repeated trials, including reinforcement learning.
The [Example Browser](../../../examples/README.md#deformable-demos) has
a separate modal solver and scenes ported from Bullet 3's
[DeformableDemo](https://github.com/bulletphysics/bullet3/tree/master/examples/DeformableDemo)
and [ReducedDeformableDemo](https://github.com/bulletphysics/bullet3/tree/master/examples/ReducedDeformableDemo).

> Agent exercise. Run the same compression and release with each material.
> Record the free node displacement, drift of pinned nodes, minimum signed
> volume and time per batch. Compare the reduced model with full FEM on a
> grasp, including any missed contact or slip.
