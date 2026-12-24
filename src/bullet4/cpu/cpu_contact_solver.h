// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's manifold solver: the sub-steps of b4_GpuPgsContactSolverCUDA's manifold model as Box3D solves its
contacts (solver.c, contact_solver_wide.inl).

  * The step's passes - the bodies prepared, the manifolds prepared, per sub-step the velocities, a warm start, push and
    relax passes over the contacts' colours and the positions, then restitution, the impulses stored and the bodies
    finalized - are stages of one parallel region (mmp_cpu::runStages), not a launch each.
  * A colour's manifolds are solved eight at a time, one per SIMD lane (AVX2 with the default x86-64-v3 build), from a
    copy of the constraints made for that: the colour's manifolds side by side, field by field, with their bodies'
    masses. The math is solveManifold's (RigidBody/kernels/b4_PgsManifoldKernelsCUDA.cu), lane by lane; a lane
    branches where it does by selecting. The overflow colour, whose manifolds share bodies, is solved by that
    function, in order.

  * Joints solved by the soft (PGS) joint solver are stages too, interleaved with the contact passes as the kernels
    interleave them (b4_GpuPgsContactSolverCUDA::stepManifold): each joint solve the bodies copied for the joints,
    each joint batch's cells colour by colour - a cell's joints batch after batch, as solveSoftJointCells' launches
    solve them - and the velocities copied back. So the results are those of the kernels.
  * B4_CPU_SOLVER_SCALAR=1 solves every colour as the overflow, by solveManifold: the stages' order with the kernels'
    arithmetic, so the results are the kernels' (B4_CPU_SOLVER_KERNELS=1) bit for bit, joints included.

It takes the settings of the default model - no split push, no friction anchors, no robots, only soft joints
(supports() and the caller's checks); otherwise the kernels run as on a GPU.
*/
#ifndef B4_CPU_CONTACT_SOLVER_H
#define B4_CPU_CONTACT_SOLVER_H

#include "bullet4/rigidbody/kernels/joint_solver_cuda.h"
#include "bullet4/rigidbody/kernels/pgs_manifold_kernels_cuda.h"
#include "cpu_joints.h"

namespace b4_cuda
{
namespace pgsmomentum
{
struct History;
}
}  // namespace b4_cuda

namespace b4_cpu
{
class ContactSolver
{
public:
	using JointBatch = b4_cpu::JointBatch;

	struct Step
	{
		b4_cuda::pgsmanifold::Params params;
		int subSteps;
		int pushIterations, relaxIterations;
		int restitutionIterations;  //	0: no restitution pass
		int numBodies;
		const int* list;  //	the bodies that move, list[0 .. numListed) (null: every body)
		int numListed;
		b4_cuRigidBodyData* bodies;
		b4_cuda::pgsmanifold::BodyMass* masses;
		b4_cuda::pgsmanifold::BodyState* states;
		//	prepareBodies' (first, of prepareList[0 .. numPrepare), or of every body with none) and finalizeBodies' (last,
		//	of list) passes, as stages too
		b4_cuInertiaData* inertias;
		const b4_cuFloat4* localAabbs;
		const int* prepareList;
		int numPrepare;
		//	The manifolds, in colours, and what prepareContacts and storeImpulses take: the stages prepare them (the
		//	overflow's to constraints, the others' eight at a time, see the .cpp), cache them for the next step
		//	(nextWarm, nextKeys) and keep their impulses (impulses), by their slots - their places in the
		//	determinism-sorted order (sortedSlots).
		const b4_cuContact4Data* contacts;  //	in the determinism-sorted order, their slots (m_unused1) their indices
		const int* order;                    //	per place in colour order, the contact
		const b4_cuda::pgsmanifold::WarmContact* prevWarm;
		const unsigned long long* prevKeys;
		const int* prevOrder;
		const b4_cuda::pgsmanifold::WarmImpulse* prevImpulses;
		int numPrev;
		b4_cuda::pgsmanifold::WarmContact* nextWarm;
		unsigned long long* nextKeys;
		b4_cuda::pgsmanifold::WarmImpulse* impulses;
		b4_cuda::pgsmanifold::ContactConstraint* constraints;  //	by place in colour order; the overflow's are used
		const int* colourOffsets;  //	numColours + 1: colour c is order [colourOffsets[c], colourOffsets[c + 1])
		int numColours;            //	the last one the overflow; 0: no contacts
		//	The joints (numJointBatches 0: none), and how a sub-step interleaves them with the contact passes: a warm
		//	start, pushCount biased solves - each followed by a contact push where contactPushCount spreads them - the
		//	positions, then relaxCount solves without bias, each after a contact relax spread so too; with restitution,
		//	sweeps of its passes, each followed by a joint solve. A solve copies the bodies to jointBodies (all, or the
		//	two of singleBodyA and B), solves the batches whose iterations it is one of, and copies the velocities back.
		//	(The caller prepared the bodies, numPrepare 0, and the joints.)
		const JointBatch* jointBatches;
		int numJointBatches;
		b4_cuRigidBodyData* jointBodies;
		const b4_cuda::joint::BodyInertia* jointInertias;
		int pushCount, relaxCount, contactPushCount, contactRelaxCount, sweeps;
		float jointBiasRate, jointMassScale, jointImpulseScale;  //	the biased solves' softness
		int singleBodyA, singleBodyB;
		//	Every manifold solved one by one, by solveManifold, as B4_CPU_SOLVER_SCALAR=1 does: for the settings the
		//	eight-lane path leaves out (supports() false - per-body properties, split push, friction anchors, restitution
		//	propagation, per-triangle tangent velocities), which then still run as stages on the CPU's colours instead of
		//	as the kernels.
		bool scalar;
		//	Options::nesterov's projected momentum (b4_cuda::pgsmomentum), per manifold in colour order: as the kernels'
		//	sweeps, before a sub-step's push or relax sweep from the second on (of at least three), the impulses
		//	extrapolated and their change applied by a warm start pass; one manifold at a time (as scalar). null: none.
		b4_cuda::pgsmomentum::History* history;
	};

	ContactSolver();
	~ContactSolver();
	ContactSolver(const ContactSolver&) = delete;
	ContactSolver& operator=(const ContactSolver&) = delete;
	//	Whether the step's parameters are ones solve() handles (with joints, the normal impulses' sums deferred).
	static bool supports(const b4_cuda::pgsmanifold::Params& p);
	void solve(const Step& step);

	struct Data;  //	(b4_CpuContactSolver.cpp)

private:
	Data* m_data;
};
}  // namespace b4_cpu

#endif  //B4_CPU_CONTACT_SOLVER_H
