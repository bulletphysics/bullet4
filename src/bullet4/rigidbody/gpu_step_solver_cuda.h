// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A pluggable replacement for the tail of b4_GpuRigidBodyPipelineCUDA::stepSimulation.

The pipeline always runs collision detection (AABBs, broadphase, narrowphase).
Except for its built-in DVI solver, it runs the joint solver itself.
Explicit per-joint assignments couple velocity-only backends in DVI/PGS steps
or inside the PGS manifold model's substeps; custom whole-step solvers cannot use that path.
See b4_GpuJointSolverCUDA.h for velocity-only backends that can participate.
What comes after - solving the contacts and advancing the
bodies by the time step - is done by the installed step solver. By default that is
no step solver at all: Bullet's batched PGS solver steps the bodies itself, with
its manifold model unless that is cleared:

    pipeline.setSolverType(B4_SOLVER_PGS);  // PGS (the default)
    pipeline.setStepSolver(&mySolver);      // or any b4_GpuStepSolverCUDA
    pipeline.stepSimulation(dt);            // collision, joints, then mySolver

A step solver receives device pointers only and runs on the pipeline's stream.
It owns the velocity and position update, so it can sub-step, warm start from
previous steps, or integrate however it likes, as long as it leaves the
b4_RigidBodyData records at the end-of-step state.
*/
#ifndef B4_GPU_STEP_SOLVER_CUDA_H
#define B4_GPU_STEP_SOLVER_CUDA_H

#include <cuda_runtime.h>

struct b4_RigidBodyData;
struct b4_InertiaData;
struct b4_Contact4;

struct b4_GpuStepSolverArgsCUDA
{
	int numBodies;
	b4_RigidBodyData* bodies;    // positions, orientations, velocities; updated in place
	b4_InertiaData* inertias;
	int numContacts;
	b4_Contact4* contacts;       // this step's narrowphase output, sorted for determinism if enabled
	//	The contact count on the device (at most numContacts, which is then a
	//	capacity: the launches' width), or 0 for numContacts. The manifold model
	//	and primal Newton accept this count.
	const int* gNumContacts = nullptr;
	int static0Index;           // the pipeline's static body index, for the batcher
	const struct b4_Aabb* localAabbs;  // local-space AABB per collidable (indexed by m_collidableIdx), or 0
	const int* collidableFlags = nullptr;  // B4_COLLIDABLE_* bits per collidable (indexed the same), or 0
	float gravity[3];
	float timeStep;
	cudaStream_t stream;
	//	The contacts are in the determinism sort's order - by (bodyA, bodyB) as
	//	the raw signed fields - which a solver may rely on (a warm start cache
	//	then needs no sorting of its own).
	bool contactsSortedByBodies = false;
	//	The bodies that can move this step (b4_GpuActiveBodiesCUDA), or 0 for all:
	//	bodyList[0 .. *gNumListed), the count on the device only. The others are static and as
	//	the last step left them, so a solver may leave its state of them as it is; unless
	//	prepareAll (it does not know what changed since the last step: prepare every body).
	const int* bodyList = nullptr;
	const int* gNumListed = nullptr;
	bool prepareAll = true;
	// Joint position-error correction: zero for a relaxation pass.
	// Motor target velocities and impulse limits are unaffected.
	float jointBiasScale = 1.f;
	// Prepared sub-step iteration schedule. -1 prepares the frame, -2 warm-starts; >=0
	// advances one interleaved iteration. Zero count selects the legacy callback.
	// Within a sub-step: poses are those of this joint solver's previous call (only velocities changed since),
	// so a solver may reuse its linearization and factorization and refresh just the right-hand sides.
	bool jointGeometryUnchanged = false;
	int jointIteration = 0;
	int jointIterationCount = 0;
	bool jointWarmStarting = true;
	float jointBiasRate = 0.f;
	float jointMassScale = 1.f;
	float jointImpulseScale = 0.f;
	float angularDamping = 1.f;
};

class b4_GpuStepSolverCUDA
{
public:
	virtual ~b4_GpuStepSolverCUDA() {}

	virtual const char* getName() const = 0;

	///	Solve this step's contacts and advance every body by args.timeStep.
	virtual void solveAndIntegrate(const b4_GpuStepSolverArgsCUDA& args) = 0;

	///	Forget anything carried between steps (e.g. warm-start impulses), for
	///	when bodies are teleported or the solver is switched in mid-run.
	virtual void reset() {}
};

#endif  //B4_GPU_STEP_SOLVER_CUDA_H
