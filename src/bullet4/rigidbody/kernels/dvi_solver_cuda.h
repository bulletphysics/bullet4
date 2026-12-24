// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_DVI_KERNELS_CUDA_H
#define B4_DVI_KERNELS_CUDA_H

#include "bullet4/rigidbody/kernels/joint_solver_cuda.h"
#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"

namespace b4_cuda { namespace dvi {

struct Velocity { b4_cuFloat4 linear, angular; };
struct Row
{
	b4_cuFloat4 linear, angularA, angularB;
	b4_cuFloat4 massLinearA, massLinearB, massAngularA, massAngularB;
	int a, b, active, motor;
	float rhs, diagonal, impulse, lower, upper;
	float bias; // rhs minus J*v at conversion: rhs can be refreshed for new velocities without re-linearizing
};

// Topology-only schedule. Offsets are HOST pointers used only by launch wrappers;
// indices are DEVICE pointers used by kernels. A stream boundary between levels
// provides the global dependency barrier for factorization and colored scatter.
struct Schedule
{
	int levels;
	const int* hostOffsets;
	const int* indices;
};

// CSR lower triangle (diagonal last), plus CSC indices into that same storage.
// Row map converts elimination order to the original joint rows (six per joint).
// R is the precision of the factorization, A^-1 and the solves: double by default, float for speed on GPUs
// whose FP64 is a fraction of FP32 (every consumer part).
template<class R> struct SparseT
{
	int islands, rows, nonzeros;
	const int *islandStarts, *rowMap, *rowPtr, *columns, *entryRows;
	const int *colPtr, *colSlots;
	R *factor, *diagonal, *solution;
	// Dense A^-1 per island (symmetric, row-major, n*n doubles at invOffset[island]; -1: none, use the
	// parallel tiled triangular solve). Small islands retain the parallel mat-vec.
	const int* invOffset;
	// Shared storage: small-island A^-1, then each large node's unit-L^-1
	// tile (n*n, row-major) and n reciprocal diagonal entries.
	R* inverse;
	int maxDense;
	// Static per-island lists for the motor iterations: the hinge/slider joints, their dynamic bodies,
	// and for each motor its two bodies as island-local indices (-1: static). Islands with few enough
	// of both (localOk) keep their velocity increments in shared memory.
	const int *motorStart, *motorJoint, *motorBody, *bodyStart, *bodyList, *localOk;
	// jointLocal: 2 per joint (bodies A, B) as island-local indices. localOk bit 0: the island has <= 64 dynamic
	// bodies (velocity increments fit in shared memory); bit 1: also <= 32 motors (one thread each).
	const int* jointLocal;
	int maxLocalBodies;
	int maxFusedRows; // > 0: every island fits the fused kernel (<= 64 bilateral rows, <= 64 bodies, <= 32 motors, dense A^-1)
	int largeIslands, largeBodies;
	// Work-queue counter and release/acquire readiness flags, one per supernode.
	int *workCounter, *rowReady;
	int largeBlocks;
	const int *blockStarts, *rowBlock, *blockInverseOffset, *forwardBlocks, *backwardBlocks;
	const int *forwardDepOffsets, *forwardDeps, *backwardDepOffsets, *backwardDeps;
	const int* largeBodyList;
	// factorLevels groups supernodes, factorEntries their whole lower panels.
	Schedule factorLevels, factorEntries, scatterColors;
};


void predict(int n, joint::b4_RigidBodyCL* bodies, joint::BodyInertia* inertias,
	b4_cuFloat4 gravity, float dt, cudaStream_t stream);
// Joint routing keeps a canonical device array; gather/scatter retain live
// motor targets and solver-generated breaking flags without host readbacks.
void copyJointSubset(int n, const int* indices, joint::b4_GpuGenericConstraint* all,
	joint::b4_GpuGenericConstraint* subset, bool scatter, cudaStream_t stream);
void advancePoses(int n, joint::b4_RigidBodyCL* bodies, float dt, float angularDamping, cudaStream_t stream);
// Block Gauss-Seidel coupling: remove this group's old velocity contribution,
// save its new input, then record the replacement contribution after solving.
void beginJointGroup(int n, joint::b4_RigidBodyCL* bodies, const Velocity* correction,
	Velocity* input, cudaStream_t stream);
void endJointGroup(int n, const joint::b4_RigidBodyCL* bodies, const Velocity* input,
	Velocity* correction, cudaStream_t stream);
void jointLayout(int n, const joint::b4_GpuGenericConstraint* joints,
	unsigned int* counts, unsigned int* offsets, cudaStream_t stream);
void convertJoints(int n, joint::b4_SolverConstraint* source,
	const joint::b4_GpuGenericConstraint* joints, const joint::b4_RigidBodyCL* bodies,
	Row* rows, int* degree, cudaStream_t stream);
void prepareContacts(int n, const b4_cuContact4Data* contacts,
	const joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
	Row* rows, float* friction, int* degree, float dt,
	b4_GpuDviSolverCUDA::Settings settings, cudaStream_t stream);
template<class R> void factorJoints(SparseT<R> sparse, const Row* rows, float regularization, cudaStream_t stream);
// Same linearization and factorization, new body velocities: rhs = bias + J v, impulses cleared.
void refreshJointRows(int n, Row* rows, const joint::b4_RigidBodyCL* bodies, bool keepImpulses, cudaStream_t stream);
// Motor Jacobi iterations for every island in one launch (block per island), instead of three
// kernel nodes per iteration. delta is scratch with one float per joint.
template<class R> void iterateMotors(SparseT<R> sparse, Row* rows, float* delta, const int* degree, const Velocity* bilateral,
	const Velocity* contacts, Velocity* motors, b4_GpuDviSolverCUDA::Settings settings, cudaStream_t stream);
template<class R> void solveJoints(SparseT<R> sparse, Row* rows, const Velocity* unilateral,
	const Velocity* motors, cudaStream_t stream);
// Bilateral solve followed by the scatter of the joint impulses into per-body velocity increments, one
// block per island: no global atomics (islands share no dynamic body) and no zero-fill pass; every
// dynamic body of every island is overwritten.
// The whole coupling loop of a joint-only solve (no contacts) in one launch, one block per island:
// motor iterations, bilateral solve with the island's dense A^-1 and the scatter, repeated
// couplingIterations times with every velocity increment, row and A^-1 held on chip. Memory traffic per
// call is one read of each, not one per sweep.
template<class R> void solveJointsFused(SparseT<R> sparse, Row* rows, const int* degree, Velocity* bilateral, Velocity* motors,
	b4_GpuDviSolverCUDA::Settings settings, bool hasMotors, cudaStream_t stream);
template<class R> void solveAndScatterJoints(SparseT<R> sparse, Row* rows, const Velocity* unilateral, const Velocity* motors,
	Velocity* bilateral, cudaStream_t stream);
void scatter(int n, const Row* rows, Velocity* velocity, cudaStream_t stream);
template<class R> void scatterBilateral(SparseT<R> sparse, const Row* rows, Velocity* velocity, cudaStream_t stream);
void scatterMotors(int n, const Row* rows, Velocity* velocity, cudaStream_t stream);
void projectContacts(int n, Row* rows, const float* friction, const int* degree,
	const Velocity* bilateral, const Velocity* contacts, const Velocity* motors,
	b4_GpuDviSolverCUDA::Settings settings, cudaStream_t stream);
void projectMotors(int n, Row* rows, const int* degree, const Velocity* bilateral,
	const Velocity* contacts, const Velocity* motors,
	b4_GpuDviSolverCUDA::Settings settings, cudaStream_t stream);
void finish(int n, joint::b4_RigidBodyCL* bodies, const Velocity* bilateral,
	const Velocity* contacts, const Velocity* motors, float dt, cudaStream_t stream);
void breakJoints(int n, const Row* rows, joint::b4_GpuGenericConstraint* joints, cudaStream_t stream);

// Euclidean projection on {n >= 0, ||t|| <= mu*n}. A shared scalar
// preconditioner per cone preserves the convex QP's stationarity conditions.
B4_CUDA_HD b4_cuFloat4 projectCone(b4_cuFloat4 x, float mu)
{
	const float t = sqrtf(x.y*x.y + x.z*x.z);
	if (mu <= 0.f) return b4_cuMakeFloat4(fmaxf(x.x, 0.f), 0.f, 0.f);
	if (x.x >= 0.f && t <= mu*x.x) return x;
	if (x.x + mu*t <= 0.f) return b4_cuMakeFloat4(0.f, 0.f, 0.f);
	const float normal = (x.x + mu*t) / (1.f + mu*mu);
	const float scale = t > 0.f ? mu*normal/t : 0.f;
	return b4_cuMakeFloat4(normal, scale*x.y, scale*x.z);
}

} }
#endif
