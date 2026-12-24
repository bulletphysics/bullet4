// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Optional sequential-impulse features for the batched PGS contact solver:
warm starting from the previous step's accumulated impulses, a split-impulse
(pseudo velocity) position correction, and linear damping.
See b4_GpuPgsContactSolverCUDA.h.
*/
#ifndef B4_PGS_SEQUENTIAL_IMPULSE_CUDA_H
#define B4_PGS_SEQUENTIAL_IMPULSE_CUDA_H

#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/solver_prelude.h"

namespace b4_cuda
{
struct PgsSiParams
{
	float dt, invDt;
	float baumgarte;       // fraction of the penetration beyond slop corrected per step
	float slop;            // allowed penetration
	float maxCorrection;   // cap on the correction speed
	float warmTolerance2;  // squared distance within which a point is the same as last step's
};

///	Per constraint, same index as the Constraint4.
struct PgsExtra
{
	float pseudoBias[4];
	float pseudoRambda[4];
};

struct PgsPseudoVelocity
{
	b4_cuFloat4 v, w;
};

///	A manifold kept for the next step's warm start.
struct PgsWarmEntry
{
	int bodyA, bodyB, childA, childB;
	b4_cuFloat4 pos[4];
	float impulse[4];
	float friction[2];
	int count, pad;
};

///	Sub-stepping: the contact geometry at the start of the step, so that the constraints can follow
///	the bodies between sub-steps.
struct PgsSubData
{
	b4_cuFloat4 rA[4], rB[4];  // contact point relative to each body's centre, at the start
	b4_cuFloat4 cA;            // friction centre relative to body A
	float w0[4];                // separation at the start
};

struct PgsStartBody
{
	b4_cuFloat4 pos, quat;
};

struct PgsSubParams
{
	float invDt, baumgarte, slop, maxCorrection;
	float drift, coeff;  // Bullet's positional bias, used without the split impulse
	int split, warm;
};

void PgsSaveStart(int numBodies, const b4_cuRigidBodyData_t* bodies, PgsStartBody* start, cudaStream_t stream);
void PgsSaveSub(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts,
				const Constraint4* constraints, const b4_cuRigidBodyData_t* bodies, PgsSubData* sub,
				cudaStream_t stream);
///	Moves the constraints with the bodies and refreshes their separation, bias and (without warm starting) impulses.
void PgsUpdateSub(int launchCount, int n, const int* gN, Constraint4* constraints, PgsExtra* extras,
				  const PgsSubData* sub, const PgsStartBody* start, const b4_cuRigidBodyData_t* bodies,
				  PgsSubParams p, cudaStream_t stream);

///	Split impulse: the pseudo bias from each point's separation, and the positional term removed from
///	the velocity solve's bias. n is the real count, gN the device count (or null).
void PgsPrepareSplit(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts, Constraint4* constraints,
					 PgsExtra* extras, PgsSiParams p, cudaStream_t stream);

///	Looks each constraint's manifold up in last step's cache and seeds its accumulated impulses.
void PgsWarmLookup(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts, Constraint4* constraints,
				   const PgsWarmEntry* prev, const int* table, int tableMask, PgsSiParams p, cudaStream_t stream);

///	Applies the seeded impulses to the body velocities, one colour of cells at a time.
void PgsWarmStartApply(int blocks, Body* bodies, Shape* shapes, Constraint4* constraints, int* gN, int* gOffsets,
					   int* batchSizes, int cellBatch, b4_cuInt4 nSplit, cudaStream_t stream);

///	One colour of the pseudo velocity sweep.
void PgsSolvePseudo(int blocks, Body* bodies, Shape* shapes, Constraint4* constraints, PgsExtra* extras,
					PgsPseudoVelocity* pseudo, int* gN, int* gOffsets, int* batchSizes, int cellBatch, b4_cuInt4 nSplit,
					cudaStream_t stream);

///	Caches this step's manifolds (table must be cleared to -1 first).
void PgsStoreWarm(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts,
				  const Constraint4* constraints, PgsWarmEntry* cache, int* table, int tableMask, cudaStream_t stream);

///	After integration: moves bodies by their pseudo velocities (if pseudo is non-null) and applies linear damping.
void PgsPostIntegrate(int numBodies, b4_cuRigidBodyData_t* bodies, const PgsPseudoVelocity* pseudo, float dt,
					  float linearDamping, cudaStream_t stream);

}  // namespace b4_cuda

#endif
