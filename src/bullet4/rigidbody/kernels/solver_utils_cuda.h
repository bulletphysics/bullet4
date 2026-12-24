// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solverUtils.cl
Originally written by Erwin Coumans.

This is the "split impulse" / Jacobi solver. Note that it redefines several
helpers the other solver files also define, with different sign conventions and
an extra per-body constraint count:

  setLinearAndAngular  ->  setLinearAndAngularSplit  (opposite signs)
  calcJacCoeff         ->  calcJacCoeffSplit         (scaled by countA/countB)
  b4_cuSetConstraint4       ->  setConstraint4Split

so those keep distinct names here rather than shadowing the shared prelude.
*/
#ifndef B4_SOLVER_UTILS_CUDA_H
#define B4_SOLVER_UTILS_CUDA_H

#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/solver_prelude.h"

namespace b4_cuda
{
void CountBodiesKernel(int blocks, int blockSize, struct b4_cuContact4Data* manifoldPtr, unsigned int* bodyCount,
					   b4_cuInt2* contactConstraintOffsets, int numContactManifolds, int fixedBodyIndex,
					   cudaStream_t stream = 0);

void ClearVelocitiesKernel(int blocks, int blockSize, b4_cuFloat4* linearVelocities, b4_cuFloat4* angularVelocities,
						   int numSplitBodies, cudaStream_t stream = 0);

void AverageVelocitiesKernel(int blocks, int blockSize, Body* gBodies, int* offsetSplitBodies,
							 const unsigned int* bodyCount, b4_cuFloat4* deltaLinearVelocities,
							 b4_cuFloat4* deltaAngularVelocities, int numBodies, cudaStream_t stream = 0);

void SolveContactJacobiKernel(int blocks, int blockSize, Constraint4* gConstraints, Body* gBodies, Shape* gShapes,
							  b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
							  b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities, float deltaTime,
							  float positionDrift, float positionConstraintCoeff, int fixedBodyIndex,
							  int numManifolds, cudaStream_t stream = 0);

void SolveFrictionJacobiKernel(int blocks, int blockSize, Constraint4* gConstraints, Body* gBodies, Shape* gShapes,
							   b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
							   b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities, float deltaTime,
							   float positionDrift, float positionConstraintCoeff, int fixedBodyIndex,
							   int numManifolds, cudaStream_t stream = 0);

void UpdateBodyVelocitiesKernel(int blocks, int blockSize, Body* gBodies, int* offsetSplitBodies,
								const unsigned int* bodyCount, b4_cuFloat4* deltaLinearVelocities,
								b4_cuFloat4* deltaAngularVelocities, int numBodies, cudaStream_t stream = 0);

void ContactToConstraintSplitKernel(int blocks, int blockSize, const struct b4_cuContact4Data* gContact,
									const Body* gBodies, const Shape* gShapes, Constraint4* gConstraintOut,
									const unsigned int* bodyCount, int nContacts, float dt, float positionDrift,
									float positionConstraintCoeff, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_SOLVER_UTILS_CUDA_H
