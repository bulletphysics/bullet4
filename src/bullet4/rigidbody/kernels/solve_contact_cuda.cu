// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solveContact.cl
Originally written by Takahiro Harada (AMD).
*/
#include "solve_contact_cuda.h"
#include <cassert>
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
const int kSolveWidth = B4_SOLVER_BATCH_WG_SIZE;

__device__ void solveContact(Constraint4* cs, b4_cuFloat4 posA, b4_cuFloat4* linVelA, b4_cuFloat4* angVelA, float invMassA,
							 Matrix3x3 invInertiaA, b4_cuFloat4 posB, b4_cuFloat4* linVelB, b4_cuFloat4* angVelB,
							 float invMassB, Matrix3x3 invInertiaB)
{
	float minRambdaDt = 0;
	float maxRambdaDt = FLT_MAX;

#pragma unroll
	for (int ic = 0; ic < 4; ic++)
	{
		if (cs->m_jacCoeffInv[ic] == 0.f) continue;

		b4_cuFloat4 angular0, angular1, linear;
		b4_cuFloat4 r0 = cs->m_worldPos[ic] - posA;
		b4_cuFloat4 r1 = cs->m_worldPos[ic] - posB;
		setLinearAndAngular(-cs->m_linear, r0, r1, &linear, &angular0, &angular1);

		float rambdaDt = calcRelVel(cs->m_linear, -cs->m_linear, angular0, angular1, *linVelA, *angVelA, *linVelB,
									*angVelB) +
						 cs->m_b[ic];
		rambdaDt *= cs->m_jacCoeffInv[ic];

		{
			float prevSum = cs->m_appliedRambdaDt[ic];
			float updated = prevSum;
			updated += rambdaDt;
			updated = max2(updated, minRambdaDt);
			updated = min2(updated, maxRambdaDt);
			rambdaDt = updated - prevSum;
			cs->m_appliedRambdaDt[ic] = updated;
		}

		b4_cuFloat4 linImp0 = invMassA * linear * rambdaDt;
		b4_cuFloat4 linImp1 = invMassB * (-linear) * rambdaDt;
		b4_cuFloat4 angImp0 = b4_cuMtMul1(invInertiaA, angular0) * rambdaDt;
		b4_cuFloat4 angImp1 = b4_cuMtMul1(invInertiaB, angular1) * rambdaDt;

		*linVelA += linImp0;
		*angVelA += angImp0;
		*linVelB += linImp1;
		*angVelB += angImp1;
	}
}

__device__ void solveContactConstraint(Body* gBodies, Shape* gShapes, Constraint4* gConstraint)
{
	// Keep the manifold in registers across the point solves; only accumulated
	// impulses change, so the remaining constraint data need not be written back.
	Constraint4 local = *gConstraint;
	Constraint4* ldsCs = &local;
	int aIdx = ldsCs[0].m_bodyA;
	int bIdx = ldsCs[0].m_bodyB;

	b4_cuFloat4 posA = gBodies[aIdx].m_pos;
	b4_cuFloat4 linVelA = gBodies[aIdx].m_linVel;
	b4_cuFloat4 angVelA = gBodies[aIdx].m_angVel;
	float invMassA = gBodies[aIdx].m_invMass;
	Matrix3x3 invInertiaA = gShapes[aIdx].m_invInertia;

	b4_cuFloat4 posB = gBodies[bIdx].m_pos;
	b4_cuFloat4 linVelB = gBodies[bIdx].m_linVel;
	b4_cuFloat4 angVelB = gBodies[bIdx].m_angVel;
	float invMassB = gBodies[bIdx].m_invMass;
	Matrix3x3 invInertiaB = gShapes[bIdx].m_invInertia;

	solveContact(ldsCs, posA, &linVelA, &angVelA, invMassA, invInertiaA, posB, &linVelB, &angVelB, invMassB,
				 invInertiaB);

#pragma unroll
	for (int i = 0; i < 4; ++i)
		gConstraint->m_appliedRambdaDt[i] = ldsCs->m_appliedRambdaDt[i];

	if (gBodies[aIdx].m_invMass)
	{
		gBodies[aIdx].m_linVel = linVelA;
		gBodies[aIdx].m_angVel = angVelA;
	}
	else
	{
		gBodies[aIdx].m_linVel = b4_cuMakeFloat4(0, 0, 0, 0);
		gBodies[aIdx].m_angVel = b4_cuMakeFloat4(0, 0, 0, 0);
	}
	if (gBodies[bIdx].m_invMass)
	{
		gBodies[bIdx].m_linVel = linVelB;
		gBodies[bIdx].m_angVel = angVelB;
	}
	else
	{
		gBodies[bIdx].m_linVel = b4_cuMakeFloat4(0, 0, 0, 0);
		gBodies[bIdx].m_angVel = b4_cuMakeFloat4(0, 0, 0, 0);
	}
}

__global__ __launch_bounds__(kSolveWidth) void batchSolveKernelContactImpl(Body* gBodies, Shape* gShapes,
																	   Constraint4* gConstraints, int* gN,
																	   int* gOffsets, int* batchSizes, int maxBatch1,
																	   int cellBatch, b4_cuInt4 nSplit)
{
	// Each warp owns a cell. Cells of the same colour are independent;
	// only lanes solving successive batches of one cell need to synchronize.
	int lIdx = threadIdx.x;
	int wgIdx = blockIdx.x;
	if (wgIdx >= nSplit.x * nSplit.y * nSplit.z / 8)
		return;

	int zIdx = (wgIdx / ((nSplit.x * nSplit.y) / 4)) * 2 + ((cellBatch & 4) >> 2);
	int remain = (wgIdx % ((nSplit.x * nSplit.y) / 4));
	int yIdx = (remain / (nSplit.x / 2)) * 2 + ((cellBatch & 2) >> 1);
	int xIdx = (remain % (nSplit.x / 2)) * 2 + (cellBatch & 1);
	int cellIdx = xIdx + yIdx * nSplit.x + zIdx * (nSplit.x * nSplit.y);

	if (gN[cellIdx] == 0)
		return;

	int maxBatch = batchSizes[cellIdx];

	const int start = gOffsets[cellIdx];
	const int end = start + gN[cellIdx];

	int idx = start + lIdx;
	for (int batch = 0; batch < maxBatch; ++batch)
	{
		for (; idx < end && gConstraints[idx].m_batchIdx == batch; idx += kSolveWidth)
			solveContactConstraint(gBodies, gShapes, &gConstraints[idx]);
		// Publish the body velocities before the next batch reads them.
		__syncwarp();
	}
}

__global__ void solveSingleContactKernelImpl(Body* gBodies, Shape* gShapes, Constraint4* gConstraints, int cellIdx,
											 int batchOffset, int numConstraintsInBatch)
{
	int index = get_global_id(0);
	if (index < numConstraintsInBatch)
	{
		int idx = batchOffset + index;
		solveContactConstraint(gBodies, gShapes, &gConstraints[idx]);
	}
}

}  // namespace

void BatchSolveKernelContact(int blocks, int blockSize, Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
							 int* gN, int* gOffsets, int* batchSizes, int maxBatch1, int cellBatch, b4_cuInt4 nSplit,
							 cudaStream_t stream)
{
	assert(blockSize == kSolveWidth);
	B4_LAUNCH_COOP(batchSolveKernelContactImpl, blocks, blockSize, 0, stream)(gBodies, gShapes, gConstraints, gN, gOffsets,
																  batchSizes, maxBatch1, cellBatch, nSplit);
}

void solveSingleContactKernel(int blocks, int blockSize, Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
							  int cellIdx, int batchOffset, int numConstraintsInBatch, cudaStream_t stream)
{
	B4_LAUNCH(solveSingleContactKernelImpl, blocks, blockSize, 0, stream)(gBodies, gShapes, gConstraints, cellIdx,
																   batchOffset, numConstraintsInBatch);
}

}  // namespace b4_cuda
