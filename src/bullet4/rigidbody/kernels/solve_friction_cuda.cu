// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solveFriction.cl
Originally written by Takahiro Harada (AMD).
*/
#include "solve_friction_cuda.h"
#include <cassert>
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
const int kSolveWidth = B4_SOLVER_BATCH_WG_SIZE;

__device__ void solveFrictionConstraint(Body* gBodies, Shape* gShapes, Constraint4* gConstraint)
{
	// Keep the manifold in registers across the point solves; only accumulated
	// impulses change, so the remaining constraint data need not be written back.
	Constraint4 local = *gConstraint;
	Constraint4* ldsCs = &local;
	float frictionCoeff = ldsCs[0].m_linear.w;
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

	{
		float maxRambdaDt[4] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
		float minRambdaDt[4] = {0.f, 0.f, 0.f, 0.f};

		float sum = 0;
		for (int j = 0; j < 4; j++)
		{
			sum += ldsCs[0].m_appliedRambdaDt[j];
		}
		for (int j = 0; j < 4; j++)
		{
			maxRambdaDt[j] = frictionCoeff * sum;
			minRambdaDt[j] = -maxRambdaDt[j];
		}

		{
			Constraint4* cs = ldsCs;

			if (cs->m_fJacCoeffInv[0] == 0 && cs->m_fJacCoeffInv[0] == 0) return;
			const b4_cuFloat4 center = cs->m_center;

			b4_cuFloat4 n = -cs->m_linear;

			b4_cuFloat4 tangent[2];
			btPlaneSpace1(&n, &tangent[0], &tangent[1]);
			b4_cuFloat4 angular0, angular1, linear;
			b4_cuFloat4 r0 = center - posA;
			b4_cuFloat4 r1 = center - posB;
			for (int i = 0; i < 2; i++)
			{
				setLinearAndAngular(tangent[i], r0, r1, &linear, &angular0, &angular1);
				float rambdaDt = calcRelVel(linear, -linear, angular0, angular1, linVelA, angVelA, linVelB, angVelB);
				rambdaDt *= cs->m_fJacCoeffInv[i];

				{
					float prevSum = cs->m_fAppliedRambdaDt[i];
					float updated = prevSum;
					updated += rambdaDt;
					updated = max2(updated, minRambdaDt[i]);
					updated = min2(updated, maxRambdaDt[i]);
					rambdaDt = updated - prevSum;
					cs->m_fAppliedRambdaDt[i] = updated;
				}

				b4_cuFloat4 linImp0 = invMassA * linear * rambdaDt;
				b4_cuFloat4 linImp1 = invMassB * (-linear) * rambdaDt;
				b4_cuFloat4 angImp0 = b4_cuMtMul1(invInertiaA, angular0) * rambdaDt;
				b4_cuFloat4 angImp1 = b4_cuMtMul1(invInertiaB, angular1) * rambdaDt;

				linVelA += linImp0;
				angVelA += angImp0;
				linVelB += linImp1;
				angVelB += angImp1;
			}
			{  //	angular damping for point constraint
				b4_cuFloat4 ab = normalize3(posB - posA);
				b4_cuFloat4 ac = normalize3(center - posA);
				if (dot3F4(ab, ac) > 0.95f || (invMassA == 0.f || invMassB == 0.f))
				{
					float angNA = dot3F4(n, angVelA);
					float angNB = dot3F4(n, angVelB);

					angVelA -= (angNA * 0.1f) * n;
					angVelB -= (angNB * 0.1f) * n;
				}
			}
		}
	}

#pragma unroll
	for (int i = 0; i < 2; ++i)
		gConstraint->m_fAppliedRambdaDt[i] = ldsCs->m_fAppliedRambdaDt[i];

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

__global__ __launch_bounds__(kSolveWidth) void batchSolveKernelFrictionImpl(Body* gBodies, Shape* gShapes,
																		Constraint4* gConstraints, int* gN,
																		int* gOffsets, int* batchSizes,
																		int maxBatch1, int cellBatch, b4_cuInt4 nSplit)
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
			solveFrictionConstraint(gBodies, gShapes, &gConstraints[idx]);
		// Publish the body velocities before the next batch reads them.
		__syncwarp();
	}
}

__global__ void solveSingleFrictionKernelImpl(Body* gBodies, Shape* gShapes, Constraint4* gConstraints, int cellIdx,
											  int batchOffset, int numConstraintsInBatch)
{
	int index = get_global_id(0);
	if (index < numConstraintsInBatch)
	{
		int idx = batchOffset + index;

		solveFrictionConstraint(gBodies, gShapes, &gConstraints[idx]);
	}
}

}  // namespace

void BatchSolveKernelFriction(int blocks, int blockSize, Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
							  int* gN, int* gOffsets, int* batchSizes, int maxBatch1, int cellBatch, b4_cuInt4 nSplit,
							  cudaStream_t stream)
{
	assert(blockSize == kSolveWidth);
	B4_LAUNCH_COOP(batchSolveKernelFrictionImpl, blocks, blockSize, 0, stream)(gBodies, gShapes, gConstraints, gN, gOffsets,
																   batchSizes, maxBatch1, cellBatch, nSplit);
}

void solveSingleFrictionKernel(int blocks, int blockSize, Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
							   int cellIdx, int batchOffset, int numConstraintsInBatch, cudaStream_t stream)
{
	B4_LAUNCH(solveSingleFrictionKernelImpl, blocks, blockSize, 0, stream)(gBodies, gShapes, gConstraints, cellIdx,
																	batchOffset, numConstraintsInBatch);
}

}  // namespace b4_cuda
