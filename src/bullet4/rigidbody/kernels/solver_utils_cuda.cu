// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solverUtils.cl
Originally written by Erwin Coumans.
*/
#include "solver_utils_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
#define GET_GLOBAL_IDX get_global_id(0)
#define WG_SIZE B4_SOLVER_WG_SIZE
#define AtomInc1(x, out) out = atom_inc(&(x))

__global__ void countBodiesKernelImpl(struct b4_cuContact4Data* manifoldPtr, unsigned int* bodyCount,
									  b4_cuInt2* contactConstraintOffsets, int numContactManifolds, int fixedBodyIndex)
{
	int i = GET_GLOBAL_IDX;

	//	PORTING NOTE: the original places barrier(CLK_GLOBAL_MEM_FENCE) between
	//	the two atomics, inside `if (i < numContactManifolds)`. A work-group
	//	barrier that only some work items reach is undefined; in CUDA it
	//	deadlocks whenever numContactManifolds is not a multiple of the block
	//	size. The two atomics are independent, so the barrier is hoisted out of
	//	the branch here - same result, well defined.
	if (i < numContactManifolds)
	{
		int pa = manifoldPtr[i].m_bodyAPtrAndSignBit;
		bool isFixedA = (pa < 0) || (pa == fixedBodyIndex);
		int bodyIndexA = abs(pa);
		if (!isFixedA)
		{
			AtomInc1(bodyCount[bodyIndexA], contactConstraintOffsets[i].x);
		}
	}
	__syncthreads();
	if (i < numContactManifolds)
	{
		int pb = manifoldPtr[i].m_bodyBPtrAndSignBit;
		bool isFixedB = (pb < 0) || (pb == fixedBodyIndex);
		int bodyIndexB = abs(pb);
		if (!isFixedB)
		{
			AtomInc1(bodyCount[bodyIndexB], contactConstraintOffsets[i].y);
		}
	}
}

__global__ void clearVelocitiesKernelImpl(b4_cuFloat4* linearVelocities, b4_cuFloat4* angularVelocities,
										  int numSplitBodies)
{
	int i = GET_GLOBAL_IDX;

	if (i < numSplitBodies)
	{
		linearVelocities[i] = b4_cuMakeFloat4(0, 0, 0, 0);
		angularVelocities[i] = b4_cuMakeFloat4(0, 0, 0, 0);
	}
}

__global__ void averageVelocitiesKernelImpl(Body* gBodies, int* offsetSplitBodies, const unsigned int* bodyCount,
											b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities,
											int numBodies)
{
	int i = GET_GLOBAL_IDX;
	if (i < numBodies)
	{
		if (gBodies[i].m_invMass)
		{
			int bodyOffset = offsetSplitBodies[i];
			int count = bodyCount[i];
			float factor = 1.f / ((float)count);
			b4_cuFloat4 averageLinVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
			b4_cuFloat4 averageAngVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);

			for (int j = 0; j < count; j++)
			{
				averageLinVel += deltaLinearVelocities[bodyOffset + j] * factor;
				averageAngVel += deltaAngularVelocities[bodyOffset + j] * factor;
			}

			for (int j = 0; j < count; j++)
			{
				deltaLinearVelocities[bodyOffset + j] = averageLinVel;
				deltaAngularVelocities[bodyOffset + j] = averageAngVel;
			}

		}  //bodies[i].m_invMass
	}      //i<numBodies
}

//	Opposite sign convention to the shared prelude's setLinearAndAngular.
__device__ void setLinearAndAngularSplit(b4_cuFloat4 n, b4_cuFloat4 r0, b4_cuFloat4 r1, b4_cuFloat4* linear, b4_cuFloat4* angular0,
										 b4_cuFloat4* angular1)
{
	*linear = b4_cuMakeFloat4(n.x, n.y, n.z, 0.f);
	*angular0 = cross3(r0, n);
	*angular1 = -cross3(r1, n);
}

//	Scaled by the number of constraints touching each body, which is what makes
//	the Jacobi split-impulse iteration converge.
__device__ float calcJacCoeffSplit(const b4_cuFloat4 linear0, const b4_cuFloat4 linear1, const b4_cuFloat4 angular0,
								   const b4_cuFloat4 angular1, float invMass0, const Matrix3x3* invInertia0,
								   float invMass1, const Matrix3x3* invInertia1, float countA, float countB)
{
	//	linear0,1 are normlized
	float jmj0 = invMass0;
	float jmj1 = dot3F4(b4_cuMtMul3(angular0, *invInertia0), angular0);
	float jmj2 = invMass1;
	float jmj3 = dot3F4(b4_cuMtMul3(angular1, *invInertia1), angular1);
	return -1.f / ((jmj0 + jmj1) * countA + (jmj2 + jmj3) * countB);
}

__device__ void solveContactSplit(Constraint4* cs, b4_cuFloat4 posA, b4_cuFloat4* linVelA, b4_cuFloat4* angVelA,
								  float invMassA, Matrix3x3 invInertiaA, b4_cuFloat4 posB, b4_cuFloat4* linVelB,
								  b4_cuFloat4* angVelB, float invMassB, Matrix3x3 invInertiaB, b4_cuFloat4* dLinVelA,
								  b4_cuFloat4* dAngVelA, b4_cuFloat4* dLinVelB, b4_cuFloat4* dAngVelB)
{
	float minRambdaDt = 0;
	float maxRambdaDt = FLT_MAX;

	for (int ic = 0; ic < 4; ic++)
	{
		if (cs->m_jacCoeffInv[ic] == 0.f) continue;

		b4_cuFloat4 angular0, angular1, linear;
		b4_cuFloat4 r0 = cs->m_worldPos[ic] - posA;
		b4_cuFloat4 r1 = cs->m_worldPos[ic] - posB;
		setLinearAndAngularSplit(cs->m_linear, r0, r1, &linear, &angular0, &angular1);

		float rambdaDt = calcRelVel(cs->m_linear, -cs->m_linear, angular0, angular1, *linVelA + *dLinVelA,
									*angVelA + *dAngVelA, *linVelB + *dLinVelB, *angVelB + *dAngVelB) +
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

		if (invMassA)
		{
			*dLinVelA += linImp0;
			*dAngVelA += angImp0;
		}
		if (invMassB)
		{
			*dLinVelB += linImp1;
			*dAngVelB += angImp1;
		}
	}
}

__device__ void solveContactConstraintSplit(Body* gBodies, Shape* gShapes, Constraint4* ldsCs,
											b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
											b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities)
{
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

	b4_cuFloat4 dLinVelA = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 dAngVelA = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 dLinVelB = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 dAngVelB = b4_cuMakeFloat4(0, 0, 0, 0);

	int bodyOffsetA = offsetSplitBodies[aIdx];
	int constraintOffsetA = contactConstraintOffsets[0].x;
	int splitIndexA = bodyOffsetA + constraintOffsetA;

	if (invMassA)
	{
		dLinVelA = deltaLinearVelocities[splitIndexA];
		dAngVelA = deltaAngularVelocities[splitIndexA];
	}

	int bodyOffsetB = offsetSplitBodies[bIdx];
	int constraintOffsetB = contactConstraintOffsets[0].y;
	int splitIndexB = bodyOffsetB + constraintOffsetB;

	if (invMassB)
	{
		dLinVelB = deltaLinearVelocities[splitIndexB];
		dAngVelB = deltaAngularVelocities[splitIndexB];
	}

	solveContactSplit(ldsCs, posA, &linVelA, &angVelA, invMassA, invInertiaA, posB, &linVelB, &angVelB, invMassB,
					  invInertiaB, &dLinVelA, &dAngVelA, &dLinVelB, &dAngVelB);

	if (invMassA)
	{
		deltaLinearVelocities[splitIndexA] = dLinVelA;
		deltaAngularVelocities[splitIndexA] = dAngVelA;
	}
	if (invMassB)
	{
		deltaLinearVelocities[splitIndexB] = dLinVelB;
		deltaAngularVelocities[splitIndexB] = dAngVelB;
	}
}

__global__ void solveContactJacobiKernelImpl(Constraint4* gConstraints, Body* gBodies, Shape* gShapes,
											 b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
											 b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities,
											 float deltaTime, float positionDrift, float positionConstraintCoeff,
											 int fixedBodyIndex, int numManifolds)
{
	int i = GET_GLOBAL_IDX;
	if (i < numManifolds)
	{
		solveContactConstraintSplit(gBodies, gShapes, &gConstraints[i], &contactConstraintOffsets[i],
									offsetSplitBodies, deltaLinearVelocities, deltaAngularVelocities);
	}
}

__device__ void solveFrictionConstraintSplit(Body* gBodies, Shape* gShapes, Constraint4* ldsCs,
											 b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
											 b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities)
{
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

	b4_cuFloat4 dLinVelA = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 dAngVelA = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 dLinVelB = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 dAngVelB = b4_cuMakeFloat4(0, 0, 0, 0);

	int bodyOffsetA = offsetSplitBodies[aIdx];
	int constraintOffsetA = contactConstraintOffsets[0].x;
	int splitIndexA = bodyOffsetA + constraintOffsetA;

	if (invMassA)
	{
		dLinVelA = deltaLinearVelocities[splitIndexA];
		dAngVelA = deltaAngularVelocities[splitIndexA];
	}

	int bodyOffsetB = offsetSplitBodies[bIdx];
	int constraintOffsetB = contactConstraintOffsets[0].y;
	int splitIndexB = bodyOffsetB + constraintOffsetB;

	if (invMassB)
	{
		dLinVelB = deltaLinearVelocities[splitIndexB];
		dAngVelB = deltaAngularVelocities[splitIndexB];
	}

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
				setLinearAndAngularSplit(tangent[i], r0, r1, &linear, &angular0, &angular1);
				float rambdaDt = calcRelVel(linear, -linear, angular0, angular1, linVelA + dLinVelA,
											angVelA + dAngVelA, linVelB + dLinVelB, angVelB + dAngVelB);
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

				dLinVelA += linImp0;
				dAngVelA += angImp0;
				dLinVelB += linImp1;
				dAngVelB += angImp1;
			}
			{  //	angular damping for point constraint
				b4_cuFloat4 ab = normalize3(posB - posA);
				b4_cuFloat4 ac = normalize3(center - posA);
				if (dot3F4(ab, ac) > 0.95f || (invMassA == 0.f || invMassB == 0.f))
				{
					float angNA = dot3F4(n, angVelA);
					float angNB = dot3F4(n, angVelB);

					dAngVelA -= (angNA * 0.1f) * n;
					dAngVelB -= (angNB * 0.1f) * n;
				}
			}
		}
	}

	if (invMassA)
	{
		deltaLinearVelocities[splitIndexA] = dLinVelA;
		deltaAngularVelocities[splitIndexA] = dAngVelA;
	}
	if (invMassB)
	{
		deltaLinearVelocities[splitIndexB] = dLinVelB;
		deltaAngularVelocities[splitIndexB] = dAngVelB;
	}
}

__global__ void solveFrictionJacobiKernelImpl(Constraint4* gConstraints, Body* gBodies, Shape* gShapes,
											  b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
											  b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities,
											  float deltaTime, float positionDrift, float positionConstraintCoeff,
											  int fixedBodyIndex, int numManifolds)
{
	int i = GET_GLOBAL_IDX;
	if (i < numManifolds)
	{
		solveFrictionConstraintSplit(gBodies, gShapes, &gConstraints[i], &contactConstraintOffsets[i],
									 offsetSplitBodies, deltaLinearVelocities, deltaAngularVelocities);
	}
}

__global__ void updateBodyVelocitiesKernelImpl(Body* gBodies, int* offsetSplitBodies, const unsigned int* bodyCount,
											   b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities,
											   int numBodies)
{
	int i = GET_GLOBAL_IDX;
	if (i < numBodies)
	{
		if (gBodies[i].m_invMass)
		{
			int bodyOffset = offsetSplitBodies[i];
			int count = bodyCount[i];
			if (count)
			{
				gBodies[i].m_linVel += deltaLinearVelocities[bodyOffset];
				gBodies[i].m_angVel += deltaAngularVelocities[bodyOffset];
			}
		}
	}
}

__device__ void setConstraint4Split(const b4_cuFloat4 posA, const b4_cuFloat4 linVelA, const b4_cuFloat4 angVelA,
									float invMassA, const Matrix3x3 invInertiaA, const b4_cuFloat4 posB,
									const b4_cuFloat4 linVelB, const b4_cuFloat4 angVelB, float invMassB,
									const Matrix3x3 invInertiaB, const struct b4_cuContact4Data* src, float dt,
									float positionDrift, float positionConstraintCoeff, float countA, float countB,
									Constraint4* dstC)
{
	dstC->m_bodyA = abs(src->m_bodyAPtrAndSignBit);
	dstC->m_bodyB = abs(src->m_bodyBPtrAndSignBit);

	float dtInv = 1.f / dt;
	for (int ic = 0; ic < 4; ic++)
	{
		dstC->m_appliedRambdaDt[ic] = 0.f;
	}
	dstC->m_fJacCoeffInv[0] = dstC->m_fJacCoeffInv[1] = 0.f;

	dstC->m_linear = src->m_worldNormalOnB;
	dstC->m_linear.w = 0.7f;  //src->getFrictionCoeff() );
	for (int ic = 0; ic < 4; ic++)
	{
		b4_cuFloat4 r0 = src->m_worldPosB[ic] - posA;
		b4_cuFloat4 r1 = src->m_worldPosB[ic] - posB;

		if (ic >= src->m_worldNormalOnB.w)  //npoints
		{
			dstC->m_jacCoeffInv[ic] = 0.f;
			continue;
		}

		float relVelN;
		{
			b4_cuFloat4 linear, angular0, angular1;
			setLinearAndAngularSplit(src->m_worldNormalOnB, r0, r1, &linear, &angular0, &angular1);

			dstC->m_jacCoeffInv[ic] = calcJacCoeffSplit(linear, -linear, angular0, angular1, invMassA, &invInertiaA,
														invMassB, &invInertiaB, countA, countB);

			relVelN = calcRelVel(linear, -linear, angular0, angular1, linVelA, angVelA, linVelB, angVelB);

			float e = 0.f;  //src->getRestituitionCoeff();
			if (relVelN * relVelN < 0.004f) e = 0.f;

			dstC->m_b[ic] = e * relVelN;
			//	(a point not yet touching is a speculative contact, free to close the whole gap in the step)
			const float w = src->m_worldPosB[ic].w;
			dstC->m_b[ic] += (fmaxf(w, 0.f) + (fminf(w, 0.f) + positionDrift) * positionConstraintCoeff) * dtInv;
			dstC->m_appliedRambdaDt[ic] = 0.f;
		}
	}

	if (src->m_worldNormalOnB.w > 0)  //npoints
	{                                 //	prepare friction
		b4_cuFloat4 center = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		for (int i = 0; i < src->m_worldNormalOnB.w; i++)
			center += src->m_worldPosB[i];
		center = center / (float)src->m_worldNormalOnB.w;

		b4_cuFloat4 tangent[2];
		b4_cuFloat4 negNormal = -src->m_worldNormalOnB;
		btPlaneSpace1(&negNormal, &tangent[0], &tangent[1]);

		b4_cuFloat4 r[2];
		r[0] = center - posA;
		r[1] = center - posB;

		for (int i = 0; i < 2; i++)
		{
			b4_cuFloat4 linear, angular0, angular1;
			setLinearAndAngularSplit(tangent[i], r[0], r[1], &linear, &angular0, &angular1);

			dstC->m_fJacCoeffInv[i] = calcJacCoeffSplit(linear, -linear, angular0, angular1, invMassA, &invInertiaA,
														invMassB, &invInertiaB, countA, countB);
			dstC->m_fAppliedRambdaDt[i] = 0.f;
		}
		dstC->m_center = center;
	}

	for (int i = 0; i < 4; i++)
	{
		if (i < src->m_worldNormalOnB.w)
		{
			dstC->m_worldPos[i] = src->m_worldPosB[i];
		}
		else
		{
			dstC->m_worldPos[i] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		}
	}
}

__global__ __launch_bounds__(WG_SIZE) void contactToConstraintSplitKernelImpl(
	const struct b4_cuContact4Data* gContact, const Body* gBodies, const Shape* gShapes, Constraint4* gConstraintOut,
	const unsigned int* bodyCount, int nContacts, float dt, float positionDrift, float positionConstraintCoeff)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		int aIdx = abs(gContact[gIdx].m_bodyAPtrAndSignBit);
		int bIdx = abs(gContact[gIdx].m_bodyBPtrAndSignBit);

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

		Constraint4 cs;

		float countA = invMassA != 0.f ? (float)bodyCount[aIdx] : 1;
		float countB = invMassB != 0.f ? (float)bodyCount[bIdx] : 1;

		setConstraint4Split(posA, linVelA, angVelA, invMassA, invInertiaA, posB, linVelB, angVelB, invMassB,
							invInertiaB, &gContact[gIdx], dt, positionDrift, positionConstraintCoeff, countA, countB,
							&cs);

		// PyBullet-style material combination. Keep this in full precision:
		// the packed contact coefficient cannot represent friction above one.
		cs.m_linear.w = fminf(10.f, fmaxf(0.f,
			gBodies[aIdx].m_frictionCoeff * gBodies[bIdx].m_frictionCoeff));
		cs.m_batchIdx = gContact[gIdx].m_batchIdx;

		gConstraintOut[gIdx] = cs;
	}
}

}  // namespace

void CountBodiesKernel(int blocks, int blockSize, struct b4_cuContact4Data* manifoldPtr, unsigned int* bodyCount,
					   b4_cuInt2* contactConstraintOffsets, int numContactManifolds, int fixedBodyIndex,
					   cudaStream_t stream)
{
	B4_LAUNCH_COOP(countBodiesKernelImpl, blocks, blockSize, 0, stream)(manifoldPtr, bodyCount, contactConstraintOffsets,
															numContactManifolds, fixedBodyIndex);
}

void ClearVelocitiesKernel(int blocks, int blockSize, b4_cuFloat4* linearVelocities, b4_cuFloat4* angularVelocities,
						   int numSplitBodies, cudaStream_t stream)
{
	B4_LAUNCH(clearVelocitiesKernelImpl, blocks, blockSize, 0, stream)(linearVelocities, angularVelocities, numSplitBodies);
}

void AverageVelocitiesKernel(int blocks, int blockSize, Body* gBodies, int* offsetSplitBodies,
							 const unsigned int* bodyCount, b4_cuFloat4* deltaLinearVelocities,
							 b4_cuFloat4* deltaAngularVelocities, int numBodies, cudaStream_t stream)
{
	B4_LAUNCH(averageVelocitiesKernelImpl, blocks, blockSize, 0, stream)(gBodies, offsetSplitBodies, bodyCount,
																  deltaLinearVelocities, deltaAngularVelocities,
																  numBodies);
}

void SolveContactJacobiKernel(int blocks, int blockSize, Constraint4* gConstraints, Body* gBodies, Shape* gShapes,
							  b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
							  b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities, float deltaTime,
							  float positionDrift, float positionConstraintCoeff, int fixedBodyIndex,
							  int numManifolds, cudaStream_t stream)
{
	B4_LAUNCH(solveContactJacobiKernelImpl, blocks, blockSize, 0, stream)(
		gConstraints, gBodies, gShapes, contactConstraintOffsets, offsetSplitBodies, deltaLinearVelocities,
		deltaAngularVelocities, deltaTime, positionDrift, positionConstraintCoeff, fixedBodyIndex, numManifolds);
}

void SolveFrictionJacobiKernel(int blocks, int blockSize, Constraint4* gConstraints, Body* gBodies, Shape* gShapes,
							   b4_cuInt2* contactConstraintOffsets, unsigned int* offsetSplitBodies,
							   b4_cuFloat4* deltaLinearVelocities, b4_cuFloat4* deltaAngularVelocities, float deltaTime,
							   float positionDrift, float positionConstraintCoeff, int fixedBodyIndex,
							   int numManifolds, cudaStream_t stream)
{
	B4_LAUNCH(solveFrictionJacobiKernelImpl, blocks, blockSize, 0, stream)(
		gConstraints, gBodies, gShapes, contactConstraintOffsets, offsetSplitBodies, deltaLinearVelocities,
		deltaAngularVelocities, deltaTime, positionDrift, positionConstraintCoeff, fixedBodyIndex, numManifolds);
}

void UpdateBodyVelocitiesKernel(int blocks, int blockSize, Body* gBodies, int* offsetSplitBodies,
								const unsigned int* bodyCount, b4_cuFloat4* deltaLinearVelocities,
								b4_cuFloat4* deltaAngularVelocities, int numBodies, cudaStream_t stream)
{
	B4_LAUNCH(updateBodyVelocitiesKernelImpl, blocks, blockSize, 0, stream)(gBodies, offsetSplitBodies, bodyCount,
																	 deltaLinearVelocities, deltaAngularVelocities,
																	 numBodies);
}

void ContactToConstraintSplitKernel(int blocks, int blockSize, const struct b4_cuContact4Data* gContact,
									const Body* gBodies, const Shape* gShapes, Constraint4* gConstraintOut,
									const unsigned int* bodyCount, int nContacts, float dt, float positionDrift,
									float positionConstraintCoeff, cudaStream_t stream)
{
	B4_LAUNCH(contactToConstraintSplitKernelImpl, blocks, blockSize, 0, stream)(
		gContact, gBodies, gShapes, gConstraintOut, bodyCount, nContacts, dt, positionDrift,
		positionConstraintCoeff);
}

}  // namespace b4_cuda
