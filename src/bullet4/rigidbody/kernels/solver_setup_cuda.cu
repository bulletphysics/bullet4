// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solverSetup.cl
Originally written by Takahiro Harada (AMD).
*/
#include "solver_setup_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
__global__ __launch_bounds__(B4_SOLVER_SETUP_WG_SIZE) void contactToConstraintKernelImpl(
	struct b4_cuContact4Data* gContact, b4_cuRigidBodyData_t* gBodies, b4_cuInertiaData_t* gShapes,
	b4_cuContactConstraint4_t* gConstraintOut, int nContacts, float dt, float positionDrift,
	float positionConstraintCoeff, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nContacts = *gCount;

	int gIdx = get_global_id(0);

	if (gIdx < nContacts)
	{
		int aIdx = abs(gContact[gIdx].m_bodyAPtrAndSignBit);
		int bIdx = abs(gContact[gIdx].m_bodyBPtrAndSignBit);

		b4_cuFloat4 posA = gBodies[aIdx].m_pos;
		b4_cuFloat4 linVelA = gBodies[aIdx].m_linVel;
		b4_cuFloat4 angVelA = gBodies[aIdx].m_angVel;
		float invMassA = gBodies[aIdx].m_invMass;
		b4_cuMat3x3 invInertiaA = gShapes[aIdx].m_initInvInertia;

		b4_cuFloat4 posB = gBodies[bIdx].m_pos;
		b4_cuFloat4 linVelB = gBodies[bIdx].m_linVel;
		b4_cuFloat4 angVelB = gBodies[bIdx].m_angVel;
		float invMassB = gBodies[bIdx].m_invMass;
		b4_cuMat3x3 invInertiaB = gShapes[bIdx].m_initInvInertia;

		b4_cuContactConstraint4_t cs;

		b4_cuSetConstraint4(posA, linVelA, angVelA, invMassA, invInertiaA, posB, linVelB, angVelB, invMassB, invInertiaB,
					   &gContact[gIdx], dt, positionDrift, positionConstraintCoeff, &cs);

		// PyBullet-style material combination. Keep this in full precision:
		// the packed contact coefficient cannot represent friction above one.
		cs.m_linear.w = fminf(10.f, fmaxf(0.f,
			gBodies[aIdx].m_frictionCoeff * gBodies[bIdx].m_frictionCoeff));
		cs.m_batchIdx = gContact[gIdx].m_batchIdx;

		gConstraintOut[gIdx] = cs;
	}
}

}  // namespace

void ContactToConstraintKernel(int blocks, int blockSize, struct b4_cuContact4Data* gContact,
							   b4_cuRigidBodyData_t* gBodies, b4_cuInertiaData_t* gShapes,
							   b4_cuContactConstraint4_t* gConstraintOut, int nContacts, float dt, float positionDrift,
							   float positionConstraintCoeff, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(contactToConstraintKernelImpl, blocks, blockSize, 0, stream)(gContact, gBodies, gShapes, gConstraintOut,
																	nContacts, dt, positionDrift,
																	positionConstraintCoeff, gCount);
}

}  // namespace b4_cuda
