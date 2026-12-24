// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/dynamics/shared/b4_ConvertConstraint4.h
*/
#ifndef B4_CUDA_CONVERT_CONSTRAINT4_H
#define B4_CUDA_CONVERT_CONSTRAINT4_H

#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/contact_constraint4.h"
#include "bullet4/shared/rigid_body_data.h"

B4_CUDA_DEV void b4_cuPlaneSpace1(const b4_cuFloat4& n, b4_cuFloat4* p, b4_cuFloat4* q)
{
	if (b4_Fabs(n.z) > 0.70710678f)
	{
		// choose p in y-z plane
		float a = n.y * n.y + n.z * n.z;
		float k = 1.f / sqrtf(a);
		p[0].x = 0;
		p[0].y = -n.z * k;
		p[0].z = n.y * k;
		// set q = n x p
		q[0].x = a * k;
		q[0].y = -n.x * p[0].z;
		q[0].z = n.x * p[0].y;
	}
	else
	{
		// choose p in x-y plane
		float a = n.x * n.x + n.y * n.y;
		float k = 1.f / sqrtf(a);
		p[0].x = -n.y * k;
		p[0].y = n.x * k;
		p[0].z = 0;
		// set q = n x p
		q[0].x = -n.z * p[0].y;
		q[0].y = n.z * p[0].x;
		q[0].z = a * k;
	}
}

//	NOTE: this setLinearAndAngular differs in sign convention from the one the
//	solveContact/solveFriction .cl files declare - it is a separate function in
//	the original too, so the two live in different translation units here.
B4_CUDA_DEV void b4_cuSetLinearAndAngular(const b4_cuFloat4& n, const b4_cuFloat4& r0, const b4_cuFloat4& r1, b4_cuFloat4* linear,
									   b4_cuFloat4* angular0, b4_cuFloat4* angular1)
{
	*linear = b4_cuMakeFloat4(n.x, n.y, n.z, 0.f);
	*angular0 = b4_cuCross3(r0, n);
	*angular1 = -b4_cuCross3(r1, n);
}

B4_CUDA_DEV float b4_cuCalcRelVel(const b4_cuFloat4& l0, const b4_cuFloat4& l1, const b4_cuFloat4& a0, const b4_cuFloat4& a1,
							   const b4_cuFloat4& linVel0, const b4_cuFloat4& angVel0, const b4_cuFloat4& linVel1,
							   const b4_cuFloat4& angVel1)
{
	return b4_cuDot3F4(l0, linVel0) + b4_cuDot3F4(a0, angVel0) + b4_cuDot3F4(l1, linVel1) + b4_cuDot3F4(a1, angVel1);
}

B4_CUDA_DEV float b4_cuCalcJacCoeff(const b4_cuFloat4& linear0, const b4_cuFloat4& linear1, const b4_cuFloat4& angular0,
								 const b4_cuFloat4& angular1, float invMass0, const b4_cuMat3x3* invInertia0,
								 float invMass1, const b4_cuMat3x3* invInertia1)
{
	//	linear0,1 are normlized
	float jmj0 = invMass0;
	float jmj1 = b4_cuDot3F4(b4_cuMtMul3(angular0, *invInertia0), angular0);
	float jmj2 = invMass1;
	float jmj3 = b4_cuDot3F4(b4_cuMtMul3(angular1, *invInertia1), angular1);
	return -1.f / (jmj0 + jmj1 + jmj2 + jmj3);
}

B4_CUDA_DEV void b4_cuSetConstraint4(const b4_cuFloat4& posA, const b4_cuFloat4& linVelA, const b4_cuFloat4& angVelA,
								float invMassA, const b4_cuMat3x3& invInertiaA, const b4_cuFloat4& posB,
								const b4_cuFloat4& linVelB, const b4_cuFloat4& angVelB, float invMassB,
								const b4_cuMat3x3& invInertiaB, struct b4_cuContact4Data* src, float dt,
								float positionDrift, float positionConstraintCoeff, b4_cuContactConstraint4_t* dstC)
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
			b4_cuSetLinearAndAngular(src->m_worldNormalOnB, r0, r1, &linear, &angular0, &angular1);

			dstC->m_jacCoeffInv[ic] = b4_cuCalcJacCoeff(linear, -linear, angular0, angular1, invMassA, &invInertiaA,
													 invMassB, &invInertiaB);

			relVelN = b4_cuCalcRelVel(linear, -linear, angular0, angular1, linVelA, angVelA, linVelB, angVelB);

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
		b4_cuPlaneSpace1(src->m_worldNormalOnB, &tangent[0], &tangent[1]);

		b4_cuFloat4 r[2];
		r[0] = center - posA;
		r[1] = center - posB;

		for (int i = 0; i < 2; i++)
		{
			b4_cuFloat4 linear, angular0, angular1;
			b4_cuSetLinearAndAngular(tangent[i], r[0], r[1], &linear, &angular0, &angular1);

			dstC->m_fJacCoeffInv[i] = b4_cuCalcJacCoeff(linear, -linear, angular0, angular1, invMassA, &invInertiaA,
													 invMassB, &invInertiaB);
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

#endif  //B4_CUDA_CONVERT_CONSTRAINT4_H
