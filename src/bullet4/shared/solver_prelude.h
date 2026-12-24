// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of the prelude shared, near-verbatim, by the six b4_OpenCL
RigidBody solver kernel files:

  solveContact.cl  solveFriction.cl  solverSetup.cl
  solverSetup2.cl  solverUtils.cl    jointSolver.cl

Each of those .cl files repeats these ~250 lines (Body/Shape/Constraint4 and
the vector/matrix helpers) with only cosmetic differences. Porting it once
keeps the six ports in sync; anything a single file defines differently stays
in that file's own .cu.

Originally written by Takahiro Harada (AMD) and Erwin Coumans.
*/
#ifndef B4_CUDA_SOLVER_PRELUDE_H
#define B4_CUDA_SOLVER_PRELUDE_H

#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
typedef unsigned int u32;

// The setup and batching ports retain their OpenCL work-group size.
const int B4_SOLVER_WG_SIZE = 64;
// The iterative contact/friction solve uses one warp per spatial cell.
const int B4_SOLVER_BATCH_WG_SIZE = 32;

#define max2 max
#define min2 min

///////////////////////////////////////
//	Vector
///////////////////////////////////////

B4_CUDA_DEV b4_cuFloat4 fastNormalize4(b4_cuFloat4 v) { return fast_normalize(v); }

B4_CUDA_DEV b4_cuFloat4 cross3(b4_cuFloat4 a, b4_cuFloat4 b) { return cross(a, b); }

B4_CUDA_DEV float dot3F4(b4_cuFloat4 a, b4_cuFloat4 b)
{
	b4_cuFloat4 a1 = b4_cuMakeFloat4(a.x, a.y, a.z, 0.f);
	b4_cuFloat4 b1 = b4_cuMakeFloat4(b.x, b.y, b.z, 0.f);
	return dot(a1, b1);
}

B4_CUDA_DEV b4_cuFloat4 normalize3(const b4_cuFloat4 a)
{
	b4_cuFloat4 n = b4_cuMakeFloat4(a.x, a.y, a.z, 0.f);
	return fastNormalize4(n);
}

///////////////////////////////////////
//	Matrix3x3
///////////////////////////////////////

struct Matrix3x3
{
	b4_cuFloat4 m_row[3];
};

B4_CUDA_DEV b4_cuFloat4 b4_cuMtMul1(Matrix3x3 a, b4_cuFloat4 b)
{
	b4_cuFloat4 ans;
	ans.x = dot3F4(a.m_row[0], b);
	ans.y = dot3F4(a.m_row[1], b);
	ans.z = dot3F4(a.m_row[2], b);
	ans.w = 0.f;
	return ans;
}

B4_CUDA_DEV b4_cuFloat4 b4_cuMtMul3(b4_cuFloat4 a, Matrix3x3 b)
{
	b4_cuFloat4 colx = b4_cuMakeFloat4(b.m_row[0].x, b.m_row[1].x, b.m_row[2].x, 0);
	b4_cuFloat4 coly = b4_cuMakeFloat4(b.m_row[0].y, b.m_row[1].y, b.m_row[2].y, 0);
	b4_cuFloat4 colz = b4_cuMakeFloat4(b.m_row[0].z, b.m_row[1].z, b.m_row[2].z, 0);

	b4_cuFloat4 ans;
	ans.x = dot3F4(a, colx);
	ans.y = dot3F4(a, coly);
	ans.z = dot3F4(a, colz);
	return ans;
}

///////////////////////////////////////
//	Quaternion
///////////////////////////////////////

typedef b4_cuFloat4 Quaternion;

///////////////////////////////////////
//	Solver data
///////////////////////////////////////

//	Layout-compatible with b4_cuRigidBodyData; the solver .cl files spell the
//	collidable index m_shapeIdx and make it unsigned.
struct Body
{
	b4_cuFloat4 m_pos;
	Quaternion m_quat;
	b4_cuFloat4 m_linVel;
	b4_cuFloat4 m_angVel;

	u32 m_shapeIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

struct Shape
{
	Matrix3x3 m_invInertia;
	Matrix3x3 m_initInvInertia;
};

//	Layout-compatible with b4_cuContactConstraint4.
struct Constraint4
{
	b4_cuFloat4 m_linear;
	b4_cuFloat4 m_worldPos[4];
	b4_cuFloat4 m_center;
	float m_jacCoeffInv[4];
	float m_b[4];
	float m_appliedRambdaDt[4];

	float m_fJacCoeffInv[2];
	float m_fAppliedRambdaDt[2];

	u32 m_bodyA;
	u32 m_bodyB;

	int m_batchIdx;
	u32 m_paddings[1];
};

struct ConstBuffer
{
	int m_nConstraints;
	int m_start;
	int m_batchIdx;
	int m_nSplit;
};

struct ConstBufferBatchSolve
{
	int m_solveFriction;
	int m_maxBatch;  //	long batch really kills the performance
	int m_batchIdx;
	int m_nSplit;
};

//	Shared by solveFriction.cl, solverSetup.cl, solverSetup2.cl and jointSolver.cl.
B4_CUDA_DEV void btPlaneSpace1(const b4_cuFloat4* n, b4_cuFloat4* p, b4_cuFloat4* q)
{
	if (fabsf(n[0].z) > 0.70710678f)
	{
		// choose p in y-z plane
		float a = n[0].y * n[0].y + n[0].z * n[0].z;
		float k = 1.f / sqrtf(a);
		p[0].x = 0;
		p[0].y = -n[0].z * k;
		p[0].z = n[0].y * k;
		// set q = n x p
		q[0].x = a * k;
		q[0].y = -n[0].x * p[0].z;
		q[0].z = n[0].x * p[0].y;
	}
	else
	{
		// choose p in x-y plane
		float a = n[0].x * n[0].x + n[0].y * n[0].y;
		float k = 1.f / sqrtf(a);
		p[0].x = -n[0].y * k;
		p[0].y = n[0].x * k;
		p[0].z = 0;
		// set q = n x p
		q[0].x = -n[0].z * p[0].y;
		q[0].y = n[0].z * p[0].x;
		q[0].z = a * k;
	}
}

//	Every solver .cl file repeats this debug struct.
struct SolverDebugInfo
{
	int m_valInt0;
	int m_valInt1;
	int m_valInt2;
	int m_valInt3;

	float m_val0;
	float m_val1;
	float m_val2;
	float m_val3;
};

B4_CUDA_DEV void setLinearAndAngular(b4_cuFloat4 n, b4_cuFloat4 r0, b4_cuFloat4 r1, b4_cuFloat4* linear, b4_cuFloat4* angular0,
									 b4_cuFloat4* angular1)
{
	*linear = b4_cuMakeFloat4(-n.x, -n.y, -n.z, 0.f);
	*angular0 = -cross3(r0, n);
	*angular1 = cross3(r1, n);
}

B4_CUDA_DEV float calcRelVel(b4_cuFloat4 l0, b4_cuFloat4 l1, b4_cuFloat4 a0, b4_cuFloat4 a1, b4_cuFloat4 linVel0, b4_cuFloat4 angVel0,
							 b4_cuFloat4 linVel1, b4_cuFloat4 angVel1)
{
	return dot3F4(l0, linVel0) + dot3F4(a0, angVel0) + dot3F4(l1, linVel1) + dot3F4(a1, angVel1);
}

B4_CUDA_DEV float calcJacCoeff(const b4_cuFloat4 linear0, const b4_cuFloat4 linear1, const b4_cuFloat4 angular0,
							   const b4_cuFloat4 angular1, float invMass0, const Matrix3x3* invInertia0, float invMass1,
							   const Matrix3x3* invInertia1)
{
	//	linear0,1 are normlized
	float jmj0 = invMass0;
	float jmj1 = dot3F4(b4_cuMtMul3(angular0, *invInertia0), angular0);
	float jmj2 = invMass1;
	float jmj3 = dot3F4(b4_cuMtMul3(angular1, *invInertia1), angular1);
	return -1.f / (jmj0 + jmj1 + jmj2 + jmj3);
}

}  // namespace b4_cuda

#endif  //B4_CUDA_SOLVER_PRELUDE_H
