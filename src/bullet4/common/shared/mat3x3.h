// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef b4_MAT3x3_H
#define b4_MAT3x3_H

#include "bullet4/common/shared/quat.h"

#ifdef __cplusplus

#include "bullet4/common/matrix3x3.h"

#define b4_Mat3x3 b4_Matrix3x3
#define b4_Mat3x3ConstArg const b4_Matrix3x3&

inline b4_Mat3x3 b4_QuatGetRotationMatrix(b4_QuatConstArg quat)
{
	return b4_Mat3x3(quat);
}

inline b4_Mat3x3 b4_AbsoluteMat3x3(b4_Mat3x3ConstArg mat)
{
	return mat.absolute();
}

#define b4_GetRow(m, row) m.getRow(row)

__inline b4_Float4 mtMul3(b4_Float4ConstArg a, b4_Mat3x3ConstArg b)
{
	return b * a;
}

#else

typedef struct
{
	b4_Float4 m_row[3];
} b4_Mat3x3;

#define b4_Mat3x3ConstArg const b4_Mat3x3
#define b4_GetRow(m, row) (m.m_row[row])

inline b4_Mat3x3 b4_QuatGetRotationMatrix(b4_Quat quat)
{
	b4_Float4 quat2 = (b4_Float4)(quat.x * quat.x, quat.y * quat.y, quat.z * quat.z, 0.f);
	b4_Mat3x3 out;

	out.m_row[0].x = 1 - 2 * quat2.y - 2 * quat2.z;
	out.m_row[0].y = 2 * quat.x * quat.y - 2 * quat.w * quat.z;
	out.m_row[0].z = 2 * quat.x * quat.z + 2 * quat.w * quat.y;
	out.m_row[0].w = 0.f;

	out.m_row[1].x = 2 * quat.x * quat.y + 2 * quat.w * quat.z;
	out.m_row[1].y = 1 - 2 * quat2.x - 2 * quat2.z;
	out.m_row[1].z = 2 * quat.y * quat.z - 2 * quat.w * quat.x;
	out.m_row[1].w = 0.f;

	out.m_row[2].x = 2 * quat.x * quat.z - 2 * quat.w * quat.y;
	out.m_row[2].y = 2 * quat.y * quat.z + 2 * quat.w * quat.x;
	out.m_row[2].z = 1 - 2 * quat2.x - 2 * quat2.y;
	out.m_row[2].w = 0.f;

	return out;
}

inline b4_Mat3x3 b4_AbsoluteMat3x3(b4_Mat3x3ConstArg matIn)
{
	b4_Mat3x3 out;
	out.m_row[0] = fabs(matIn.m_row[0]);
	out.m_row[1] = fabs(matIn.m_row[1]);
	out.m_row[2] = fabs(matIn.m_row[2]);
	return out;
}

__inline b4_Mat3x3 mtZero();

__inline b4_Mat3x3 mtIdentity();

__inline b4_Mat3x3 mtTranspose(b4_Mat3x3 m);

__inline b4_Mat3x3 mtMul(b4_Mat3x3 a, b4_Mat3x3 b);

__inline b4_Float4 mtMul1(b4_Mat3x3 a, b4_Float4 b);

__inline b4_Float4 mtMul3(b4_Float4 a, b4_Mat3x3 b);

__inline b4_Mat3x3 mtZero()
{
	b4_Mat3x3 m;
	m.m_row[0] = (b4_Float4)(0.f);
	m.m_row[1] = (b4_Float4)(0.f);
	m.m_row[2] = (b4_Float4)(0.f);
	return m;
}

__inline b4_Mat3x3 mtIdentity()
{
	b4_Mat3x3 m;
	m.m_row[0] = (b4_Float4)(1, 0, 0, 0);
	m.m_row[1] = (b4_Float4)(0, 1, 0, 0);
	m.m_row[2] = (b4_Float4)(0, 0, 1, 0);
	return m;
}

__inline b4_Mat3x3 mtTranspose(b4_Mat3x3 m)
{
	b4_Mat3x3 out;
	out.m_row[0] = (b4_Float4)(m.m_row[0].x, m.m_row[1].x, m.m_row[2].x, 0.f);
	out.m_row[1] = (b4_Float4)(m.m_row[0].y, m.m_row[1].y, m.m_row[2].y, 0.f);
	out.m_row[2] = (b4_Float4)(m.m_row[0].z, m.m_row[1].z, m.m_row[2].z, 0.f);
	return out;
}

__inline b4_Mat3x3 mtMul(b4_Mat3x3 a, b4_Mat3x3 b)
{
	b4_Mat3x3 transB;
	transB = mtTranspose(b);
	b4_Mat3x3 ans;
	//	why this doesn't run when 0ing in the for{}
	a.m_row[0].w = 0.f;
	a.m_row[1].w = 0.f;
	a.m_row[2].w = 0.f;
	for (int i = 0; i < 3; i++)
	{
		//	a.m_row[i].w = 0.f;
		ans.m_row[i].x = b4_Dot3F4(a.m_row[i], transB.m_row[0]);
		ans.m_row[i].y = b4_Dot3F4(a.m_row[i], transB.m_row[1]);
		ans.m_row[i].z = b4_Dot3F4(a.m_row[i], transB.m_row[2]);
		ans.m_row[i].w = 0.f;
	}
	return ans;
}

__inline b4_Float4 mtMul1(b4_Mat3x3 a, b4_Float4 b)
{
	b4_Float4 ans;
	ans.x = b4_Dot3F4(a.m_row[0], b);
	ans.y = b4_Dot3F4(a.m_row[1], b);
	ans.z = b4_Dot3F4(a.m_row[2], b);
	ans.w = 0.f;
	return ans;
}

__inline b4_Float4 mtMul3(b4_Float4 a, b4_Mat3x3 b)
{
	b4_Float4 colx = b4_MakeFloat4(b.m_row[0].x, b.m_row[1].x, b.m_row[2].x, 0);
	b4_Float4 coly = b4_MakeFloat4(b.m_row[0].y, b.m_row[1].y, b.m_row[2].y, 0);
	b4_Float4 colz = b4_MakeFloat4(b.m_row[0].z, b.m_row[1].z, b.m_row[2].z, 0);

	b4_Float4 ans;
	ans.x = b4_Dot3F4(a, colx);
	ans.y = b4_Dot3F4(a, coly);
	ans.z = b4_Dot3F4(a, colz);
	return ans;
}

#endif

#endif  //b4_MAT3x3_H
