// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/common/shared/b4_cuMat3x3.h (OpenCL branch).
*/
#ifndef B4_CUDA_MAT3X3_H
#define B4_CUDA_MAT3X3_H

#include "bullet4/shared/quat.h"

struct b4_cuMat3x3
{
	b4_cuFloat4 m_row[3];
};

#define b4_cuGetRow(m, row) (m.m_row[row])

B4_CUDA_DEV b4_cuMat3x3 b4_cuQuatGetRotationMatrix(b4_cuQuat quat)
{
	b4_cuFloat4 quat2 = b4_cuMakeFloat4(quat.x * quat.x, quat.y * quat.y, quat.z * quat.z, 0.f);
	b4_cuMat3x3 out;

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

B4_CUDA_DEV b4_cuMat3x3 b4_cuAbsoluteMat3x3(const b4_cuMat3x3& matIn)
{
	b4_cuMat3x3 out;
	out.m_row[0] = fabs(matIn.m_row[0]);
	out.m_row[1] = fabs(matIn.m_row[1]);
	out.m_row[2] = fabs(matIn.m_row[2]);
	return out;
}

B4_CUDA_DEV b4_cuMat3x3 b4_cuMtZero()
{
	b4_cuMat3x3 m;
	m.m_row[0] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	m.m_row[1] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	m.m_row[2] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	return m;
}

B4_CUDA_DEV b4_cuMat3x3 b4_cuMtIdentity()
{
	b4_cuMat3x3 m;
	m.m_row[0] = b4_cuMakeFloat4(1, 0, 0, 0);
	m.m_row[1] = b4_cuMakeFloat4(0, 1, 0, 0);
	m.m_row[2] = b4_cuMakeFloat4(0, 0, 1, 0);
	return m;
}

B4_CUDA_DEV b4_cuMat3x3 b4_cuMtTranspose(b4_cuMat3x3 m)
{
	b4_cuMat3x3 out;
	out.m_row[0] = b4_cuMakeFloat4(m.m_row[0].x, m.m_row[1].x, m.m_row[2].x, 0.f);
	out.m_row[1] = b4_cuMakeFloat4(m.m_row[0].y, m.m_row[1].y, m.m_row[2].y, 0.f);
	out.m_row[2] = b4_cuMakeFloat4(m.m_row[0].z, m.m_row[1].z, m.m_row[2].z, 0.f);
	return out;
}

B4_CUDA_DEV b4_cuMat3x3 b4_cuMtMul(b4_cuMat3x3 a, b4_cuMat3x3 b)
{
	b4_cuMat3x3 transB;
	transB = b4_cuMtTranspose(b);
	b4_cuMat3x3 ans;
	//	why this doesn't run when 0ing in the for{}
	a.m_row[0].w = 0.f;
	a.m_row[1].w = 0.f;
	a.m_row[2].w = 0.f;
	for (int i = 0; i < 3; i++)
	{
		ans.m_row[i].x = b4_cuDot3F4(a.m_row[i], transB.m_row[0]);
		ans.m_row[i].y = b4_cuDot3F4(a.m_row[i], transB.m_row[1]);
		ans.m_row[i].z = b4_cuDot3F4(a.m_row[i], transB.m_row[2]);
		ans.m_row[i].w = 0.f;
	}
	return ans;
}

B4_CUDA_DEV b4_cuFloat4 b4_cuMtMul1(b4_cuMat3x3 a, b4_cuFloat4 b)
{
	b4_cuFloat4 ans;
	ans.x = b4_cuDot3F4(a.m_row[0], b);
	ans.y = b4_cuDot3F4(a.m_row[1], b);
	ans.z = b4_cuDot3F4(a.m_row[2], b);
	ans.w = 0.f;
	return ans;
}

B4_CUDA_DEV b4_cuFloat4 b4_cuMtMul3(b4_cuFloat4 a, b4_cuMat3x3 b)
{
	b4_cuFloat4 colx = b4_cuMakeFloat4(b.m_row[0].x, b.m_row[1].x, b.m_row[2].x, 0);
	b4_cuFloat4 coly = b4_cuMakeFloat4(b.m_row[0].y, b.m_row[1].y, b.m_row[2].y, 0);
	b4_cuFloat4 colz = b4_cuMakeFloat4(b.m_row[0].z, b.m_row[1].z, b.m_row[2].z, 0);

	b4_cuFloat4 ans;
	ans.x = b4_cuDot3F4(a, colx);
	ans.y = b4_cuDot3F4(a, coly);
	ans.z = b4_cuDot3F4(a, colz);
	return ans;
}

#endif  //B4_CUDA_MAT3X3_H
