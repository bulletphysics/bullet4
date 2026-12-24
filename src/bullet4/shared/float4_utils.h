// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/common/shared/b4_cuFloat4.h (OpenCL branch).
*/
#ifndef B4_CUDA_FLOAT4_UTILS_H
#define B4_CUDA_FLOAT4_UTILS_H

#include "bullet4/shared/cuda_math.h"

//	OpenCL's b4_Dot3F4/b4_Cross3 zero the w component before operating.
B4_CUDA_DEV float b4_cuDot3F4(const b4_cuFloat4& v0, const b4_cuFloat4& v1)
{
	b4_cuFloat4 a1 = b4_cuMakeFloat4(v0.x, v0.y, v0.z, 0.f);
	b4_cuFloat4 b1 = b4_cuMakeFloat4(v1.x, v1.y, v1.z, 0.f);
	return dot(a1, b1);
}

B4_CUDA_DEV b4_cuFloat4 b4_cuCross3(const b4_cuFloat4& v0, const b4_cuFloat4& v1)
{
	b4_cuFloat4 a1 = b4_cuMakeFloat4(v0.x, v0.y, v0.z, 0.f);
	b4_cuFloat4 b1 = b4_cuMakeFloat4(v1.x, v1.y, v1.z, 0.f);
	return cross(a1, b1);
}

B4_CUDA_DEV b4_cuFloat4 b4_cuMinFloat4(const b4_cuFloat4& a, const b4_cuFloat4& b) { return min(a, b); }
B4_CUDA_DEV b4_cuFloat4 b4_cuMaxFloat4(const b4_cuFloat4& a, const b4_cuFloat4& b) { return max(a, b); }
B4_CUDA_DEV b4_cuFloat4 b4_cuNormalized(const b4_cuFloat4& a) { return normalize(a); }

B4_CUDA_DEV bool b4_cuIsAlmostZero(const b4_cuFloat4& v)
{
	if (b4_Fabs(v.x) > 1e-6 || b4_Fabs(v.y) > 1e-6 || b4_Fabs(v.z) > 1e-6)
		return false;
	return true;
}

B4_CUDA_DEV int b4_cuMaxDot(const b4_cuFloat4& vec, const b4_cuFloat4* vecArray, int vecLen, float* dotOut)
{
	float maxDot = -B4_INFINITY;
	int i = 0;
	int ptIndex = -1;
	for (i = 0; i < vecLen; i++)
	{
		float dot = b4_cuDot3F4(vecArray[i], vec);

		if (dot > maxDot)
		{
			maxDot = dot;
			ptIndex = i;
		}
	}
	b4_Assert(ptIndex >= 0);
	if (ptIndex < 0)
	{
		ptIndex = 0;
	}
	*dotOut = maxDot;
	return ptIndex;
}

#endif  //B4_CUDA_FLOAT4_UTILS_H
