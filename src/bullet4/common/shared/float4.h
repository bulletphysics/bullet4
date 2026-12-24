// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_FLOAT4_H
#define B4_FLOAT4_H

#include "bullet4/common/shared/platform_definitions.h"

#ifdef __cplusplus
#include "bullet4/common/vector3.h"
#define b4_Float4 b4_Vector3
#define b4_Float4ConstArg const b4_Vector3&
#define b4_Dot3F4 b4_Dot
#define b4_Cross3 b4_Cross
#define b4_MakeFloat4 b4_MakeVector3
inline b4_Vector3 b4_Normalized(const b4_Vector3& vec)
{
	return vec.normalized();
}

inline b4_Float4 b4_FastNormalized3(b4_Float4ConstArg v)
{
	return v.normalized();
}

inline b4_Float4 b4_MaxFloat4(const b4_Float4& a, const b4_Float4& b)
{
	b4_Float4 tmp = a;
	tmp.setMax(b);
	return tmp;
}
inline b4_Float4 b4_MinFloat4(const b4_Float4& a, const b4_Float4& b)
{
	b4_Float4 tmp = a;
	tmp.setMin(b);
	return tmp;
}

#else
typedef float4 b4_Float4;
#define b4_Float4ConstArg const b4_Float4
#define b4_MakeFloat4 (float4)
float b4_Dot3F4(b4_Float4ConstArg v0, b4_Float4ConstArg v1)
{
	float4 a1 = b4_MakeFloat4(v0.xyz, 0.f);
	float4 b1 = b4_MakeFloat4(v1.xyz, 0.f);
	return dot(a1, b1);
}
b4_Float4 b4_Cross3(b4_Float4ConstArg v0, b4_Float4ConstArg v1)
{
	float4 a1 = b4_MakeFloat4(v0.xyz, 0.f);
	float4 b1 = b4_MakeFloat4(v1.xyz, 0.f);
	return cross(a1, b1);
}
#define b4_MinFloat4 min
#define b4_MaxFloat4 max

#define b4_Normalized(a) normalize(a)

#endif

inline bool b4_IsAlmostZero(b4_Float4ConstArg v)
{
	if (b4_Fabs(v.x) > 1e-6 || b4_Fabs(v.y) > 1e-6 || b4_Fabs(v.z) > 1e-6)
		return false;
	return true;
}

inline int b4_MaxDot(b4_Float4ConstArg vec, __global const b4_Float4* vecArray, int vecLen, float* dotOut)
{
	float maxDot = -B4_INFINITY;
	int i = 0;
	int ptIndex = -1;
	for (i = 0; i < vecLen; i++)
	{
		float dot = b4_Dot3F4(vecArray[i], vec);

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

#endif  //B4_FLOAT4_H
