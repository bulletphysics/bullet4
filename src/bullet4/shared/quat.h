// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/common/shared/b4_cuQuat.h (OpenCL branch).
*/
#ifndef B4_CUDA_QUAT_H
#define B4_CUDA_QUAT_H

#include "bullet4/shared/float4_utils.h"

B4_CUDA_DEV b4_cuFloat4 b4_cuFastNormalize4(b4_cuFloat4 v)
{
	v = b4_cuMakeFloat4(v.x, v.y, v.z, 0.f);
	return fast_normalize(v);
}

B4_CUDA_DEV b4_cuQuat b4_cuQuatMul(const b4_cuQuat& a, const b4_cuQuat& b)
{
	b4_cuQuat ans;
	ans = b4_cuCross3(a, b);
	ans += a.w * b + b.w * a;
	ans.w = a.w * b.w - b4_cuDot3F4(a, b);
	return ans;
}

B4_CUDA_DEV b4_cuQuat b4_cuQuatNormalized(const b4_cuQuat& in)
{
	b4_cuQuat q;
	q = in;
	float len = native_sqrt(dot(q, q));
	if (len > 0.f)
	{
		q *= 1.f / len;
	}
	else
	{
		q.x = q.y = q.z = 0.f;
		q.w = 1.f;
	}
	return q;
}

B4_CUDA_DEV b4_cuQuat b4_cuQuatInvert(const b4_cuQuat& q) { return b4_cuMakeFloat4(-q.x, -q.y, -q.z, q.w); }
B4_CUDA_DEV b4_cuQuat b4_cuQuatInverse(const b4_cuQuat& q) { return b4_cuQuatInvert(q); }

B4_CUDA_DEV b4_cuFloat4 b4_cuQuatRotate(const b4_cuQuat& q, const b4_cuQuat& vec)
{
	b4_cuQuat qInv = b4_cuQuatInvert(q);
	b4_cuFloat4 vcpy = vec;
	vcpy.w = 0.f;
	b4_cuFloat4 out = b4_cuQuatMul(b4_cuQuatMul(q, vcpy), qInv);
	return out;
}

B4_CUDA_DEV b4_cuFloat4 b4_cuQuatInvRotate(const b4_cuQuat& q, const b4_cuQuat& vec)
{
	return b4_cuQuatRotate(b4_cuQuatInvert(q), vec);
}

B4_CUDA_DEV b4_cuFloat4 b4_cuTransformPoint(const b4_cuFloat4& point, const b4_cuFloat4& translation, const b4_cuQuat& orientation)
{
	return b4_cuQuatRotate(orientation, point) + (translation);
}

#endif  //B4_CUDA_QUAT_H
