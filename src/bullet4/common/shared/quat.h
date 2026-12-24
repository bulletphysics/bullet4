// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_QUAT_H
#define B4_QUAT_H

#include "bullet4/common/shared/platform_definitions.h"
#include "bullet4/common/shared/float4.h"

#ifdef __cplusplus
#include "bullet4/common/quaternion.h"
#include "bullet4/common/transform.h"

#define b4_Quat b4_Quaternion
#define b4_QuatConstArg const b4_Quaternion&
inline b4_Quat b4_QuatInverse(b4_QuatConstArg orn)
{
	return orn.inverse();
}

inline b4_Float4 b4_TransformPoint(b4_Float4ConstArg point, b4_Float4ConstArg translation, b4_QuatConstArg orientation)
{
	b4_Transform tr;
	tr.setOrigin(translation);
	tr.setRotation(orientation);
	return tr(point);
}

#else
typedef float4 b4_Quat;
#define b4_QuatConstArg const b4_Quat

inline float4 b4_FastNormalize4(float4 v)
{
	v = (float4)(v.xyz, 0.f);
	return fast_normalize(v);
}

inline b4_Quat b4_QuatMul(b4_Quat a, b4_Quat b);
inline b4_Quat b4_QuatNormalized(b4_QuatConstArg in);
inline b4_Quat b4_QuatRotate(b4_QuatConstArg q, b4_QuatConstArg vec);
inline b4_Quat b4_QuatInvert(b4_QuatConstArg q);
inline b4_Quat b4_QuatInverse(b4_QuatConstArg q);

inline b4_Quat b4_QuatMul(b4_QuatConstArg a, b4_QuatConstArg b)
{
	b4_Quat ans;
	ans = b4_Cross3(a, b);
	ans += a.w * b + b.w * a;
	//	ans.w = a.w*b.w - (a.x*b.x+a.y*b.y+a.z*b.z);
	ans.w = a.w * b.w - b4_Dot3F4(a, b);
	return ans;
}

inline b4_Quat b4_QuatNormalized(b4_QuatConstArg in)
{
	b4_Quat q;
	q = in;
	//return b4_FastNormalize4(in);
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
inline float4 b4_QuatRotate(b4_QuatConstArg q, b4_QuatConstArg vec)
{
	b4_Quat qInv = b4_QuatInvert(q);
	float4 vcpy = vec;
	vcpy.w = 0.f;
	float4 out = b4_QuatMul(b4_QuatMul(q, vcpy), qInv);
	return out;
}

inline b4_Quat b4_QuatInverse(b4_QuatConstArg q)
{
	return (b4_Quat)(-q.xyz, q.w);
}

inline b4_Quat b4_QuatInvert(b4_QuatConstArg q)
{
	return (b4_Quat)(-q.xyz, q.w);
}

inline float4 b4_QuatInvRotate(b4_QuatConstArg q, b4_QuatConstArg vec)
{
	return b4_QuatRotate(b4_QuatInvert(q), vec);
}

inline b4_Float4 b4_TransformPoint(b4_Float4ConstArg point, b4_Float4ConstArg translation, b4_QuatConstArg orientation)
{
	return b4_QuatRotate(orientation, point) + (translation);
}

#endif

#endif  //B4_QUAT_H
