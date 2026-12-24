// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_AABB_H
#define B4_AABB_H

#include "bullet4/common/shared/float4.h"
#include "bullet4/common/shared/mat3x3.h"

typedef struct b4_Aabb b4_Aabb_t;

struct b4_Aabb
{
	union {
		float m_min[4];
		b4_Float4 m_minVec;
		int m_minIndices[4];
	};
	union {
		float m_max[4];
		b4_Float4 m_maxVec;
		int m_signedMaxIndices[4];
	};
};

inline void b4_TransformAabb2(b4_Float4ConstArg localAabbMin, b4_Float4ConstArg localAabbMax, float margin,
							 b4_Float4ConstArg pos,
							 b4_QuatConstArg orn,
							 b4_Float4* aabbMinOut, b4_Float4* aabbMaxOut)
{
	b4_Float4 localHalfExtents = 0.5f * (localAabbMax - localAabbMin);
	localHalfExtents += b4_MakeFloat4(margin, margin, margin, 0.f);
	b4_Float4 localCenter = 0.5f * (localAabbMax + localAabbMin);
	b4_Mat3x3 m;
	m = b4_QuatGetRotationMatrix(orn);
	b4_Mat3x3 abs_b = b4_AbsoluteMat3x3(m);
	b4_Float4 center = b4_TransformPoint(localCenter, pos, orn);

	b4_Float4 extent = b4_MakeFloat4(b4_Dot3F4(localHalfExtents, b4_GetRow(abs_b, 0)),
								   b4_Dot3F4(localHalfExtents, b4_GetRow(abs_b, 1)),
								   b4_Dot3F4(localHalfExtents, b4_GetRow(abs_b, 2)),
								   0.f);
	*aabbMinOut = center - extent;
	*aabbMaxOut = center + extent;
}

/// conservative test for overlap between two aabbs
inline bool b4_TestAabbAgainstAabb(b4_Float4ConstArg aabbMin1, b4_Float4ConstArg aabbMax1,
								  b4_Float4ConstArg aabbMin2, b4_Float4ConstArg aabbMax2)
{
	bool overlap = true;
	overlap = (aabbMin1.x > aabbMax2.x || aabbMax1.x < aabbMin2.x) ? false : overlap;
	overlap = (aabbMin1.z > aabbMax2.z || aabbMax1.z < aabbMin2.z) ? false : overlap;
	overlap = (aabbMin1.y > aabbMax2.y || aabbMax1.y < aabbMin2.y) ? false : overlap;
	return overlap;
}

#endif  //B4_AABB_H
