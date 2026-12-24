// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/BroadPhaseCollision/shared/b4_cuAabb.h
*/
#ifndef B4_CUDA_AABB_H
#define B4_CUDA_AABB_H

#include "bullet4/shared/mat3x3.h"

typedef struct b4_cuAabb b4_cuAabb_t;

struct b4_cuAabb
{
	union
	{
		float m_min[4];
		b4_cuFloat4 m_minVec;
		int m_minIndices[4];
	};
	union
	{
		float m_max[4];
		b4_cuFloat4 m_maxVec;
		int m_signedMaxIndices[4];
	};
};

B4_CUDA_DEV void b4_cuTransformAabb2(const b4_cuFloat4& localAabbMin, const b4_cuFloat4& localAabbMax, float margin,
								  const b4_cuFloat4& pos, const b4_cuQuat& orn,
								  b4_cuFloat4* aabbMinOut, b4_cuFloat4* aabbMaxOut)
{
	b4_cuFloat4 localHalfExtents = 0.5f * (localAabbMax - localAabbMin);
	localHalfExtents += b4_cuMakeFloat4(margin, margin, margin, 0.f);
	b4_cuFloat4 localCenter = 0.5f * (localAabbMax + localAabbMin);
	b4_cuMat3x3 m;
	m = b4_cuQuatGetRotationMatrix(orn);
	b4_cuMat3x3 abs_b = b4_cuAbsoluteMat3x3(m);
	b4_cuFloat4 center = b4_cuTransformPoint(localCenter, pos, orn);

	b4_cuFloat4 extent = b4_cuMakeFloat4(b4_cuDot3F4(localHalfExtents, b4_cuGetRow(abs_b, 0)),
								   b4_cuDot3F4(localHalfExtents, b4_cuGetRow(abs_b, 1)),
								   b4_cuDot3F4(localHalfExtents, b4_cuGetRow(abs_b, 2)),
								   0.f);
	*aabbMinOut = center - extent;
	*aabbMaxOut = center + extent;
}

/// conservative test for overlap between two aabbs
B4_CUDA_DEV bool b4_cuTestAabbAgainstAabb(const b4_cuFloat4& aabbMin1, const b4_cuFloat4& aabbMax1,
									   const b4_cuFloat4& aabbMin2, const b4_cuFloat4& aabbMax2)
{
	bool overlap = true;
	overlap = (aabbMin1.x > aabbMax2.x || aabbMax1.x < aabbMin2.x) ? false : overlap;
	overlap = (aabbMin1.z > aabbMax2.z || aabbMax1.z < aabbMin2.z) ? false : overlap;
	overlap = (aabbMin1.y > aabbMax2.y || aabbMax1.y < aabbMin2.y) ? false : overlap;
	return overlap;
}

#endif  //B4_CUDA_AABB_H
