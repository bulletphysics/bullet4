// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_RAYCAST_INFO_H
#define B4_RAYCAST_INFO_H

#include "bullet4/common/vector3.h"
#include "bullet4/shared/query_filter.h"

B4_ATTRIBUTE_ALIGNED16(struct)
b4_RayInfo
{
	b4_Vector3 m_from;
	b4_Vector3 m_to;
};

B4_ATTRIBUTE_ALIGNED16(struct)
b4_RayHit
{
	b4_Scalar m_hitFraction;
	int m_hitBody;
	int m_hitResult1;
	int m_hitResult2;
	b4_Vector3 m_hitPoint;
	b4_Vector3 m_hitNormal;
};

enum b4_RayCastMethod
{
	B4_RAYCAST_METHOD_DEFAULT = 0,  //	fused, or the env var B4_RAYCAST=fused|legacy
	B4_RAYCAST_METHOD_FUSED = 1,    //	each ray in one pass over the BVH, exact tests at the leaves (bvh_query_cuda.h)
	B4_RAYCAST_METHOD_LEGACY = 2,   //	Bullet 3's: ray/AABB pairs into a buffer, sorted by ray, then the exact tests
};

///	Options for a batch of rays (castRays / castRaysDevice). The defaults cast every ray to its nearest hit on every
///	body (sensors included) except disabled and deleted bodies and each hit's m_hitResult2 (a body that ray skips);
///	m_filter.m_flags = B4_QUERY_FLAG_SKIP_SENSORS leaves sensors out.
struct b4_RayCastOptions
{
	///	One filter per ray - in host memory for castRays, in device memory for castRaysDevice - or nullptr: m_filter
	///	for every ray.
	const b4_QueryFilter* m_filters = nullptr;
	b4_QueryFilter m_filter = b4_DefaultQueryFilter();
	///	Stop each ray at the first hit found (occlusion and visibility tests): its fraction is that hit's, which need
	///	not be the nearest.
	int m_anyHit = 0;
	int m_method = B4_RAYCAST_METHOD_DEFAULT;  //	b4_RayCastMethod
};

#endif  //B4_RAYCAST_INFO_H
