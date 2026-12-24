// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Which bodies a batched query (a ray, a shape cast, an overlap) may report: one rule for rays and shape casts, on the
host and on the device.

A body is skipped when it is the query's ignored body, when it is disabled or deleted, when it is a sensor and the
query asks to skip sensors (B4_QUERY_FLAG_SKIP_SENSORS), when its collision group shares no bit with the query's
collision mask, or when both it and the query belong to an environment and the two differ. Bodies with environment -1
(terrain, the shared static world) are seen from every environment, and a query with environment -1 sees every body.
Bodies without properties are in every group and never a sensor.

Sensors are reported by default, as PhysX (a trigger keeps eSCENE_QUERY_SHAPE), Jolt (NarrowPhaseQuery::CastRay),
Box3D (b3World_CastRay), MuJoCo (mj_ray ignores contype/conaffinity) and Bullet 2 / PyBullet (rayTest) do; what does
not want them asks (Jolt's Character, CharacterVirtual and vehicle wheels skip sensors the same way).

The mask test is the one b4_SpatialQuery applies (bodyPassesFilter in query/spatial_query_cuda.cpp), as in Bullet 2's
btCollisionWorld::rayTest, whose callbacks test (proxy group & ray mask). Environments are for many copies of a
scene in one world, as robot learning runs them: each copy's sensors see their own robot and the shared world.
*/
#ifndef B4_SHARED_QUERY_FILTER_H
#define B4_SHARED_QUERY_FILTER_H

#include "bullet4/shared/body_properties.h"

enum b4_QueryFilterFlags : unsigned int
{
	B4_QUERY_FLAG_NONE = 0u,
	B4_QUERY_FLAG_HIT_SENSORS = 1u << 0,   //	(the default: sensors are reported; kept for callers that set it)
	B4_QUERY_FLAG_SKIP_SENSORS = 1u << 1,  //	do not report sensor bodies (wheels, character controllers)
};

struct b4_QueryFilter
{
	unsigned int m_collisionMask;  //	a body is reported only if (its collision group & m_collisionMask) != 0
	int m_envId;                   //	-1: every environment; otherwise this one and the shared bodies (-1)
	int m_ignoreBody;              //	-1: none
	unsigned int m_flags;          //	b4_QueryFilterFlags
};

#ifdef __CUDACC__
#define B4_QUERY_FILTER_HD __host__ __device__ __forceinline__
#else
#define B4_QUERY_FILTER_HD inline
#endif

B4_QUERY_FILTER_HD b4_QueryFilter b4_DefaultQueryFilter()
{
	b4_QueryFilter f;
	f.m_collisionMask = 0xFFFFFFFFu;
	f.m_envId = -1;
	f.m_ignoreBody = -1;
	f.m_flags = B4_QUERY_FLAG_NONE;
	return f;
}

///	Whether `body` passes `filter`. props/numProps: the bodies' properties (nullptr: none set); bodyEnvs/numBodyEnvs:
///	each body's environment (nullptr: none set; bodies past numBodyEnvs are shared, -1).
B4_QUERY_FILTER_HD bool b4_QueryFilterPasses(const b4_QueryFilter& filter, int body, const b4_BodyProperties* props,
											  int numProps, const int* bodyEnvs, int numBodyEnvs)
{
	if (body == filter.m_ignoreBody)
		return false;
	if (props && body >= 0 && body < numProps)
	{
		const b4_BodyProperties& p = props[body];
		unsigned int skip = B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED;
		if (filter.m_flags & B4_QUERY_FLAG_SKIP_SENSORS)
			skip |= B4_BODY_FLAG_SENSOR;
		if (p.m_flags & skip)
			return false;
		if ((p.m_collisionGroup & filter.m_collisionMask) == 0u)
			return false;
	}
	if (filter.m_envId >= 0 && bodyEnvs && body >= 0 && body < numBodyEnvs)
	{
		const int env = bodyEnvs[body];
		if (env >= 0 && env != filter.m_envId)
			return false;
	}
	return true;
}

#endif  //	B4_SHARED_QUERY_FILTER_H
