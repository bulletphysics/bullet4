// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/extras/character/character_mover.h"

#include "bullet4/query/spatial_query_cuda.h"

b4_Vector3 b4_CharacterMover::solvePlanes(const b4_Vector3& targetDelta, b4_MoverPlane* planes, int count)
{
	b4_Vector3 delta = targetDelta;
	for (int iter = 0; iter < 16; ++iter)
	{
		float totalPush = 0.f;
		for (int i = 0; i < count; ++i)
		{
			b4_MoverPlane& pl = planes[i];
			const float sep = delta.dot(pl.m_normal) - pl.m_push;
			if (sep < 0.f)
			{
				const float push = -sep;
				const float clamped = (pl.m_pushLimit > 0.f && push > pl.m_pushLimit) ? pl.m_pushLimit : push;
				delta = delta + pl.m_normal * clamped;
				totalPush += clamped;
			}
		}
		if (totalPush < 1e-4f)
			break;
	}
	return delta;
}

b4_MoverResult b4_CharacterMover::moveCapsule(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& position,
											  const b4_Vector3& velocity, float dt, float radius, float halfHeight,
											  unsigned int collisionMask, int ignoreBody)
{
	b4_MoverResult res;
	res.m_position = position;
	res.m_velocity = velocity;
	res.m_grounded = false;
	res.m_iterationCount = 0;

	b4_Vector3 remaining = velocity * dt;
	const b4_Vector3 halfAxis = b4_MakeVector3(0.f, halfHeight, 0.f);
	b4_Array<b4_MoverPlane> planes;

	for (int iter = 0; iter < 4; ++iter)
	{
		res.m_iterationCount = iter + 1;
		if (remaining.length2() <= 1e-10f)
			break;
		b4_ShapeCastHit hit;
		if (!b4_SpatialQuery::castCapsule(pipeline, res.m_position - halfAxis, res.m_position + halfAxis, remaining,
										  radius, collisionMask, hit, ignoreBody))
		{
			res.m_position = res.m_position + remaining;
			break;
		}
		const float safeFrac = hit.m_fraction > 1e-3f ? (hit.m_fraction - 1e-3f) : 0.f;
		res.m_position = res.m_position + remaining * safeFrac;
		if (hit.m_normal.y > 0.6f)
			res.m_grounded = true;

		b4_MoverPlane pl;
		pl.m_normal = hit.m_normal;
		pl.m_pushLimit = 0.f;
		pl.m_push = 0.f;
		pl.m_clipVelocity = true;
		planes.push_back(pl);

		remaining = remaining * (1.f - safeFrac);
		const float vn = remaining.dot(hit.m_normal);
		if (vn < 0.f)
			remaining = remaining - hit.m_normal * vn;
		const float velN = res.m_velocity.dot(hit.m_normal);
		if (velN < 0.f)
			res.m_velocity = res.m_velocity - hit.m_normal * velN;
	}

	// Depenetrate any resting overlap
	b4_Array<b4_OverlapContact> overlaps;
	if (b4_SpatialQuery::overlapCapsule(pipeline, res.m_position - halfAxis, res.m_position + halfAxis, radius,
										collisionMask, overlaps, ignoreBody) > 0)
	{
		planes.clear();
		for (size_t i = 0; i < overlaps.size(); ++i)
		{
			if (overlaps[i].m_normal.y > 0.6f)
				res.m_grounded = true;
			b4_MoverPlane pl;
			pl.m_normal = overlaps[i].m_normal;
			pl.m_pushLimit = 0.25f;
			pl.m_push = overlaps[i].m_penetration;
			pl.m_clipVelocity = true;
			planes.push_back(pl);
		}
		res.m_position = res.m_position + solvePlanes(b4_MakeVector3(0.f, 0.f, 0.f), planes.data(), (int)planes.size());
	}
	return res;
}
