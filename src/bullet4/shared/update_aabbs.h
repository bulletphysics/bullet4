// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/shared/b4_UpdateAabbs.h
*/
#ifndef B4_CUDA_UPDATE_AABBS_H
#define B4_CUDA_UPDATE_AABBS_H

#include "bullet4/shared/aabb.h"
#include "bullet4/shared/collidable.h"
#include "bullet4/shared/rigid_body_data.h"

B4_CUDA_DEV void b4_cuComputeWorldAabb(int bodyId, const b4_cuRigidBodyData_t* bodies, const b4_cuCollidable_t* collidables,
									const b4_cuAabb_t* localShapeAABB, b4_cuAabb_t* worldAabbs, b4_cuSpeculative spec)
{
	const b4_cuRigidBodyData_t* body = &bodies[bodyId];

	b4_cuFloat4 position = body->m_pos;
	b4_cuQuat orientation = body->m_quat;

	int collidableIndex = body->m_collidableIdx;
	int shapeIndex = collidables[collidableIndex].m_shapeIndex;

	if (shapeIndex >= 0)
	{
		b4_cuAabb_t localAabb = localShapeAABB[collidableIndex];
		b4_cuAabb_t worldAabb;

		b4_cuFloat4 aabbAMinOut, aabbAMaxOut;
		//	(a shape's reaches its speculative contacts; a plane's is unbounded)
		const int shapeType = collidables[collidableIndex].m_shapeType;
		float margin = shapeType == B4_CU_SHAPE_SPHERE || shapeType == B4_CU_SHAPE_CAPSULE ? spec.sphere
					   : shapeType == B4_CU_SHAPE_PLANE								  ? 0.f
																						  : B4_CU_BODY_REACH(spec, bodyId);
		//	(added in the world's axes: grown in the body's, a turned box would reach up to sqrt(3) times as far)
		b4_cuTransformAabb2(localAabb.m_minVec, localAabb.m_maxVec, 0.f, position, orientation, &aabbAMinOut, &aabbAMaxOut);
		aabbAMinOut -= b4_cuMakeFloat4(margin, margin, margin, 0.f);
		aabbAMaxOut += b4_cuMakeFloat4(margin, margin, margin, 0.f);

		worldAabb.m_minVec = aabbAMinOut;
		worldAabb.m_minIndices[3] = bodyId;
		worldAabb.m_maxVec = aabbAMaxOut;
		//	`body` already points at bodies[bodyId], so the original's
		//	`body[bodyId].m_invMass` reads bodies[2 * bodyId] - out of bounds for
		//	every body past the halfway point, and a fault as soon as that crosses
		//	an unmapped page. It surfaced as an illegal access in this kernel at
		//	27 000 bodies whenever the body buffer was sized close to the body
		//	count; a larger buffer only hid it, because the overshoot then landed
		//	in memory that happened to be mapped. The value is the body's own
		//	static flag, so `body->` is what was meant.
		worldAabb.m_signedMaxIndices[3] = body->m_invMass == 0.f ? 0 : 1;
		worldAabbs[bodyId] = worldAabb;
	}
}

#endif  //B4_CUDA_UPDATE_AABBS_H
