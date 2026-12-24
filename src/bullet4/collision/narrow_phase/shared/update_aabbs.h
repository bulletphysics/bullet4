// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_UPDATE_AABBS_H
#define B4_UPDATE_AABBS_H

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"

void b4_ComputeWorldAabb(int bodyId, __global const b4_RigidBodyData_t* bodies, __global const b4_Collidable_t* collidables, __global const b4_Aabb_t* localShapeAABB, __global b4_Aabb_t* worldAabbs)
{
	__global const b4_RigidBodyData_t* body = &bodies[bodyId];

	b4_Float4 position = body->m_pos;
	b4_Quat orientation = body->m_quat;

	int collidableIndex = body->m_collidableIdx;
	int shapeIndex = collidables[collidableIndex].m_shapeIndex;

	if (shapeIndex >= 0)
	{
		b4_Aabb_t localAabb = localShapeAABB[collidableIndex];
		b4_Aabb_t worldAabb;

		b4_Float4 aabbAMinOut, aabbAMaxOut;
		float margin = 0.f;
		b4_TransformAabb2(localAabb.m_minVec, localAabb.m_maxVec, margin, position, orientation, &aabbAMinOut, &aabbAMaxOut);

		worldAabb.m_minVec = aabbAMinOut;
		worldAabb.m_minIndices[3] = bodyId;
		worldAabb.m_maxVec = aabbAMaxOut;
		//	`body` already points at bodies[bodyId], so `body[bodyId]` read
		//	bodies[2 * bodyId] - out of bounds for every body past the halfway
		//	point. The value wanted is this body's own static flag.
		worldAabb.m_signedMaxIndices[3] = body->m_invMass == 0.f ? 0 : 1;
		worldAabbs[bodyId] = worldAabb;
	}
}

#endif  //B4_UPDATE_AABBS_H
