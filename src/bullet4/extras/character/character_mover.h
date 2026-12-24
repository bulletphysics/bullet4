// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_EXTRAS_CHARACTER_MOVER_H
#define B4_EXTRAS_CHARACTER_MOVER_H

#include "bullet4/common/array.h"
#include "bullet4/common/vector3.h"

class b4_GpuRigidBodyPipelineCUDA;

struct b4_MoverPlane
{
	b4_Vector3 m_normal;
	float m_pushLimit;
	float m_push;
	bool m_clipVelocity;
};

struct b4_MoverResult
{
	b4_Vector3 m_position;
	b4_Vector3 m_velocity;
	bool m_grounded;
	int m_iterationCount;
};

/// Capsule character collide-and-slide solver built purely on top of b4_SpatialQuery
/// (decoupled optional extra, zero impact on core Bullet 4 solver).
class b4_CharacterMover
{
public:
	static b4_Vector3 solvePlanes(const b4_Vector3& targetDelta, b4_MoverPlane* planes, int count);

	static b4_MoverResult moveCapsule(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& position,
									  const b4_Vector3& velocity, float dt, float radius, float halfHeight,
									  unsigned int collisionMask, int ignoreBody = -1);
};

#endif  // B4_EXTRAS_CHARACTER_MOVER_H
