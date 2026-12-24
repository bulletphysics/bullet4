// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_SHARED_BODY_PROPERTIES_H
#define B4_SHARED_BODY_PROPERTIES_H

#include "bullet4/shared/cuda_math.h"

enum b4_BodyFlags : unsigned int
{
	B4_BODY_FLAG_NONE = 0u,
	B4_BODY_FLAG_KINEMATIC = 1u << 0,
	B4_BODY_FLAG_SENSOR = 1u << 1,
	B4_BODY_FLAG_DISABLED = 1u << 2,
	B4_BODY_FLAG_DELETED = 1u << 3,   // Madrona-style tombstone slot (reusable via free-list)
	B4_BODY_FLAG_BULLET = 1u << 4,    // Swept TOI continuous collision detection (CCD)
	B4_BODY_FLAG_SLEEPING = 1u << 5,  // Asleep (stationary until woken by contact/joint/API)
};

enum b4_BodyMotionType : int
{
	B4_BODY_STATIC = 0,
	B4_BODY_KINEMATIC = 1,
	B4_BODY_DYNAMIC = 2,
};

/// Generational handle referencing a stable physical body slot (Madrona-inspired ABA safety).
struct b4_BodyHandle
{
	unsigned int m_slot = 0xFFFFFFFFu;
	unsigned int m_generation = 0u;

	bool isValid() const { return m_slot != 0xFFFFFFFFu; }
};

enum b4_BodyMutationBits : unsigned int
{
	B4_MUTATE_POSE = 1u << 0,
	B4_MUTATE_VELOCITY = 1u << 1,
	B4_MUTATE_MOTION_TYPE = 1u << 2,
	B4_MUTATE_SHAPE = 1u << 3,
	B4_MUTATE_ENABLED = 1u << 4,
};

/// Batched in-place body mutation command (CUDA-graph-friendly scatter update).
struct b4_BodyMutationCmd
{
	int m_bodyIndex = -1;
	unsigned int m_mask = 0u;
	b4_cuFloat4 m_pos = {0.f, 0.f, 0.f, 0.f};
	b4_cuFloat4 m_quat = {0.f, 0.f, 0.f, 1.f};
	b4_cuFloat4 m_linVel = {0.f, 0.f, 0.f, 0.f};
	b4_cuFloat4 m_angVel = {0.f, 0.f, 0.f, 0.f};
	int m_motionType = B4_BODY_DYNAMIC;
	float m_mass = -1.f;
	int m_collidableIndex = -1;
	int m_enabled = 1;
};

enum b4_AllowedDofsBits : unsigned int
{
	B4_DOF_TRANSLATION_X = 1u << 0,
	B4_DOF_TRANSLATION_Y = 1u << 1,
	B4_DOF_TRANSLATION_Z = 1u << 2,
	B4_DOF_ROTATION_X = 1u << 3,
	B4_DOF_ROTATION_Y = 1u << 4,
	B4_DOF_ROTATION_Z = 1u << 5,
	B4_DOF_ALL = 0x3Fu,
	B4_DOF_PLANE_XY = B4_DOF_TRANSLATION_X | B4_DOF_TRANSLATION_Y | B4_DOF_ROTATION_Z,
};

/// Optional per-body simulation properties (allocated lazily on demand).
/// Keeps b4_RigidBodyData's layout untouched with zero overhead when unused.
struct b4_BodyProperties
{
	b4_cuFloat4 m_tangentVelocity;  // xyz = body-local surface tangent velocity (m/s), w = rollingResistance (m)
	b4_cuFloat4 m_frictionAxis;     // xyz = body-local unit axis (0,0,0 = isotropic), w = scaleAlong relative to across
	unsigned int m_collisionGroup;  // bitmask of groups this body belongs to (default 0xFFFFFFFFu)
	unsigned int m_collisionMask;   // bitmask of groups this body collides with (default 0xFFFFFFFFu)
	unsigned int m_flags;           // b4_BodyFlags bitmask
	unsigned int m_allowedDofs;     // b4_AllowedDofsBits (default B4_DOF_ALL = 0x3Fu)
	float m_gravityFactor;          // multiplier on world gravity (default 1.0f)
	float m_linearDamping;          // < 0 uses world linearDamping (default -1.0f)
	float m_angularDamping;         // < 0 uses world angularDamping (default -1.0f)
	float m_pad;
};

enum b4_ContactEventFlags : unsigned int
{
	B4_CONTACT_EVENT_NONE = 0u,
	B4_CONTACT_EVENT_SENSOR = 1u << 0,
};

struct b4_ContactEvent
{
	int m_bodyA;
	int m_bodyB;
	float m_maxNormalImpulse;  // peak normal impulse (hit events) or 0 for overlap/sensor
	float m_approachSpeed;     // closing speed along normal (m/s)
	b4_cuFloat4 m_point;       // world contact point (xyz), w = flags (b4_ContactEventFlags)
	b4_cuFloat4 m_normal;      // world normal A->B (xyz), w = 0
};

#endif  // B4_SHARED_BODY_PROPERTIES_H
