// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_RIGIDBODY_DATA_H
#define B4_RIGIDBODY_DATA_H

#include "bullet4/common/shared/float4.h"
#include "bullet4/common/shared/quat.h"
#include "bullet4/common/shared/mat3x3.h"

typedef struct b4_RigidBodyData b4_RigidBodyData_t;

struct b4_RigidBodyData
{
	b4_Float4 m_pos;
	b4_Quat m_quat;
	b4_Float4 m_linVel;
	b4_Float4 m_angVel;

	int m_collidableIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

typedef struct b4_InertiaData b4_InertiaData_t;

struct b4_InertiaData
{
	b4_Mat3x3 m_invInertiaWorld;
	b4_Mat3x3 m_initInvInertia;
};

#endif  //B4_RIGIDBODY_DATA_H
