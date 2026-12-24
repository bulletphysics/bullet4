// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/shared/b4_cuRigidBodyData.h
*/
#ifndef B4_CUDA_RIGIDBODY_DATA_H
#define B4_CUDA_RIGIDBODY_DATA_H

#include "bullet4/shared/mat3x3.h"

typedef struct b4_cuRigidBodyData b4_cuRigidBodyData_t;

struct b4_cuRigidBodyData
{
	b4_cuFloat4 m_pos;
	b4_cuQuat m_quat;
	b4_cuFloat4 m_linVel;
	b4_cuFloat4 m_angVel;

	int m_collidableIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

typedef struct b4_cuInertiaData b4_cuInertiaData_t;

struct b4_cuInertiaData
{
	b4_cuMat3x3 m_invInertiaWorld;
	b4_cuMat3x3 m_initInvInertia;
};

#endif  //B4_CUDA_RIGIDBODY_DATA_H
