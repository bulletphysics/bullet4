// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/dynamics/shared/b4_cuContactConstraint4.h
*/
#ifndef B4_CUDA_CONTACT_CONSTRAINT4_H
#define B4_CUDA_CONTACT_CONSTRAINT4_H

#include "bullet4/shared/float4_utils.h"

typedef struct b4_cuContactConstraint4 b4_cuContactConstraint4_t;

struct b4_cuContactConstraint4
{
	b4_cuFloat4 m_linear;  //normal?
	b4_cuFloat4 m_worldPos[4];
	b4_cuFloat4 m_center;  //	friction
	float m_jacCoeffInv[4];
	float m_b[4];
	float m_appliedRambdaDt[4];
	float m_fJacCoeffInv[2];      //	friction
	float m_fAppliedRambdaDt[2];  //	friction

	unsigned int m_bodyA;
	unsigned int m_bodyB;
	int m_batchIdx;
	unsigned int m_paddings;
};

B4_CUDA_DEV float b4_cuGetFrictionCoeff(b4_cuContactConstraint4_t* constraint) { return constraint->m_linear.w; }

#endif  //B4_CUDA_CONTACT_CONSTRAINT4_H
