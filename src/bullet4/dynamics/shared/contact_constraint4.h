// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CONTACT_CONSTRAINT5_H
#define B4_CONTACT_CONSTRAINT5_H

#include "bullet4/common/shared/float4.h"

typedef struct b4_ContactConstraint4 b4_ContactConstraint4_t;

struct b4_ContactConstraint4
{
	b4_Float4 m_linear;  //normal?
	b4_Float4 m_worldPos[4];
	b4_Float4 m_center;  //	friction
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

//inline	void setFrictionCoeff(float value) { m_linear[3] = value; }
inline float b4_GetFrictionCoeff(b4_ContactConstraint4_t* constraint)
{
	return constraint->m_linear.w;
}

#endif  //B4_CONTACT_CONSTRAINT5_H
