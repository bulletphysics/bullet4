// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef b4_CONSTRAINT4_h
#define b4_CONSTRAINT4_h
#include "bullet4/common/vector3.h"

#include "bullet4/dynamics/shared/contact_constraint4.h"

B4_ATTRIBUTE_ALIGNED16(struct)
b4_GpuConstraint4 : public b4_ContactConstraint4
{
	B4_DECLARE_ALIGNED_ALLOCATOR();

	inline void setFrictionCoeff(float value) { m_linear[3] = value; }
	inline float getFrictionCoeff() const { return m_linear[3]; }
};

#endif  //b4_CONSTRAINT4_h
