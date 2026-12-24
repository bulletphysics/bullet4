// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_FIXED_CONSTRAINT_H
#define B4_FIXED_CONSTRAINT_H

#include "typed_constraint.h"

B4_ATTRIBUTE_ALIGNED16(class)
b4_FixedConstraint : public b4_TypedConstraint
{
	b4_Vector3 m_pivotInA;
	b4_Vector3 m_pivotInB;
	b4_Quaternion m_relTargetAB;

public:
	b4_FixedConstraint(int rbA, int rbB, const b4_Transform& frameInA, const b4_Transform& frameInB);

	virtual ~b4_FixedConstraint();

	virtual void getInfo1(b4_ConstraintInfo1 * info, const b4_RigidBodyData* bodies);

	virtual void getInfo2(b4_ConstraintInfo2 * info, const b4_RigidBodyData* bodies);

	virtual void setParam(int num, b4_Scalar value, int axis = -1)
	{
		b4_Assert(0);
	}
	virtual b4_Scalar getParam(int num, int axis = -1) const
	{
		b4_Assert(0);
		return 0.f;
	}
};

#endif  //B4_FIXED_CONSTRAINT_H
