// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "fixed_constraint.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/transform_util.h"
#include <new>

b4_FixedConstraint::b4_FixedConstraint(int rbA, int rbB, const b4_Transform& frameInA, const b4_Transform& frameInB)
	: b4_TypedConstraint(B4_FIXED_CONSTRAINT_TYPE, rbA, rbB)
{
	m_pivotInA = frameInA.getOrigin();
	m_pivotInB = frameInB.getOrigin();
	m_relTargetAB = frameInA.getRotation() * frameInB.getRotation().inverse();
}

b4_FixedConstraint::~b4_FixedConstraint()
{
}

void b4_FixedConstraint::getInfo1(b4_ConstraintInfo1* info, const b4_RigidBodyData* bodies)
{
	info->m_numConstraintRows = 6;
	info->nub = 6;
}

void b4_FixedConstraint::getInfo2(b4_ConstraintInfo2* info, const b4_RigidBodyData* bodies)
{
	//fix the 3 linear degrees of freedom

	const b4_Vector3& worldPosA = bodies[m_rbA].m_pos;
	const b4_Quaternion& worldOrnA = bodies[m_rbA].m_quat;
	const b4_Vector3& worldPosB = bodies[m_rbB].m_pos;
	const b4_Quaternion& worldOrnB = bodies[m_rbB].m_quat;

	info->m_J1linearAxis[0] = 1;
	info->m_J1linearAxis[info->rowskip + 1] = 1;
	info->m_J1linearAxis[2 * info->rowskip + 2] = 1;

	b4_Vector3 a1 = b4_QuatRotate(worldOrnA, m_pivotInA);
	{
		b4_Vector3* angular0 = (b4_Vector3*)(info->m_J1angularAxis);
		b4_Vector3* angular1 = (b4_Vector3*)(info->m_J1angularAxis + info->rowskip);
		b4_Vector3* angular2 = (b4_Vector3*)(info->m_J1angularAxis + 2 * info->rowskip);
		b4_Vector3 a1neg = -a1;
		a1neg.getSkewSymmetricMatrix(angular0, angular1, angular2);
	}

	if (info->m_J2linearAxis)
	{
		info->m_J2linearAxis[0] = -1;
		info->m_J2linearAxis[info->rowskip + 1] = -1;
		info->m_J2linearAxis[2 * info->rowskip + 2] = -1;
	}

	b4_Vector3 a2 = b4_QuatRotate(worldOrnB, m_pivotInB);

	{
		//	b4_Vector3 a2n = -a2;
		b4_Vector3* angular0 = (b4_Vector3*)(info->m_J2angularAxis);
		b4_Vector3* angular1 = (b4_Vector3*)(info->m_J2angularAxis + info->rowskip);
		b4_Vector3* angular2 = (b4_Vector3*)(info->m_J2angularAxis + 2 * info->rowskip);
		a2.getSkewSymmetricMatrix(angular0, angular1, angular2);
	}

	// set right hand side for the linear dofs
	b4_Scalar k = info->fps * info->erp;
	b4_Vector3 linearError = k * (a2 + worldPosB - a1 - worldPosA);
	int j;
	for (j = 0; j < 3; j++)
	{
		info->m_constraintError[j * info->rowskip] = linearError[j];
		//printf("info->m_constraintError[%d]=%f\n",j,info->m_constraintError[j]);
	}

	//fix the 3 angular degrees of freedom

	int start_row = 3;
	int s = info->rowskip;
	int start_index = start_row * s;

	// 3 rows to make body rotations equal
	info->m_J1angularAxis[start_index] = 1;
	info->m_J1angularAxis[start_index + s + 1] = 1;
	info->m_J1angularAxis[start_index + s * 2 + 2] = 1;
	if (info->m_J2angularAxis)
	{
		info->m_J2angularAxis[start_index] = -1;
		info->m_J2angularAxis[start_index + s + 1] = -1;
		info->m_J2angularAxis[start_index + s * 2 + 2] = -1;
	}

	// set right hand side for the angular dofs

	b4_Vector3 diff;
	b4_Scalar angle;
	b4_Quaternion qrelCur = worldOrnA * worldOrnB.inverse();

	b4_TransformUtil::calculateDiffAxisAngleQuaternion(m_relTargetAB, qrelCur, diff, angle);
	diff *= -angle;
	for (j = 0; j < 3; j++)
	{
		info->m_constraintError[(3 + j) * info->rowskip] = k * diff[j];
	}
}