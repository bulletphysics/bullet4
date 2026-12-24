/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2006 Erwin Coumans  https://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_POINT2POINTCONSTRAINT_H
#define B4_POINT2POINTCONSTRAINT_H

#include "bullet4/common/vector3.h"
//#include "jacobian_entry.h"
#include "typed_constraint.h"

class b4_RigidBody;

#ifdef B4_USE_DOUBLE_PRECISION
#define b4_Point2PointConstraintData b4_Point2PointConstraintDoubleData
#define b4_Point2PointConstraintDataName "b4_Point2PointConstraintDoubleData"
#else
#define b4_Point2PointConstraintData b4_Point2PointConstraintFloatData
#define b4_Point2PointConstraintDataName "b4_Point2PointConstraintFloatData"
#endif  //B4_USE_DOUBLE_PRECISION

struct b4_ConstraintSetting
{
	b4_ConstraintSetting() : m_tau(b4_Scalar(0.3)),
							m_damping(b4_Scalar(1.)),
							m_impulseClamp(b4_Scalar(0.))
	{
	}
	b4_Scalar m_tau;
	b4_Scalar m_damping;
	b4_Scalar m_impulseClamp;
};

enum b4_Point2PointFlags
{
	B4_P2P_FLAGS_ERP = 1,
	B4_P2P_FLAGS_CFM = 2
};

/// point to point constraint between two rigidbodies each with a pivotpoint that descibes the 'ballsocket' location in local space
B4_ATTRIBUTE_ALIGNED16(class)
b4_Point2PointConstraint : public b4_TypedConstraint
{
#ifdef IN_PARALLELL_SOLVER
public:
#endif

	b4_Vector3 m_pivotInA;
	b4_Vector3 m_pivotInB;

	int m_flags;
	b4_Scalar m_erp;
	b4_Scalar m_cfm;

public:
	B4_DECLARE_ALIGNED_ALLOCATOR();

	b4_ConstraintSetting m_setting;

	b4_Point2PointConstraint(int rbA, int rbB, const b4_Vector3& pivotInA, const b4_Vector3& pivotInB);

	//b4_Point2PointConstraint(int  rbA,const b4_Vector3& pivotInA);

	virtual void getInfo1(b4_ConstraintInfo1 * info, const b4_RigidBodyData* bodies);

	void getInfo1NonVirtual(b4_ConstraintInfo1 * info, const b4_RigidBodyData* bodies);

	virtual void getInfo2(b4_ConstraintInfo2 * info, const b4_RigidBodyData* bodies);

	void getInfo2NonVirtual(b4_ConstraintInfo2 * info, const b4_Transform& body0_trans, const b4_Transform& body1_trans);

	void updateRHS(b4_Scalar timeStep);

	void setPivotA(const b4_Vector3& pivotA)
	{
		m_pivotInA = pivotA;
	}

	void setPivotB(const b4_Vector3& pivotB)
	{
		m_pivotInB = pivotB;
	}

	const b4_Vector3& getPivotInA() const
	{
		return m_pivotInA;
	}

	const b4_Vector3& getPivotInB() const
	{
		return m_pivotInB;
	}

	///override the default global value of a parameter (such as ERP or CFM), optionally provide the axis (0..5).
	///If no axis is provided, it uses the default axis for this constraint.
	virtual void setParam(int num, b4_Scalar value, int axis = -1);
	///return the local value of parameter
	virtual b4_Scalar getParam(int num, int axis = -1) const;

	//	virtual	int	calculateSerializeBufferSize() const;

	///fills the dataBuffer and returns the struct name (and 0 on failure)
	//	virtual	const char*	serialize(void* dataBuffer, b4_Serializer* serializer) const;
};

///do not change those serialization structures, it requires an updated sBulletDNAstr/sBulletDNAstr64
struct b4_Point2PointConstraintFloatData
{
	b4_TypedConstraintData m_typeConstraintData;
	b4_Vector3FloatData m_pivotInA;
	b4_Vector3FloatData m_pivotInB;
};

///do not change those serialization structures, it requires an updated sBulletDNAstr/sBulletDNAstr64
struct b4_Point2PointConstraintDoubleData
{
	b4_TypedConstraintData m_typeConstraintData;
	b4_Vector3DoubleData m_pivotInA;
	b4_Vector3DoubleData m_pivotInB;
};

/*
B4_FORCE_INLINE	int	b4_Point2PointConstraint::calculateSerializeBufferSize() const
{
	return sizeof(b4_Point2PointConstraintData);

}

	///fills the dataBuffer and returns the struct name (and 0 on failure)
B4_FORCE_INLINE	const char*	b4_Point2PointConstraint::serialize(void* dataBuffer, b4_Serializer* serializer) const
{
	b4_Point2PointConstraintData* p2pData = (b4_Point2PointConstraintData*)dataBuffer;

	b4_TypedConstraint::serialize(&p2pData->m_typeConstraintData,serializer);
	m_pivotInA.serialize(p2pData->m_pivotInA);
	m_pivotInB.serialize(p2pData->m_pivotInB);

	return b4_Point2PointConstraintDataName;
}
*/

#endif  //B4_POINT2POINTCONSTRAINT_H
