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

#ifndef B4_JACOBIAN_ENTRY_H
#define B4_JACOBIAN_ENTRY_H

#include "bullet4/common/matrix3x3.h"

//notes:
// Another memory optimization would be to store m_1MinvJt in the remaining 3 w components
// which makes the b4_JacobianEntry memory layout 16 bytes
// if you only are interested in angular part, just feed massInvA and massInvB zero

/// Jacobian entry is an abstraction that allows to describe constraints
/// it can be used in combination with a constraint solver
/// Can be used to relate the effect of an impulse to the constraint error
B4_ATTRIBUTE_ALIGNED16(class)
b4_JacobianEntry
{
public:
	b4_JacobianEntry(){};
	//constraint between two different rigidbodies
	b4_JacobianEntry(
		const b4_Matrix3x3& world2A,
		const b4_Matrix3x3& world2B,
		const b4_Vector3& rel_pos1, const b4_Vector3& rel_pos2,
		const b4_Vector3& jointAxis,
		const b4_Vector3& inertiaInvA,
		const b4_Scalar massInvA,
		const b4_Vector3& inertiaInvB,
		const b4_Scalar massInvB)
		: m_linearJointAxis(jointAxis)
	{
		m_aJ = world2A * (rel_pos1.cross(m_linearJointAxis));
		m_bJ = world2B * (rel_pos2.cross(-m_linearJointAxis));
		m_0MinvJt = inertiaInvA * m_aJ;
		m_1MinvJt = inertiaInvB * m_bJ;
		m_Adiag = massInvA + m_0MinvJt.dot(m_aJ) + massInvB + m_1MinvJt.dot(m_bJ);

		b4_Assert(m_Adiag > b4_Scalar(0.0));
	}

	//angular constraint between two different rigidbodies
	b4_JacobianEntry(const b4_Vector3& jointAxis,
					const b4_Matrix3x3& world2A,
					const b4_Matrix3x3& world2B,
					const b4_Vector3& inertiaInvA,
					const b4_Vector3& inertiaInvB)
		: m_linearJointAxis(b4_MakeVector3(b4_Scalar(0.), b4_Scalar(0.), b4_Scalar(0.)))
	{
		m_aJ = world2A * jointAxis;
		m_bJ = world2B * -jointAxis;
		m_0MinvJt = inertiaInvA * m_aJ;
		m_1MinvJt = inertiaInvB * m_bJ;
		m_Adiag = m_0MinvJt.dot(m_aJ) + m_1MinvJt.dot(m_bJ);

		b4_Assert(m_Adiag > b4_Scalar(0.0));
	}

	//angular constraint between two different rigidbodies
	b4_JacobianEntry(const b4_Vector3& axisInA,
					const b4_Vector3& axisInB,
					const b4_Vector3& inertiaInvA,
					const b4_Vector3& inertiaInvB)
		: m_linearJointAxis(b4_MakeVector3(b4_Scalar(0.), b4_Scalar(0.), b4_Scalar(0.))), m_aJ(axisInA), m_bJ(-axisInB)
	{
		m_0MinvJt = inertiaInvA * m_aJ;
		m_1MinvJt = inertiaInvB * m_bJ;
		m_Adiag = m_0MinvJt.dot(m_aJ) + m_1MinvJt.dot(m_bJ);

		b4_Assert(m_Adiag > b4_Scalar(0.0));
	}

	//constraint on one rigidbody
	b4_JacobianEntry(
		const b4_Matrix3x3& world2A,
		const b4_Vector3& rel_pos1, const b4_Vector3& rel_pos2,
		const b4_Vector3& jointAxis,
		const b4_Vector3& inertiaInvA,
		const b4_Scalar massInvA)
		: m_linearJointAxis(jointAxis)
	{
		m_aJ = world2A * (rel_pos1.cross(jointAxis));
		m_bJ = world2A * (rel_pos2.cross(-jointAxis));
		m_0MinvJt = inertiaInvA * m_aJ;
		m_1MinvJt = b4_MakeVector3(b4_Scalar(0.), b4_Scalar(0.), b4_Scalar(0.));
		m_Adiag = massInvA + m_0MinvJt.dot(m_aJ);

		b4_Assert(m_Adiag > b4_Scalar(0.0));
	}

	b4_Scalar getDiagonal() const { return m_Adiag; }

	// for two constraints on the same rigidbody (for example vehicle friction)
	b4_Scalar getNonDiagonal(const b4_JacobianEntry& jacB, const b4_Scalar massInvA) const
	{
		const b4_JacobianEntry& jacA = *this;
		b4_Scalar lin = massInvA * jacA.m_linearJointAxis.dot(jacB.m_linearJointAxis);
		b4_Scalar ang = jacA.m_0MinvJt.dot(jacB.m_aJ);
		return lin + ang;
	}

	// for two constraints on sharing two same rigidbodies (for example two contact points between two rigidbodies)
	b4_Scalar getNonDiagonal(const b4_JacobianEntry& jacB, const b4_Scalar massInvA, const b4_Scalar massInvB) const
	{
		const b4_JacobianEntry& jacA = *this;
		b4_Vector3 lin = jacA.m_linearJointAxis * jacB.m_linearJointAxis;
		b4_Vector3 ang0 = jacA.m_0MinvJt * jacB.m_aJ;
		b4_Vector3 ang1 = jacA.m_1MinvJt * jacB.m_bJ;
		b4_Vector3 lin0 = massInvA * lin;
		b4_Vector3 lin1 = massInvB * lin;
		b4_Vector3 sum = ang0 + ang1 + lin0 + lin1;
		return sum[0] + sum[1] + sum[2];
	}

	b4_Scalar getRelativeVelocity(const b4_Vector3& linvelA, const b4_Vector3& angvelA, const b4_Vector3& linvelB, const b4_Vector3& angvelB)
	{
		b4_Vector3 linrel = linvelA - linvelB;
		b4_Vector3 angvela = angvelA * m_aJ;
		b4_Vector3 angvelb = angvelB * m_bJ;
		linrel *= m_linearJointAxis;
		angvela += angvelb;
		angvela += linrel;
		b4_Scalar rel_vel2 = angvela[0] + angvela[1] + angvela[2];
		return rel_vel2 + B4_EPSILON;
	}
	//private:

	b4_Vector3 m_linearJointAxis;
	b4_Vector3 m_aJ;
	b4_Vector3 m_bJ;
	b4_Vector3 m_0MinvJt;
	b4_Vector3 m_1MinvJt;
	//Optimization: can be stored in the w/last component of one of the vectors
	b4_Scalar m_Adiag;
};

#endif  //B4_JACOBIAN_ENTRY_H
