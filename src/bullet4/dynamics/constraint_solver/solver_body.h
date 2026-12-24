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

#ifndef B4_SOLVER_BODY_H
#define B4_SOLVER_BODY_H

#include "bullet4/common/vector3.h"
#include "bullet4/common/matrix3x3.h"

#include "bullet4/common/aligned_allocator.h"
#include "bullet4/common/transform_util.h"

///Until we get other contributions, only use SIMD on Windows, when using Visual Studio 2008 or later, and not double precision
#ifdef B4_USE_SSE
#define USE_SIMD 1
#endif  //

#ifdef USE_SIMD

struct b4_SimdScalar
{
	B4_FORCE_INLINE b4_SimdScalar()
	{
	}

	B4_FORCE_INLINE b4_SimdScalar(float fl)
		: m_vec128(_mm_set1_ps(fl))
	{
	}

	B4_FORCE_INLINE b4_SimdScalar(__m128 v128)
		: m_vec128(v128)
	{
	}
	union {
		__m128 m_vec128;
		float m_floats[4];
		float x, y, z, w;
		int m_ints[4];
		b4_Scalar m_unusedPadding;
	};
	B4_FORCE_INLINE __m128 get128()
	{
		return m_vec128;
	}

	B4_FORCE_INLINE const __m128 get128() const
	{
		return m_vec128;
	}

	B4_FORCE_INLINE void set128(__m128 v128)
	{
		m_vec128 = v128;
	}

	B4_FORCE_INLINE operator __m128()
	{
		return m_vec128;
	}
	B4_FORCE_INLINE operator const __m128() const
	{
		return m_vec128;
	}

	B4_FORCE_INLINE operator float() const
	{
		return m_floats[0];
	}
};

///@brief Return the elementwise product of two b4_SimdScalar
B4_FORCE_INLINE b4_SimdScalar
operator*(const b4_SimdScalar& v1, const b4_SimdScalar& v2)
{
	return b4_SimdScalar(_mm_mul_ps(v1.get128(), v2.get128()));
}

///@brief Return the elementwise product of two b4_SimdScalar
B4_FORCE_INLINE b4_SimdScalar
operator+(const b4_SimdScalar& v1, const b4_SimdScalar& v2)
{
	return b4_SimdScalar(_mm_add_ps(v1.get128(), v2.get128()));
}

#else
#define b4_SimdScalar b4_Scalar
#endif

///The b4_SolverBody is an internal datastructure for the constraint solver. Only necessary data is packed to increase cache coherence/performance.
B4_ATTRIBUTE_ALIGNED16(struct)
b4_SolverBody
{
	B4_DECLARE_ALIGNED_ALLOCATOR();
	b4_Transform m_worldTransform;
	b4_Vector3 m_deltaLinearVelocity;
	b4_Vector3 m_deltaAngularVelocity;
	b4_Vector3 m_angularFactor;
	b4_Vector3 m_linearFactor;
	b4_Vector3 m_invMass;
	b4_Vector3 m_pushVelocity;
	b4_Vector3 m_turnVelocity;
	b4_Vector3 m_linearVelocity;
	b4_Vector3 m_angularVelocity;

	union {
		void* m_originalBody;
		int m_originalBodyIndex;
	};

	int padding[3];

	void setWorldTransform(const b4_Transform& worldTransform)
	{
		m_worldTransform = worldTransform;
	}

	const b4_Transform& getWorldTransform() const
	{
		return m_worldTransform;
	}

	B4_FORCE_INLINE void getVelocityInLocalPointObsolete(const b4_Vector3& rel_pos, b4_Vector3& velocity) const
	{
		if (m_originalBody)
			velocity = m_linearVelocity + m_deltaLinearVelocity + (m_angularVelocity + m_deltaAngularVelocity).cross(rel_pos);
		else
			velocity.setValue(0, 0, 0);
	}

	B4_FORCE_INLINE void getAngularVelocity(b4_Vector3 & angVel) const
	{
		if (m_originalBody)
			angVel = m_angularVelocity + m_deltaAngularVelocity;
		else
			angVel.setValue(0, 0, 0);
	}

	//Optimization for the iterative solver: avoid calculating constant terms involving inertia, normal, relative position
	B4_FORCE_INLINE void applyImpulse(const b4_Vector3& linearComponent, const b4_Vector3& angularComponent, const b4_Scalar impulseMagnitude)
	{
		if (m_originalBody)
		{
			m_deltaLinearVelocity += linearComponent * impulseMagnitude * m_linearFactor;
			m_deltaAngularVelocity += angularComponent * (impulseMagnitude * m_angularFactor);
		}
	}

	B4_FORCE_INLINE void internalApplyPushImpulse(const b4_Vector3& linearComponent, const b4_Vector3& angularComponent, b4_Scalar impulseMagnitude)
	{
		if (m_originalBody)
		{
			m_pushVelocity += linearComponent * impulseMagnitude * m_linearFactor;
			m_turnVelocity += angularComponent * (impulseMagnitude * m_angularFactor);
		}
	}

	const b4_Vector3& getDeltaLinearVelocity() const
	{
		return m_deltaLinearVelocity;
	}

	const b4_Vector3& getDeltaAngularVelocity() const
	{
		return m_deltaAngularVelocity;
	}

	const b4_Vector3& getPushVelocity() const
	{
		return m_pushVelocity;
	}

	const b4_Vector3& getTurnVelocity() const
	{
		return m_turnVelocity;
	}

	////////////////////////////////////////////////
	///some internal methods, don't use them

	b4_Vector3& internalGetDeltaLinearVelocity()
	{
		return m_deltaLinearVelocity;
	}

	b4_Vector3& internalGetDeltaAngularVelocity()
	{
		return m_deltaAngularVelocity;
	}

	const b4_Vector3& internalGetAngularFactor() const
	{
		return m_angularFactor;
	}

	const b4_Vector3& internalGetInvMass() const
	{
		return m_invMass;
	}

	void internalSetInvMass(const b4_Vector3& invMass)
	{
		m_invMass = invMass;
	}

	b4_Vector3& internalGetPushVelocity()
	{
		return m_pushVelocity;
	}

	b4_Vector3& internalGetTurnVelocity()
	{
		return m_turnVelocity;
	}

	B4_FORCE_INLINE void internalGetVelocityInLocalPointObsolete(const b4_Vector3& rel_pos, b4_Vector3& velocity) const
	{
		velocity = m_linearVelocity + m_deltaLinearVelocity + (m_angularVelocity + m_deltaAngularVelocity).cross(rel_pos);
	}

	B4_FORCE_INLINE void internalGetAngularVelocity(b4_Vector3 & angVel) const
	{
		angVel = m_angularVelocity + m_deltaAngularVelocity;
	}

	//Optimization for the iterative solver: avoid calculating constant terms involving inertia, normal, relative position
	B4_FORCE_INLINE void internalApplyImpulse(const b4_Vector3& linearComponent, const b4_Vector3& angularComponent, const b4_Scalar impulseMagnitude)
	{
		//if (m_originalBody)
		{
			m_deltaLinearVelocity += linearComponent * impulseMagnitude * m_linearFactor;
			m_deltaAngularVelocity += angularComponent * (impulseMagnitude * m_angularFactor);
		}
	}

	void writebackVelocity()
	{
		//if (m_originalBody>=0)
		{
			m_linearVelocity += m_deltaLinearVelocity;
			m_angularVelocity += m_deltaAngularVelocity;

			//m_originalBody->setCompanionId(-1);
		}
	}

	void writebackVelocityAndTransform(b4_Scalar timeStep, b4_Scalar splitImpulseTurnErp)
	{
		(void)timeStep;
		if (m_originalBody)
		{
			m_linearVelocity += m_deltaLinearVelocity;
			m_angularVelocity += m_deltaAngularVelocity;

			//correct the position/orientation based on push/turn recovery
			b4_Transform newTransform;
			if (m_pushVelocity[0] != 0.f || m_pushVelocity[1] != 0 || m_pushVelocity[2] != 0 || m_turnVelocity[0] != 0.f || m_turnVelocity[1] != 0 || m_turnVelocity[2] != 0)
			{
				//	b4_Quaternion orn = m_worldTransform.getRotation();
				b4_TransformUtil::integrateTransform(m_worldTransform, m_pushVelocity, m_turnVelocity * splitImpulseTurnErp, timeStep, newTransform);
				m_worldTransform = newTransform;
			}
			//m_worldTransform.setRotation(orn);
			//m_originalBody->setCompanionId(-1);
		}
	}
};

#endif  //B4_SOLVER_BODY_H
