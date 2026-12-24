/*
Copyright (c) 2003-2013 Gino van den Bergen / Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_TRANSFORM_UTIL_H
#define B4_TRANSFORM_UTIL_H

#include "transform.h"
#define B4_ANGULAR_MOTION_THRESHOLD b4_Scalar(0.5) * B4_HALF_PI

B4_FORCE_INLINE b4_Vector3 b4_AabbSupport(const b4_Vector3& halfExtents, const b4_Vector3& supportDir)
{
	return b4_MakeVector3(supportDir.getX() < b4_Scalar(0.0) ? -halfExtents.getX() : halfExtents.getX(),
						 supportDir.getY() < b4_Scalar(0.0) ? -halfExtents.getY() : halfExtents.getY(),
						 supportDir.getZ() < b4_Scalar(0.0) ? -halfExtents.getZ() : halfExtents.getZ());
}

/// Utils related to temporal transforms
class b4_TransformUtil
{
public:
	static void integrateTransform(const b4_Transform& curTrans, const b4_Vector3& linvel, const b4_Vector3& angvel, b4_Scalar timeStep, b4_Transform& predictedTransform)
	{
		predictedTransform.setOrigin(curTrans.getOrigin() + linvel * timeStep);
		//	#define QUATERNION_DERIVATIVE
#ifdef QUATERNION_DERIVATIVE
		b4_Quaternion predictedOrn = curTrans.getRotation();
		predictedOrn += (angvel * predictedOrn) * (timeStep * b4_Scalar(0.5));
		predictedOrn.normalize();
#else
		//Exponential map
		//google for "Practical Parameterization of Rotations Using the Exponential Map", F. Sebastian Grassia

		b4_Vector3 axis;
		b4_Scalar fAngle = angvel.length();
		//limit the angular motion
		if (fAngle * timeStep > B4_ANGULAR_MOTION_THRESHOLD)
		{
			fAngle = B4_ANGULAR_MOTION_THRESHOLD / timeStep;
		}

		if (fAngle < b4_Scalar(0.001))
		{
			// use Taylor's expansions of sync function
			axis = angvel * (b4_Scalar(0.5) * timeStep - (timeStep * timeStep * timeStep) * (b4_Scalar(0.020833333333)) * fAngle * fAngle);
		}
		else
		{
			// sync(fAngle) = sin(c*fAngle)/t
			axis = angvel * (b4_Sin(b4_Scalar(0.5) * fAngle * timeStep) / fAngle);
		}
		b4_Quaternion dorn(axis.getX(), axis.getY(), axis.getZ(), b4_Cos(fAngle * timeStep * b4_Scalar(0.5)));
		b4_Quaternion orn0 = curTrans.getRotation();

		b4_Quaternion predictedOrn = dorn * orn0;
		predictedOrn.normalize();
#endif
		predictedTransform.setRotation(predictedOrn);
	}

	static void calculateVelocityQuaternion(const b4_Vector3& pos0, const b4_Vector3& pos1, const b4_Quaternion& orn0, const b4_Quaternion& orn1, b4_Scalar timeStep, b4_Vector3& linVel, b4_Vector3& angVel)
	{
		linVel = (pos1 - pos0) / timeStep;
		b4_Vector3 axis;
		b4_Scalar angle;
		if (orn0 != orn1)
		{
			calculateDiffAxisAngleQuaternion(orn0, orn1, axis, angle);
			angVel = axis * angle / timeStep;
		}
		else
		{
			angVel.setValue(0, 0, 0);
		}
	}

	static void calculateDiffAxisAngleQuaternion(const b4_Quaternion& orn0, const b4_Quaternion& orn1a, b4_Vector3& axis, b4_Scalar& angle)
	{
		b4_Quaternion orn1 = orn0.nearest(orn1a);
		b4_Quaternion dorn = orn1 * orn0.inverse();
		angle = dorn.getAngle();
		axis = b4_MakeVector3(dorn.getX(), dorn.getY(), dorn.getZ());
		axis[3] = b4_Scalar(0.);
		//check for axis length
		b4_Scalar len = axis.length2();
		if (len < B4_EPSILON * B4_EPSILON)
			axis = b4_MakeVector3(b4_Scalar(1.), b4_Scalar(0.), b4_Scalar(0.));
		else
			axis /= b4_Sqrt(len);
	}

	static void calculateVelocity(const b4_Transform& transform0, const b4_Transform& transform1, b4_Scalar timeStep, b4_Vector3& linVel, b4_Vector3& angVel)
	{
		linVel = (transform1.getOrigin() - transform0.getOrigin()) / timeStep;
		b4_Vector3 axis;
		b4_Scalar angle;
		calculateDiffAxisAngle(transform0, transform1, axis, angle);
		angVel = axis * angle / timeStep;
	}

	static void calculateDiffAxisAngle(const b4_Transform& transform0, const b4_Transform& transform1, b4_Vector3& axis, b4_Scalar& angle)
	{
		b4_Matrix3x3 dmat = transform1.getBasis() * transform0.getBasis().inverse();
		b4_Quaternion dorn;
		dmat.getRotation(dorn);

		///floating point inaccuracy can lead to w component > 1..., which breaks
		dorn.normalize();

		angle = dorn.getAngle();
		axis = b4_MakeVector3(dorn.getX(), dorn.getY(), dorn.getZ());
		axis[3] = b4_Scalar(0.);
		//check for axis length
		b4_Scalar len = axis.length2();
		if (len < B4_EPSILON * B4_EPSILON)
			axis = b4_MakeVector3(b4_Scalar(1.), b4_Scalar(0.), b4_Scalar(0.));
		else
			axis /= b4_Sqrt(len);
	}
};

///The b4_ConvexSeparatingDistanceUtil can help speed up convex collision detection
///by conservatively updating a cached separating distance/vector instead of re-calculating the closest distance
class b4_ConvexSeparatingDistanceUtil
{
	b4_Quaternion m_ornA;
	b4_Quaternion m_ornB;
	b4_Vector3 m_posA;
	b4_Vector3 m_posB;

	b4_Vector3 m_separatingNormal;

	b4_Scalar m_boundingRadiusA;
	b4_Scalar m_boundingRadiusB;
	b4_Scalar m_separatingDistance;

public:
	b4_ConvexSeparatingDistanceUtil(b4_Scalar boundingRadiusA, b4_Scalar boundingRadiusB)
		: m_boundingRadiusA(boundingRadiusA),
		  m_boundingRadiusB(boundingRadiusB),
		  m_separatingDistance(0.f)
	{
	}

	b4_Scalar getConservativeSeparatingDistance()
	{
		return m_separatingDistance;
	}

	void updateSeparatingDistance(const b4_Transform& transA, const b4_Transform& transB)
	{
		const b4_Vector3& toPosA = transA.getOrigin();
		const b4_Vector3& toPosB = transB.getOrigin();
		b4_Quaternion toOrnA = transA.getRotation();
		b4_Quaternion toOrnB = transB.getRotation();

		if (m_separatingDistance > 0.f)
		{
			b4_Vector3 linVelA, angVelA, linVelB, angVelB;
			b4_TransformUtil::calculateVelocityQuaternion(m_posA, toPosA, m_ornA, toOrnA, b4_Scalar(1.), linVelA, angVelA);
			b4_TransformUtil::calculateVelocityQuaternion(m_posB, toPosB, m_ornB, toOrnB, b4_Scalar(1.), linVelB, angVelB);
			b4_Scalar maxAngularProjectedVelocity = angVelA.length() * m_boundingRadiusA + angVelB.length() * m_boundingRadiusB;
			b4_Vector3 relLinVel = (linVelB - linVelA);
			b4_Scalar relLinVelocLength = relLinVel.dot(m_separatingNormal);
			if (relLinVelocLength < 0.f)
			{
				relLinVelocLength = 0.f;
			}

			b4_Scalar projectedMotion = maxAngularProjectedVelocity + relLinVelocLength;
			m_separatingDistance -= projectedMotion;
		}

		m_posA = toPosA;
		m_posB = toPosB;
		m_ornA = toOrnA;
		m_ornB = toOrnB;
	}

	void initSeparatingDistance(const b4_Vector3& separatingVector, b4_Scalar separatingDistance, const b4_Transform& transA, const b4_Transform& transB)
	{
		m_separatingDistance = separatingDistance;

		if (m_separatingDistance > 0.f)
		{
			m_separatingNormal = separatingVector;

			const b4_Vector3& toPosA = transA.getOrigin();
			const b4_Vector3& toPosB = transB.getOrigin();
			b4_Quaternion toOrnA = transA.getRotation();
			b4_Quaternion toOrnB = transB.getRotation();
			m_posA = toPosA;
			m_posB = toPosB;
			m_ornA = toOrnA;
			m_ornB = toOrnB;
		}
	}
};

#endif  //B4_TRANSFORM_UTIL_H
