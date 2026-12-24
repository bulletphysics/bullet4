/*
Copyright (c) 2003-2006 Gino van den Bergen / Erwin Coumans  https://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_AABB_UTIL2
#define B4_AABB_UTIL2

#include "bullet4/common/transform.h"
#include "bullet4/common/vector3.h"
#include "bullet4/common/min_max.h"

B4_FORCE_INLINE void b4_AabbExpand(b4_Vector3& aabbMin,
								  b4_Vector3& aabbMax,
								  const b4_Vector3& expansionMin,
								  const b4_Vector3& expansionMax)
{
	aabbMin = aabbMin + expansionMin;
	aabbMax = aabbMax + expansionMax;
}

/// conservative test for overlap between two aabbs
B4_FORCE_INLINE bool b4_TestPointAgainstAabb2(const b4_Vector3& aabbMin1, const b4_Vector3& aabbMax1,
											 const b4_Vector3& point)
{
	bool overlap = true;
	overlap = (aabbMin1.getX() > point.getX() || aabbMax1.getX() < point.getX()) ? false : overlap;
	overlap = (aabbMin1.getZ() > point.getZ() || aabbMax1.getZ() < point.getZ()) ? false : overlap;
	overlap = (aabbMin1.getY() > point.getY() || aabbMax1.getY() < point.getY()) ? false : overlap;
	return overlap;
}

/// conservative test for overlap between two aabbs
B4_FORCE_INLINE bool b4_TestAabbAgainstAabb2(const b4_Vector3& aabbMin1, const b4_Vector3& aabbMax1,
											const b4_Vector3& aabbMin2, const b4_Vector3& aabbMax2)
{
	bool overlap = true;
	overlap = (aabbMin1.getX() > aabbMax2.getX() || aabbMax1.getX() < aabbMin2.getX()) ? false : overlap;
	overlap = (aabbMin1.getZ() > aabbMax2.getZ() || aabbMax1.getZ() < aabbMin2.getZ()) ? false : overlap;
	overlap = (aabbMin1.getY() > aabbMax2.getY() || aabbMax1.getY() < aabbMin2.getY()) ? false : overlap;
	return overlap;
}

/// conservative test for overlap between triangle and aabb
B4_FORCE_INLINE bool b4_TestTriangleAgainstAabb2(const b4_Vector3* vertices,
												const b4_Vector3& aabbMin, const b4_Vector3& aabbMax)
{
	const b4_Vector3& p1 = vertices[0];
	const b4_Vector3& p2 = vertices[1];
	const b4_Vector3& p3 = vertices[2];

	if (b4_Min(b4_Min(p1[0], p2[0]), p3[0]) > aabbMax[0]) return false;
	if (b4_Max(b4_Max(p1[0], p2[0]), p3[0]) < aabbMin[0]) return false;

	if (b4_Min(b4_Min(p1[2], p2[2]), p3[2]) > aabbMax[2]) return false;
	if (b4_Max(b4_Max(p1[2], p2[2]), p3[2]) < aabbMin[2]) return false;

	if (b4_Min(b4_Min(p1[1], p2[1]), p3[1]) > aabbMax[1]) return false;
	if (b4_Max(b4_Max(p1[1], p2[1]), p3[1]) < aabbMin[1]) return false;
	return true;
}

B4_FORCE_INLINE int b4_Outcode(const b4_Vector3& p, const b4_Vector3& halfExtent)
{
	return (p.getX() < -halfExtent.getX() ? 0x01 : 0x0) |
		   (p.getX() > halfExtent.getX() ? 0x08 : 0x0) |
		   (p.getY() < -halfExtent.getY() ? 0x02 : 0x0) |
		   (p.getY() > halfExtent.getY() ? 0x10 : 0x0) |
		   (p.getZ() < -halfExtent.getZ() ? 0x4 : 0x0) |
		   (p.getZ() > halfExtent.getZ() ? 0x20 : 0x0);
}

B4_FORCE_INLINE bool b4_RayAabb2(const b4_Vector3& rayFrom,
								const b4_Vector3& rayInvDirection,
								const unsigned int raySign[3],
								const b4_Vector3 bounds[2],
								b4_Scalar& tmin,
								b4_Scalar lambda_min,
								b4_Scalar lambda_max)
{
	b4_Scalar tmax, tymin, tymax, tzmin, tzmax;
	tmin = (bounds[raySign[0]].getX() - rayFrom.getX()) * rayInvDirection.getX();
	tmax = (bounds[1 - raySign[0]].getX() - rayFrom.getX()) * rayInvDirection.getX();
	tymin = (bounds[raySign[1]].getY() - rayFrom.getY()) * rayInvDirection.getY();
	tymax = (bounds[1 - raySign[1]].getY() - rayFrom.getY()) * rayInvDirection.getY();

	if ((tmin > tymax) || (tymin > tmax))
		return false;

	if (tymin > tmin)
		tmin = tymin;

	if (tymax < tmax)
		tmax = tymax;

	tzmin = (bounds[raySign[2]].getZ() - rayFrom.getZ()) * rayInvDirection.getZ();
	tzmax = (bounds[1 - raySign[2]].getZ() - rayFrom.getZ()) * rayInvDirection.getZ();

	if ((tmin > tzmax) || (tzmin > tmax))
		return false;
	if (tzmin > tmin)
		tmin = tzmin;
	if (tzmax < tmax)
		tmax = tzmax;
	return ((tmin < lambda_max) && (tmax > lambda_min));
}

B4_FORCE_INLINE bool b4_RayAabb(const b4_Vector3& rayFrom,
							   const b4_Vector3& rayTo,
							   const b4_Vector3& aabbMin,
							   const b4_Vector3& aabbMax,
							   b4_Scalar& param, b4_Vector3& normal)
{
	b4_Vector3 aabbHalfExtent = (aabbMax - aabbMin) * b4_Scalar(0.5);
	b4_Vector3 aabbCenter = (aabbMax + aabbMin) * b4_Scalar(0.5);
	b4_Vector3 source = rayFrom - aabbCenter;
	b4_Vector3 target = rayTo - aabbCenter;
	int sourceOutcode = b4_Outcode(source, aabbHalfExtent);
	int targetOutcode = b4_Outcode(target, aabbHalfExtent);
	if ((sourceOutcode & targetOutcode) == 0x0)
	{
		b4_Scalar lambda_enter = b4_Scalar(0.0);
		b4_Scalar lambda_exit = param;
		b4_Vector3 r = target - source;
		int i;
		b4_Scalar normSign = 1;
		b4_Vector3 hitNormal = b4_MakeVector3(0, 0, 0);
		int bit = 1;

		for (int j = 0; j < 2; j++)
		{
			for (i = 0; i != 3; ++i)
			{
				if (sourceOutcode & bit)
				{
					b4_Scalar lambda = (-source[i] - aabbHalfExtent[i] * normSign) / r[i];
					if (lambda_enter <= lambda)
					{
						lambda_enter = lambda;
						hitNormal.setValue(0, 0, 0);
						hitNormal[i] = normSign;
					}
				}
				else if (targetOutcode & bit)
				{
					b4_Scalar lambda = (-source[i] - aabbHalfExtent[i] * normSign) / r[i];
					b4_SetMin(lambda_exit, lambda);
				}
				bit <<= 1;
			}
			normSign = b4_Scalar(-1.);
		}
		if (lambda_enter <= lambda_exit)
		{
			param = lambda_enter;
			normal = hitNormal;
			return true;
		}
	}
	return false;
}

B4_FORCE_INLINE void b4_TransformAabb(const b4_Vector3& halfExtents, b4_Scalar margin, const b4_Transform& t, b4_Vector3& aabbMinOut, b4_Vector3& aabbMaxOut)
{
	b4_Vector3 halfExtentsWithMargin = halfExtents + b4_MakeVector3(margin, margin, margin);
	b4_Matrix3x3 abs_b = t.getBasis().absolute();
	b4_Vector3 center = t.getOrigin();
	b4_Vector3 extent = halfExtentsWithMargin.dot3(abs_b[0], abs_b[1], abs_b[2]);
	aabbMinOut = center - extent;
	aabbMaxOut = center + extent;
}

B4_FORCE_INLINE void b4_TransformAabb(const b4_Vector3& localAabbMin, const b4_Vector3& localAabbMax, b4_Scalar margin, const b4_Transform& trans, b4_Vector3& aabbMinOut, b4_Vector3& aabbMaxOut)
{
	//b4_Assert(localAabbMin.getX() <= localAabbMax.getX());
	//b4_Assert(localAabbMin.getY() <= localAabbMax.getY());
	//b4_Assert(localAabbMin.getZ() <= localAabbMax.getZ());
	b4_Vector3 localHalfExtents = b4_Scalar(0.5) * (localAabbMax - localAabbMin);
	localHalfExtents += b4_MakeVector3(margin, margin, margin);

	b4_Vector3 localCenter = b4_Scalar(0.5) * (localAabbMax + localAabbMin);
	b4_Matrix3x3 abs_b = trans.getBasis().absolute();
	b4_Vector3 center = trans(localCenter);
	b4_Vector3 extent = localHalfExtents.dot3(abs_b[0], abs_b[1], abs_b[2]);
	aabbMinOut = center - extent;
	aabbMaxOut = center + extent;
}

#define B4_USE_BANCHLESS 1
#ifdef B4_USE_BANCHLESS
//This block replaces the block below and uses no branches, and replaces the 8 bit return with a 32 bit return for improved performance (~3x on XBox 360)
B4_FORCE_INLINE unsigned b4_TestQuantizedAabbAgainstQuantizedAabb(const unsigned short int* aabbMin1, const unsigned short int* aabbMax1, const unsigned short int* aabbMin2, const unsigned short int* aabbMax2)
{
	return static_cast<unsigned int>(b4_Select((unsigned)((aabbMin1[0] <= aabbMax2[0]) & (aabbMax1[0] >= aabbMin2[0]) & (aabbMin1[2] <= aabbMax2[2]) & (aabbMax1[2] >= aabbMin2[2]) & (aabbMin1[1] <= aabbMax2[1]) & (aabbMax1[1] >= aabbMin2[1])),
											  1, 0));
}
#else
B4_FORCE_INLINE bool b4_TestQuantizedAabbAgainstQuantizedAabb(const unsigned short int* aabbMin1, const unsigned short int* aabbMax1, const unsigned short int* aabbMin2, const unsigned short int* aabbMax2)
{
	bool overlap = true;
	overlap = (aabbMin1[0] > aabbMax2[0] || aabbMax1[0] < aabbMin2[0]) ? false : overlap;
	overlap = (aabbMin1[2] > aabbMax2[2] || aabbMax1[2] < aabbMin2[2]) ? false : overlap;
	overlap = (aabbMin1[1] > aabbMax2[1] || aabbMax1[1] < aabbMin2[1]) ? false : overlap;
	return overlap;
}
#endif  //B4_USE_BANCHLESS

#endif  //B4_AABB_UTIL2
