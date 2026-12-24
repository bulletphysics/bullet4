/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2011 Advanced Micro Devices, Inc.  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_GRAHAM_SCAN_2D_CONVEX_HULL_H
#define B4_GRAHAM_SCAN_2D_CONVEX_HULL_H

#include "bullet4/common/vector3.h"
#include "bullet4/common/aligned_object_array.h"

struct b4_GrahamVector3 : public b4_Vector3
{
	b4_GrahamVector3(const b4_Vector3& org, int orgIndex)
		: b4_Vector3(org),
		  m_orgIndex(orgIndex)
	{
	}
	b4_Scalar m_angle;
	int m_orgIndex;
};

struct b4_AngleCompareFunc
{
	b4_Vector3 m_anchor;
	b4_AngleCompareFunc(const b4_Vector3& anchor)
		: m_anchor(anchor)
	{
	}
	bool operator()(const b4_GrahamVector3& a, const b4_GrahamVector3& b) const
	{
		if (a.m_angle != b.m_angle)
			return a.m_angle < b.m_angle;
		else
		{
			b4_Scalar al = (a - m_anchor).length2();
			b4_Scalar bl = (b - m_anchor).length2();
			if (al != bl)
				return al < bl;
			else
			{
				return a.m_orgIndex < b.m_orgIndex;
			}
		}
	}
};

inline void b4_GrahamScanConvexHull2D(b4_AlignedObjectArray<b4_GrahamVector3>& originalPoints, b4_AlignedObjectArray<b4_GrahamVector3>& hull, const b4_Vector3& normalAxis)
{
	b4_Vector3 axis0, axis1;
	b4_PlaneSpace1(normalAxis, axis0, axis1);

	if (originalPoints.size() <= 1)
	{
		for (int i = 0; i < originalPoints.size(); i++)
			hull.push_back(originalPoints[0]);
		return;
	}
	//step1 : find anchor point with smallest projection on axis0 and move it to first location
	for (int i = 0; i < originalPoints.size(); i++)
	{
		//		const b4_Vector3& left = originalPoints[i];
		//		const b4_Vector3& right = originalPoints[0];
		b4_Scalar projL = originalPoints[i].dot(axis0);
		b4_Scalar projR = originalPoints[0].dot(axis0);
		if (projL < projR)
		{
			originalPoints.swap(0, i);
		}
	}

	//also precompute angles
	originalPoints[0].m_angle = -1e30f;
	for (int i = 1; i < originalPoints.size(); i++)
	{
		b4_Vector3 xvec = axis0;
		b4_Vector3 ar = originalPoints[i] - originalPoints[0];
		originalPoints[i].m_angle = b4_Cross(xvec, ar).dot(normalAxis) / ar.length();
	}

	//step 2: sort all points, based on 'angle' with this anchor
	b4_AngleCompareFunc comp(originalPoints[0]);
	originalPoints.quickSortInternal(comp, 1, originalPoints.size() - 1);

	int i;
	for (i = 0; i < 2; i++)
		hull.push_back(originalPoints[i]);

	//step 3: keep all 'convex' points and discard concave points (using back tracking)
	for (; i != originalPoints.size(); i++)
	{
		bool isConvex = false;
		while (!isConvex && hull.size() > 1)
		{
			b4_Vector3& a = hull[hull.size() - 2];
			b4_Vector3& b = hull[hull.size() - 1];
			isConvex = b4_Cross(a - b, a - originalPoints[i]).dot(normalAxis) > 0;
			if (!isConvex)
				hull.pop_back();
			else
				hull.push_back(originalPoints[i]);
		}
	}
}

#endif  //B4_GRAHAM_SCAN_2D_CONVEX_HULL_H
