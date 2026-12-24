
/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2013 Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_CONTACT_CACHE_H
#define B4_CONTACT_CACHE_H

#include "bullet4/common/vector3.h"
#include "bullet4/common/transform.h"
#include "bullet4/common/aligned_allocator.h"

///maximum contact breaking and merging threshold
extern b4_Scalar gContactBreakingThreshold;

#define MANIFOLD_CACHE_SIZE 4

///b4_ContactCache is a contact point cache, it stays persistent as long as objects are overlapping in the broadphase.
///Those contact points are created by the collision narrow phase.
///The cache can be empty, or hold 1,2,3 or 4 points. Some collision algorithms (GJK) might only add one point at a time.
///updates/refreshes old contact points, and throw them away if necessary (distance becomes too large)
///reduces the cache to 4 points, when more then 4 points are added, using following rules:
///the contact point with deepest penetration is always kept, and it tries to maximuze the area covered by the points
///note that some pairs of objects might have more then one contact manifold.
B4_ATTRIBUTE_ALIGNED16(class)
b4_ContactCache
{
	/// sort cached points so most isolated points come first
	int sortCachedPoints(const b4_Vector3& pt);

public:
	B4_DECLARE_ALIGNED_ALLOCATOR();

	int addManifoldPoint(const b4_Vector3& newPoint);

	/*void replaceContactPoint(const b4_Vector3& newPoint,int insertIndex)
	{
		b4_Assert(validContactDistance(newPoint));
		m_pointCache[insertIndex] = newPoint;
	}
	*/

	static bool validContactDistance(const b4_Vector3& pt);

	/// calculated new worldspace coordinates and depth, and reject points that exceed the collision margin
	static void refreshContactPoints(const b4_Transform& trA, const b4_Transform& trB, struct b4_Contact4Data& newContactCache);

	static void removeContactPoint(struct b4_Contact4Data & newContactCache, int i);
};

#endif  //B4_CONTACT_CACHE_H
