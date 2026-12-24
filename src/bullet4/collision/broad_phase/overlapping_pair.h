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

#ifndef B4_OVERLAPPING_PAIR_H
#define B4_OVERLAPPING_PAIR_H

#include "bullet4/common/shared/int4.h"

#define B4_NEW_PAIR_MARKER -1
#define B4_REMOVED_PAIR_MARKER -2

typedef b4_Int4 b4_BroadphasePair;

inline b4_Int4 b4_MakeBroadphasePair(int xx, int yy)
{
	b4_Int4 pair;

	if (xx < yy)
	{
		pair.x = xx;
		pair.y = yy;
	}
	else
	{
		pair.x = yy;
		pair.y = xx;
	}
	pair.z = B4_NEW_PAIR_MARKER;
	pair.w = B4_NEW_PAIR_MARKER;
	return pair;
}

/*struct b4_BroadphasePair : public b4_Int4
{
	explicit b4_BroadphasePair(){}
	
};
*/

class b4_BroadphasePairSortPredicate
{
public:
	bool operator()(const b4_BroadphasePair& a, const b4_BroadphasePair& b) const
	{
		const int uidA0 = a.x;
		const int uidB0 = b.x;
		const int uidA1 = a.y;
		const int uidB1 = b.y;
		return uidA0 > uidB0 || (uidA0 == uidB0 && uidA1 > uidB1);
	}
};

B4_FORCE_INLINE bool operator==(const b4_BroadphasePair& a, const b4_BroadphasePair& b)
{
	return (a.x == b.x) && (a.y == b.y);
}

#endif  //B4_OVERLAPPING_PAIR_H
