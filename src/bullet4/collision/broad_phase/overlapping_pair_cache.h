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

#ifndef B4_OVERLAPPING_PAIR_CACHE_H
#define B4_OVERLAPPING_PAIR_CACHE_H

#include "bullet4/common/shared/int2.h"
#include "bullet4/common/aligned_object_array.h"

class b4_Dispatcher;
#include "overlapping_pair.h"

typedef b4_AlignedObjectArray<b4_BroadphasePair> b4_BroadphasePairArray;

struct b4_OverlapCallback
{
	virtual ~b4_OverlapCallback()
	{
	}
	//return true for deletion of the pair
	virtual bool processOverlap(b4_BroadphasePair& pair) = 0;
};

struct b4_OverlapFilterCallback
{
	virtual ~b4_OverlapFilterCallback()
	{
	}
	// return true when pairs need collision
	virtual bool needBroadphaseCollision(int proxy0, int proxy1) const = 0;
};

extern int b4_g_removePairs;
extern int b4_g_addedPairs;
extern int b4_g_findPairs;

const int B4_NULL_PAIR = 0xffffffff;

///The b4_OverlappingPairCache provides an interface for overlapping pair management (add, remove, storage), used by the b4_BroadphaseInterface broadphases.
///The b4_HashedOverlappingPairCache and b4_SortedOverlappingPairCache classes are two implementations.
class b4_OverlappingPairCache
{
public:
	virtual ~b4_OverlappingPairCache() {}  // this is needed so we can get to the derived class destructor

	virtual b4_BroadphasePair* getOverlappingPairArrayPtr() = 0;

	virtual const b4_BroadphasePair* getOverlappingPairArrayPtr() const = 0;

	virtual b4_BroadphasePairArray& getOverlappingPairArray() = 0;

	virtual void cleanOverlappingPair(b4_BroadphasePair& pair, b4_Dispatcher* dispatcher) = 0;

	virtual int getNumOverlappingPairs() const = 0;

	virtual void cleanProxyFromPairs(int proxy, b4_Dispatcher* dispatcher) = 0;

	virtual void setOverlapFilterCallback(b4_OverlapFilterCallback* callback) = 0;

	virtual void processAllOverlappingPairs(b4_OverlapCallback*, b4_Dispatcher* dispatcher) = 0;

	virtual b4_BroadphasePair* findPair(int proxy0, int proxy1) = 0;

	virtual bool hasDeferredRemoval() = 0;

	//virtual	void	setInternalGhostPairCallback(b4_OverlappingPairCallback* ghostPairCallback)=0;

	virtual b4_BroadphasePair* addOverlappingPair(int proxy0, int proxy1) = 0;
	virtual void* removeOverlappingPair(int proxy0, int proxy1, b4_Dispatcher* dispatcher) = 0;
	virtual void removeOverlappingPairsContainingProxy(int /*proxy0*/, b4_Dispatcher* /*dispatcher*/) = 0;

	virtual void sortOverlappingPairs(b4_Dispatcher* dispatcher) = 0;
};

/// Hash-space based Pair Cache, thanks to Erin Catto, Box2D, http://www.box2d.org, and Pierre Terdiman, Codercorner, http://codercorner.com
class b4_HashedOverlappingPairCache : public b4_OverlappingPairCache
{
	b4_BroadphasePairArray m_overlappingPairArray;
	b4_OverlapFilterCallback* m_overlapFilterCallback;
	//	bool		m_blockedForChanges;

public:
	b4_HashedOverlappingPairCache();
	virtual ~b4_HashedOverlappingPairCache();

	virtual void removeOverlappingPairsContainingProxy(int proxy, b4_Dispatcher* dispatcher);

	virtual void* removeOverlappingPair(int proxy0, int proxy1, b4_Dispatcher* dispatcher);

	B4_FORCE_INLINE bool needsBroadphaseCollision(int proxy0, int proxy1) const
	{
		if (m_overlapFilterCallback)
			return m_overlapFilterCallback->needBroadphaseCollision(proxy0, proxy1);

		bool collides = true;  //(proxy0->m_collisionFilterGroup & proxy1->m_collisionFilterMask) != 0;
		//collides = collides && (proxy1->m_collisionFilterGroup & proxy0->m_collisionFilterMask);

		return collides;
	}

	// Add a pair and return the new pair. If the pair already exists,
	// no new pair is created and the old one is returned.
	virtual b4_BroadphasePair* addOverlappingPair(int proxy0, int proxy1)
	{
		b4_g_addedPairs++;

		if (!needsBroadphaseCollision(proxy0, proxy1))
			return 0;

		return internalAddPair(proxy0, proxy1);
	}

	void cleanProxyFromPairs(int proxy, b4_Dispatcher* dispatcher);

	virtual void processAllOverlappingPairs(b4_OverlapCallback*, b4_Dispatcher* dispatcher);

	virtual b4_BroadphasePair* getOverlappingPairArrayPtr()
	{
		return &m_overlappingPairArray[0];
	}

	const b4_BroadphasePair* getOverlappingPairArrayPtr() const
	{
		return &m_overlappingPairArray[0];
	}

	b4_BroadphasePairArray& getOverlappingPairArray()
	{
		return m_overlappingPairArray;
	}

	const b4_BroadphasePairArray& getOverlappingPairArray() const
	{
		return m_overlappingPairArray;
	}

	void cleanOverlappingPair(b4_BroadphasePair& pair, b4_Dispatcher* dispatcher);

	b4_BroadphasePair* findPair(int proxy0, int proxy1);

	int GetCount() const { return m_overlappingPairArray.size(); }
	//	b4_BroadphasePair* GetPairs() { return m_pairs; }

	b4_OverlapFilterCallback* getOverlapFilterCallback()
	{
		return m_overlapFilterCallback;
	}

	void setOverlapFilterCallback(b4_OverlapFilterCallback* callback)
	{
		m_overlapFilterCallback = callback;
	}

	int getNumOverlappingPairs() const
	{
		return m_overlappingPairArray.size();
	}

private:
	b4_BroadphasePair* internalAddPair(int proxy0, int proxy1);

	void growTables();

	B4_FORCE_INLINE bool equalsPair(const b4_BroadphasePair& pair, int proxyId1, int proxyId2)
	{
		return pair.x == proxyId1 && pair.y == proxyId2;
	}

	/*
	// Thomas Wang's hash, see: http://www.concentric.net/~Ttwang/tech/inthash.htm
	// This assumes proxyId1 and proxyId2 are 16-bit.
	B4_FORCE_INLINE int getHash(int proxyId1, int proxyId2)
	{
		int key = (proxyId2 << 16) | proxyId1;
		key = ~key + (key << 15);
		key = key ^ (key >> 12);
		key = key + (key << 2);
		key = key ^ (key >> 4);
		key = key * 2057;
		key = key ^ (key >> 16);
		return key;
	}
	*/

	B4_FORCE_INLINE unsigned int getHash(unsigned int proxyId1, unsigned int proxyId2)
	{
		int key = static_cast<int>(((unsigned int)proxyId1) | (((unsigned int)proxyId2) << 16));
		// Thomas Wang's hash

		key += ~(key << 15);
		key ^= (key >> 10);
		key += (key << 3);
		key ^= (key >> 6);
		key += ~(key << 11);
		key ^= (key >> 16);
		return static_cast<unsigned int>(key);
	}

	B4_FORCE_INLINE b4_BroadphasePair* internalFindPair(int proxy0, int proxy1, int hash)
	{
		int proxyId1 = proxy0;
		int proxyId2 = proxy1;
#if 0  // wrong, 'equalsPair' use unsorted uids, copy-past devil striked again. Nat.
		if (proxyId1 > proxyId2) 
			b4_Swap(proxyId1, proxyId2);
#endif

		int index = m_hashTable[hash];

		while (index != B4_NULL_PAIR && equalsPair(m_overlappingPairArray[index], proxyId1, proxyId2) == false)
		{
			index = m_next[index];
		}

		if (index == B4_NULL_PAIR)
		{
			return NULL;
		}

		b4_Assert(index < m_overlappingPairArray.size());

		return &m_overlappingPairArray[index];
	}

	virtual bool hasDeferredRemoval()
	{
		return false;
	}

	/*	virtual	void	setInternalGhostPairCallback(b4_OverlappingPairCallback* ghostPairCallback)
	{
		m_ghostPairCallback = ghostPairCallback;
	}
	*/

	virtual void sortOverlappingPairs(b4_Dispatcher* dispatcher);

protected:
	b4_AlignedObjectArray<int> m_hashTable;
	b4_AlignedObjectArray<int> m_next;
	//	b4_OverlappingPairCallback*	m_ghostPairCallback;
};

///b4_SortedOverlappingPairCache maintains the objects with overlapping AABB
///Typically managed by the Broadphase, Axis3Sweep or b4_SimpleBroadphase
class b4_SortedOverlappingPairCache : public b4_OverlappingPairCache
{
protected:
	//avoid brute-force finding all the time
	b4_BroadphasePairArray m_overlappingPairArray;

	//during the dispatch, check that user doesn't destroy/create proxy
	bool m_blockedForChanges;

	///by default, do the removal during the pair traversal
	bool m_hasDeferredRemoval;

	//if set, use the callback instead of the built in filter in needBroadphaseCollision
	b4_OverlapFilterCallback* m_overlapFilterCallback;

	//		b4_OverlappingPairCallback*	m_ghostPairCallback;

public:
	b4_SortedOverlappingPairCache();
	virtual ~b4_SortedOverlappingPairCache();

	virtual void processAllOverlappingPairs(b4_OverlapCallback*, b4_Dispatcher* dispatcher);

	void* removeOverlappingPair(int proxy0, int proxy1, b4_Dispatcher* dispatcher);

	void cleanOverlappingPair(b4_BroadphasePair& pair, b4_Dispatcher* dispatcher);

	b4_BroadphasePair* addOverlappingPair(int proxy0, int proxy1);

	b4_BroadphasePair* findPair(int proxy0, int proxy1);

	void cleanProxyFromPairs(int proxy, b4_Dispatcher* dispatcher);

	virtual void removeOverlappingPairsContainingProxy(int proxy, b4_Dispatcher* dispatcher);

	inline bool needsBroadphaseCollision(int proxy0, int proxy1) const
	{
		if (m_overlapFilterCallback)
			return m_overlapFilterCallback->needBroadphaseCollision(proxy0, proxy1);

		bool collides = true;  //(proxy0->m_collisionFilterGroup & proxy1->m_collisionFilterMask) != 0;
		//collides = collides && (proxy1->m_collisionFilterGroup & proxy0->m_collisionFilterMask);

		return collides;
	}

	b4_BroadphasePairArray& getOverlappingPairArray()
	{
		return m_overlappingPairArray;
	}

	const b4_BroadphasePairArray& getOverlappingPairArray() const
	{
		return m_overlappingPairArray;
	}

	b4_BroadphasePair* getOverlappingPairArrayPtr()
	{
		return &m_overlappingPairArray[0];
	}

	const b4_BroadphasePair* getOverlappingPairArrayPtr() const
	{
		return &m_overlappingPairArray[0];
	}

	int getNumOverlappingPairs() const
	{
		return m_overlappingPairArray.size();
	}

	b4_OverlapFilterCallback* getOverlapFilterCallback()
	{
		return m_overlapFilterCallback;
	}

	void setOverlapFilterCallback(b4_OverlapFilterCallback* callback)
	{
		m_overlapFilterCallback = callback;
	}

	virtual bool hasDeferredRemoval()
	{
		return m_hasDeferredRemoval;
	}

	/*		virtual	void	setInternalGhostPairCallback(b4_OverlappingPairCallback* ghostPairCallback)
		{
			m_ghostPairCallback = ghostPairCallback;
		}
		*/
	virtual void sortOverlappingPairs(b4_Dispatcher* dispatcher);
};

///b4_NullPairCache skips add/removal of overlapping pairs. Userful for benchmarking and unit testing.
class b4_NullPairCache : public b4_OverlappingPairCache
{
	b4_BroadphasePairArray m_overlappingPairArray;

public:
	virtual b4_BroadphasePair* getOverlappingPairArrayPtr()
	{
		return &m_overlappingPairArray[0];
	}
	const b4_BroadphasePair* getOverlappingPairArrayPtr() const
	{
		return &m_overlappingPairArray[0];
	}
	b4_BroadphasePairArray& getOverlappingPairArray()
	{
		return m_overlappingPairArray;
	}

	virtual void cleanOverlappingPair(b4_BroadphasePair& /*pair*/, b4_Dispatcher* /*dispatcher*/)
	{
	}

	virtual int getNumOverlappingPairs() const
	{
		return 0;
	}

	virtual void cleanProxyFromPairs(int /*proxy*/, b4_Dispatcher* /*dispatcher*/)
	{
	}

	virtual void setOverlapFilterCallback(b4_OverlapFilterCallback* /*callback*/)
	{
	}

	virtual void processAllOverlappingPairs(b4_OverlapCallback*, b4_Dispatcher* /*dispatcher*/)
	{
	}

	virtual b4_BroadphasePair* findPair(int /*proxy0*/, int /*proxy1*/)
	{
		return 0;
	}

	virtual bool hasDeferredRemoval()
	{
		return true;
	}

	//	virtual	void	setInternalGhostPairCallback(b4_OverlappingPairCallback* /* ghostPairCallback */)
	//	{
	//
	//	}

	virtual b4_BroadphasePair* addOverlappingPair(int /*proxy0*/, int /*proxy1*/)
	{
		return 0;
	}

	virtual void* removeOverlappingPair(int /*proxy0*/, int /*proxy1*/, b4_Dispatcher* /*dispatcher*/)
	{
		return 0;
	}

	virtual void removeOverlappingPairsContainingProxy(int /*proxy0*/, b4_Dispatcher* /*dispatcher*/)
	{
	}

	virtual void sortOverlappingPairs(b4_Dispatcher* dispatcher)
	{
		(void)dispatcher;
	}
};

#endif  //B4_OVERLAPPING_PAIR_CACHE_H
