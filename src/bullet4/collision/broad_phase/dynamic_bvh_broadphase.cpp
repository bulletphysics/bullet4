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

///b4_DynamicBvhBroadphase implementation by Nathanael Presson

#include "dynamic_bvh_broadphase.h"
#include "overlapping_pair.h"

//
// Profiling
//

#if B4_DBVT_BP_PROFILE || B4_DBVT_BP_ENABLE_BENCHMARK
#include <stdio.h>
#endif

#if B4_DBVT_BP_PROFILE
struct b4_ProfileScope
{
	__forceinline b4_ProfileScope(b4_Clock& clock, unsigned long& value) : m_clock(&clock), m_value(&value), m_base(clock.getTimeMicroseconds())
	{
	}
	__forceinline ~b4_ProfileScope()
	{
		(*m_value) += m_clock->getTimeMicroseconds() - m_base;
	}
	b4_Clock* m_clock;
	unsigned long* m_value;
	unsigned long m_base;
};
#define B4_SPC(_value_) b4_ProfileScope spc_scope(m_clock, _value_)
#else
#define B4_SPC(_value_)
#endif

//
// Helpers
//

//
template <typename T>
static inline void b4_ListAppend(T* item, T*& list)
{
	item->links[0] = 0;
	item->links[1] = list;
	if (list) list->links[0] = item;
	list = item;
}

//
template <typename T>
static inline void b4_ListRemove(T* item, T*& list)
{
	if (item->links[0])
		item->links[0]->links[1] = item->links[1];
	else
		list = item->links[1];
	if (item->links[1]) item->links[1]->links[0] = item->links[0];
}

//
template <typename T>
static inline int b4_ListCount(T* root)
{
	int n = 0;
	while (root)
	{
		++n;
		root = root->links[1];
	}
	return (n);
}

//
template <typename T>
static inline void b4_Clear(T& value)
{
	static const struct ZeroDummy : T
	{
	} zerodummy;
	value = zerodummy;
}

//
// Colliders
//

/* Tree collider	*/
struct b4_DbvtTreeCollider : b4_DynamicBvh::ICollide
{
	b4_DynamicBvhBroadphase* pbp;
	b4_DbvtProxy* proxy;
	b4_DbvtTreeCollider(b4_DynamicBvhBroadphase* p) : pbp(p) {}
	void Process(const b4_DbvtNode* na, const b4_DbvtNode* nb)
	{
		if (na != nb)
		{
			b4_DbvtProxy* pa = (b4_DbvtProxy*)na->data;
			b4_DbvtProxy* pb = (b4_DbvtProxy*)nb->data;
#if B4_DBVT_BP_SORTPAIRS
			if (pa->m_uniqueId > pb->m_uniqueId)
				b4_Swap(pa, pb);
#endif
			pbp->m_paircache->addOverlappingPair(pa->getUid(), pb->getUid());
			++pbp->m_newpairs;
		}
	}
	void Process(const b4_DbvtNode* n)
	{
		Process(n, proxy->leaf);
	}
};

//
// b4_DynamicBvhBroadphase
//

//
b4_DynamicBvhBroadphase::b4_DynamicBvhBroadphase(int proxyCapacity, b4_OverlappingPairCache* paircache)
{
	m_deferedcollide = false;
	m_needcleanup = true;
	m_releasepaircache = (paircache != 0) ? false : true;
	m_prediction = 0;
	m_stageCurrent = 0;
	m_fixedleft = 0;
	m_fupdates = 1;
	m_dupdates = 0;
	m_cupdates = 10;
	m_newpairs = 1;
	m_updates_call = 0;
	m_updates_done = 0;
	m_updates_ratio = 0;
	m_paircache = paircache ? paircache : new (b4_AlignedAlloc(sizeof(b4_HashedOverlappingPairCache), 16)) b4_HashedOverlappingPairCache();

	m_pid = 0;
	m_cid = 0;
	for (int i = 0; i <= STAGECOUNT; ++i)
	{
		m_stageRoots[i] = 0;
	}
#if B4_DBVT_BP_PROFILE
	b4_Clear(m_profiling);
#endif
	m_proxies.resize(proxyCapacity);
}

//
b4_DynamicBvhBroadphase::~b4_DynamicBvhBroadphase()
{
	if (m_releasepaircache)
	{
		m_paircache->~b4_OverlappingPairCache();
		b4_AlignedFree(m_paircache);
	}
}

//
b4_BroadphaseProxy* b4_DynamicBvhBroadphase::createProxy(const b4_Vector3& aabbMin,
													   const b4_Vector3& aabbMax,
													   int objectId,
													   void* userPtr,
													   int collisionFilterGroup,
													   int collisionFilterMask)
{
	b4_DbvtProxy* mem = &m_proxies[objectId];
	b4_DbvtProxy* proxy = new (mem) b4_DbvtProxy(aabbMin, aabbMax, userPtr,
											   collisionFilterGroup,
											   collisionFilterMask);

	b4_DbvtAabbMm aabb = b4_DbvtVolume::FromMM(aabbMin, aabbMax);

	//bproxy->aabb			=	b4_DbvtVolume::FromMM(aabbMin,aabbMax);
	proxy->stage = m_stageCurrent;
	proxy->m_uniqueId = objectId;
	proxy->leaf = m_sets[0].insert(aabb, proxy);
	b4_ListAppend(proxy, m_stageRoots[m_stageCurrent]);
	if (!m_deferedcollide)
	{
		b4_DbvtTreeCollider collider(this);
		collider.proxy = proxy;
		m_sets[0].collideTV(m_sets[0].m_root, aabb, collider);
		m_sets[1].collideTV(m_sets[1].m_root, aabb, collider);
	}
	return (proxy);
}

//
void b4_DynamicBvhBroadphase::destroyProxy(b4_BroadphaseProxy* absproxy,
										  b4_Dispatcher* dispatcher)
{
	b4_DbvtProxy* proxy = (b4_DbvtProxy*)absproxy;
	if (proxy->stage == STAGECOUNT)
		m_sets[1].remove(proxy->leaf);
	else
		m_sets[0].remove(proxy->leaf);
	b4_ListRemove(proxy, m_stageRoots[proxy->stage]);
	m_paircache->removeOverlappingPairsContainingProxy(proxy->getUid(), dispatcher);

	m_needcleanup = true;
}

void b4_DynamicBvhBroadphase::getAabb(int objectId, b4_Vector3& aabbMin, b4_Vector3& aabbMax) const
{
	const b4_DbvtProxy* proxy = &m_proxies[objectId];
	aabbMin = proxy->m_aabbMin;
	aabbMax = proxy->m_aabbMax;
}
/*
void	b4_DynamicBvhBroadphase::getAabb(b4_BroadphaseProxy* absproxy,b4_Vector3& aabbMin, b4_Vector3& aabbMax ) const
{
	b4_DbvtProxy*						proxy=(b4_DbvtProxy*)absproxy;
	aabbMin = proxy->m_aabbMin;
	aabbMax = proxy->m_aabbMax;
}
*/

struct BroadphaseRayTester : b4_DynamicBvh::ICollide
{
	b4_BroadphaseRayCallback& m_rayCallback;
	BroadphaseRayTester(b4_BroadphaseRayCallback& orgCallback)
		: m_rayCallback(orgCallback)
	{
	}
	void Process(const b4_DbvtNode* leaf)
	{
		b4_DbvtProxy* proxy = (b4_DbvtProxy*)leaf->data;
		m_rayCallback.process(proxy);
	}
};

void b4_DynamicBvhBroadphase::rayTest(const b4_Vector3& rayFrom, const b4_Vector3& rayTo, b4_BroadphaseRayCallback& rayCallback, const b4_Vector3& aabbMin, const b4_Vector3& aabbMax)
{
	BroadphaseRayTester callback(rayCallback);

	m_sets[0].rayTestInternal(m_sets[0].m_root,
							  rayFrom,
							  rayTo,
							  rayCallback.m_rayDirectionInverse,
							  rayCallback.m_signs,
							  rayCallback.m_lambda_max,
							  aabbMin,
							  aabbMax,
							  callback);

	m_sets[1].rayTestInternal(m_sets[1].m_root,
							  rayFrom,
							  rayTo,
							  rayCallback.m_rayDirectionInverse,
							  rayCallback.m_signs,
							  rayCallback.m_lambda_max,
							  aabbMin,
							  aabbMax,
							  callback);
}

struct BroadphaseAabbTester : b4_DynamicBvh::ICollide
{
	b4_BroadphaseAabbCallback& m_aabbCallback;
	BroadphaseAabbTester(b4_BroadphaseAabbCallback& orgCallback)
		: m_aabbCallback(orgCallback)
	{
	}
	void Process(const b4_DbvtNode* leaf)
	{
		b4_DbvtProxy* proxy = (b4_DbvtProxy*)leaf->data;
		m_aabbCallback.process(proxy);
	}
};

void b4_DynamicBvhBroadphase::aabbTest(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, b4_BroadphaseAabbCallback& aabbCallback)
{
	BroadphaseAabbTester callback(aabbCallback);

	const B4_ATTRIBUTE_ALIGNED16(b4_DbvtVolume) bounds = b4_DbvtVolume::FromMM(aabbMin, aabbMax);
	//process all children, that overlap with  the given AABB bounds
	m_sets[0].collideTV(m_sets[0].m_root, bounds, callback);
	m_sets[1].collideTV(m_sets[1].m_root, bounds, callback);
}

//
void b4_DynamicBvhBroadphase::setAabb(int objectId,
									 const b4_Vector3& aabbMin,
									 const b4_Vector3& aabbMax,
									 b4_Dispatcher* /*dispatcher*/)
{
	b4_DbvtProxy* proxy = &m_proxies[objectId];
	//	b4_DbvtProxy*						proxy=(b4_DbvtProxy*)absproxy;
	B4_ATTRIBUTE_ALIGNED16(b4_DbvtVolume)
	aabb = b4_DbvtVolume::FromMM(aabbMin, aabbMax);
#if B4_DBVT_BP_PREVENTFALSEUPDATE
	if (b4_NotEqual(aabb, proxy->leaf->volume))
#endif
	{
		bool docollide = false;
		if (proxy->stage == STAGECOUNT)
		{ /* fixed -> dynamic set	*/
			m_sets[1].remove(proxy->leaf);
			proxy->leaf = m_sets[0].insert(aabb, proxy);
			docollide = true;
		}
		else
		{ /* dynamic set				*/
			++m_updates_call;
			if (b4_Intersect(proxy->leaf->volume, aabb))
			{ /* Moving				*/

				const b4_Vector3 delta = aabbMin - proxy->m_aabbMin;
				b4_Vector3 velocity(((proxy->m_aabbMax - proxy->m_aabbMin) / 2) * m_prediction);
				if (delta[0] < 0) velocity[0] = -velocity[0];
				if (delta[1] < 0) velocity[1] = -velocity[1];
				if (delta[2] < 0) velocity[2] = -velocity[2];
				if (
#ifdef B4_DBVT_BP_MARGIN
					m_sets[0].update(proxy->leaf, aabb, velocity, B4_DBVT_BP_MARGIN)
#else
					m_sets[0].update(proxy->leaf, aabb, velocity)
#endif
				)
				{
					++m_updates_done;
					docollide = true;
				}
			}
			else
			{ /* Teleporting			*/
				m_sets[0].update(proxy->leaf, aabb);
				++m_updates_done;
				docollide = true;
			}
		}
		b4_ListRemove(proxy, m_stageRoots[proxy->stage]);
		proxy->m_aabbMin = aabbMin;
		proxy->m_aabbMax = aabbMax;
		proxy->stage = m_stageCurrent;
		b4_ListAppend(proxy, m_stageRoots[m_stageCurrent]);
		if (docollide)
		{
			m_needcleanup = true;
			if (!m_deferedcollide)
			{
				b4_DbvtTreeCollider collider(this);
				m_sets[1].collideTTpersistentStack(m_sets[1].m_root, proxy->leaf, collider);
				m_sets[0].collideTTpersistentStack(m_sets[0].m_root, proxy->leaf, collider);
			}
		}
	}
}

//
void b4_DynamicBvhBroadphase::setAabbForceUpdate(b4_BroadphaseProxy* absproxy,
												const b4_Vector3& aabbMin,
												const b4_Vector3& aabbMax,
												b4_Dispatcher* /*dispatcher*/)
{
	b4_DbvtProxy* proxy = (b4_DbvtProxy*)absproxy;
	B4_ATTRIBUTE_ALIGNED16(b4_DbvtVolume)
	aabb = b4_DbvtVolume::FromMM(aabbMin, aabbMax);
	bool docollide = false;
	if (proxy->stage == STAGECOUNT)
	{ /* fixed -> dynamic set	*/
		m_sets[1].remove(proxy->leaf);
		proxy->leaf = m_sets[0].insert(aabb, proxy);
		docollide = true;
	}
	else
	{ /* dynamic set				*/
		++m_updates_call;
		/* Teleporting			*/
		m_sets[0].update(proxy->leaf, aabb);
		++m_updates_done;
		docollide = true;
	}
	b4_ListRemove(proxy, m_stageRoots[proxy->stage]);
	proxy->m_aabbMin = aabbMin;
	proxy->m_aabbMax = aabbMax;
	proxy->stage = m_stageCurrent;
	b4_ListAppend(proxy, m_stageRoots[m_stageCurrent]);
	if (docollide)
	{
		m_needcleanup = true;
		if (!m_deferedcollide)
		{
			b4_DbvtTreeCollider collider(this);
			m_sets[1].collideTTpersistentStack(m_sets[1].m_root, proxy->leaf, collider);
			m_sets[0].collideTTpersistentStack(m_sets[0].m_root, proxy->leaf, collider);
		}
	}
}

//
void b4_DynamicBvhBroadphase::calculateOverlappingPairs(b4_Dispatcher* dispatcher)
{
	collide(dispatcher);
#if B4_DBVT_BP_PROFILE
	if (0 == (m_pid % B4_DBVT_BP_PROFILING_RATE))
	{
		printf("fixed(%u) dynamics(%u) pairs(%u)\r\n", m_sets[1].m_leaves, m_sets[0].m_leaves, m_paircache->getNumOverlappingPairs());
		unsigned int total = m_profiling.m_total;
		if (total <= 0) total = 1;
		printf("ddcollide: %u%% (%uus)\r\n", (50 + m_profiling.m_ddcollide * 100) / total, m_profiling.m_ddcollide / B4_DBVT_BP_PROFILING_RATE);
		printf("fdcollide: %u%% (%uus)\r\n", (50 + m_profiling.m_fdcollide * 100) / total, m_profiling.m_fdcollide / B4_DBVT_BP_PROFILING_RATE);
		printf("cleanup:   %u%% (%uus)\r\n", (50 + m_profiling.m_cleanup * 100) / total, m_profiling.m_cleanup / B4_DBVT_BP_PROFILING_RATE);
		printf("total:     %uus\r\n", total / B4_DBVT_BP_PROFILING_RATE);
		const unsigned long sum = m_profiling.m_ddcollide +
								  m_profiling.m_fdcollide +
								  m_profiling.m_cleanup;
		printf("leaked: %u%% (%uus)\r\n", 100 - ((50 + sum * 100) / total), (total - sum) / B4_DBVT_BP_PROFILING_RATE);
		printf("job counts: %u%%\r\n", (m_profiling.m_jobcount * 100) / ((m_sets[0].m_leaves + m_sets[1].m_leaves) * B4_DBVT_BP_PROFILING_RATE));
		b4_Clear(m_profiling);
		m_clock.reset();
	}
#endif

	performDeferredRemoval(dispatcher);
}

void b4_DynamicBvhBroadphase::performDeferredRemoval(b4_Dispatcher* dispatcher)
{
	if (m_paircache->hasDeferredRemoval())
	{
		b4_BroadphasePairArray& overlappingPairArray = m_paircache->getOverlappingPairArray();

		//perform a sort, to find duplicates and to sort 'invalid' pairs to the end
		overlappingPairArray.quickSort(b4_BroadphasePairSortPredicate());

		int invalidPair = 0;

		int i;

		b4_BroadphasePair previousPair = b4_MakeBroadphasePair(-1, -1);

		for (i = 0; i < overlappingPairArray.size(); i++)
		{
			b4_BroadphasePair& pair = overlappingPairArray[i];

			bool isDuplicate = (pair == previousPair);

			previousPair = pair;

			bool needsRemoval = false;

			if (!isDuplicate)
			{
				//important to perform AABB check that is consistent with the broadphase
				b4_DbvtProxy* pa = &m_proxies[pair.x];
				b4_DbvtProxy* pb = &m_proxies[pair.y];
				bool hasOverlap = b4_Intersect(pa->leaf->volume, pb->leaf->volume);

				if (hasOverlap)
				{
					needsRemoval = false;
				}
				else
				{
					needsRemoval = true;
				}
			}
			else
			{
				//remove duplicate
				needsRemoval = true;
				//should have no algorithm
			}

			if (needsRemoval)
			{
				m_paircache->cleanOverlappingPair(pair, dispatcher);

				pair.x = -1;
				pair.y = -1;
				invalidPair++;
			}
		}

		//perform a sort, to sort 'invalid' pairs to the end
		overlappingPairArray.quickSort(b4_BroadphasePairSortPredicate());
		overlappingPairArray.resize(overlappingPairArray.size() - invalidPair);
	}
}

//
void b4_DynamicBvhBroadphase::collide(b4_Dispatcher* dispatcher)
{
	/*printf("---------------------------------------------------------\n");
	printf("m_sets[0].m_leaves=%d\n",m_sets[0].m_leaves);
	printf("m_sets[1].m_leaves=%d\n",m_sets[1].m_leaves);
	printf("numPairs = %d\n",getOverlappingPairCache()->getNumOverlappingPairs());
	{
		int i;
		for (i=0;i<getOverlappingPairCache()->getNumOverlappingPairs();i++)
		{
			printf("pair[%d]=(%d,%d),",i,getOverlappingPairCache()->getOverlappingPairArray()[i].m_pProxy0->getUid(),
				getOverlappingPairCache()->getOverlappingPairArray()[i].m_pProxy1->getUid());
		}
		printf("\n");
	}
*/

	B4_SPC(m_profiling.m_total);
	/* optimize				*/
	m_sets[0].optimizeIncremental(1 + (m_sets[0].m_leaves * m_dupdates) / 100);
	if (m_fixedleft)
	{
		const int count = 1 + (m_sets[1].m_leaves * m_fupdates) / 100;
		m_sets[1].optimizeIncremental(1 + (m_sets[1].m_leaves * m_fupdates) / 100);
		m_fixedleft = b4_Max<int>(0, m_fixedleft - count);
	}
	/* dynamic -> fixed set	*/
	m_stageCurrent = (m_stageCurrent + 1) % STAGECOUNT;
	b4_DbvtProxy* current = m_stageRoots[m_stageCurrent];
	if (current)
	{
		b4_DbvtTreeCollider collider(this);
		do
		{
			b4_DbvtProxy* next = current->links[1];
			b4_ListRemove(current, m_stageRoots[current->stage]);
			b4_ListAppend(current, m_stageRoots[STAGECOUNT]);
#if B4_DBVT_BP_ACCURATESLEEPING
			m_paircache->removeOverlappingPairsContainingProxy(current, dispatcher);
			collider.proxy = current;
			b4_DynamicBvh::collideTV(m_sets[0].m_root, current->aabb, collider);
			b4_DynamicBvh::collideTV(m_sets[1].m_root, current->aabb, collider);
#endif
			m_sets[0].remove(current->leaf);
			B4_ATTRIBUTE_ALIGNED16(b4_DbvtVolume)
			curAabb = b4_DbvtVolume::FromMM(current->m_aabbMin, current->m_aabbMax);
			current->leaf = m_sets[1].insert(curAabb, current);
			current->stage = STAGECOUNT;
			current = next;
		} while (current);
		m_fixedleft = m_sets[1].m_leaves;
		m_needcleanup = true;
	}
	/* collide dynamics		*/
	{
		b4_DbvtTreeCollider collider(this);
		if (m_deferedcollide)
		{
			B4_SPC(m_profiling.m_fdcollide);
			m_sets[0].collideTTpersistentStack(m_sets[0].m_root, m_sets[1].m_root, collider);
		}
		if (m_deferedcollide)
		{
			B4_SPC(m_profiling.m_ddcollide);
			m_sets[0].collideTTpersistentStack(m_sets[0].m_root, m_sets[0].m_root, collider);
		}
	}
	/* clean up				*/
	if (m_needcleanup)
	{
		B4_SPC(m_profiling.m_cleanup);
		b4_BroadphasePairArray& pairs = m_paircache->getOverlappingPairArray();
		if (pairs.size() > 0)
		{
			int ni = b4_Min(pairs.size(), b4_Max<int>(m_newpairs, (pairs.size() * m_cupdates) / 100));
			for (int i = 0; i < ni; ++i)
			{
				b4_BroadphasePair& p = pairs[(m_cid + i) % pairs.size()];
				b4_DbvtProxy* pa = &m_proxies[p.x];
				b4_DbvtProxy* pb = &m_proxies[p.y];
				if (!b4_Intersect(pa->leaf->volume, pb->leaf->volume))
				{
#if B4_DBVT_BP_SORTPAIRS
					if (pa->m_uniqueId > pb->m_uniqueId)
						b4_Swap(pa, pb);
#endif
					m_paircache->removeOverlappingPair(pa->getUid(), pb->getUid(), dispatcher);
					--ni;
					--i;
				}
			}
			if (pairs.size() > 0)
				m_cid = (m_cid + ni) % pairs.size();
			else
				m_cid = 0;
		}
	}
	++m_pid;
	m_newpairs = 1;
	m_needcleanup = false;
	if (m_updates_call > 0)
	{
		m_updates_ratio = m_updates_done / (b4_Scalar)m_updates_call;
	}
	else
	{
		m_updates_ratio = 0;
	}
	m_updates_done /= 2;
	m_updates_call /= 2;
}

//
void b4_DynamicBvhBroadphase::optimize()
{
	m_sets[0].optimizeTopDown();
	m_sets[1].optimizeTopDown();
}

//
b4_OverlappingPairCache* b4_DynamicBvhBroadphase::getOverlappingPairCache()
{
	return (m_paircache);
}

//
const b4_OverlappingPairCache* b4_DynamicBvhBroadphase::getOverlappingPairCache() const
{
	return (m_paircache);
}

//
void b4_DynamicBvhBroadphase::getBroadphaseAabb(b4_Vector3& aabbMin, b4_Vector3& aabbMax) const
{
	B4_ATTRIBUTE_ALIGNED16(b4_DbvtVolume)
	bounds;

	if (!m_sets[0].empty())
		if (!m_sets[1].empty())
			b4_Merge(m_sets[0].m_root->volume,
					m_sets[1].m_root->volume, bounds);
		else
			bounds = m_sets[0].m_root->volume;
	else if (!m_sets[1].empty())
		bounds = m_sets[1].m_root->volume;
	else
		bounds = b4_DbvtVolume::FromCR(b4_MakeVector3(0, 0, 0), 0);
	aabbMin = bounds.Mins();
	aabbMax = bounds.Maxs();
}

void b4_DynamicBvhBroadphase::resetPool(b4_Dispatcher* dispatcher)
{
	int totalObjects = m_sets[0].m_leaves + m_sets[1].m_leaves;
	if (!totalObjects)
	{
		//reset internal dynamic tree data structures
		m_sets[0].clear();
		m_sets[1].clear();

		m_deferedcollide = false;
		m_needcleanup = true;
		m_stageCurrent = 0;
		m_fixedleft = 0;
		m_fupdates = 1;
		m_dupdates = 0;
		m_cupdates = 10;
		m_newpairs = 1;
		m_updates_call = 0;
		m_updates_done = 0;
		m_updates_ratio = 0;

		m_pid = 0;
		m_cid = 0;
		for (int i = 0; i <= STAGECOUNT; ++i)
		{
			m_stageRoots[i] = 0;
		}
	}
}

//
void b4_DynamicBvhBroadphase::printStats()
{
}

//
#if B4_DBVT_BP_ENABLE_BENCHMARK

struct b4_BroadphaseBenchmark
{
	struct Experiment
	{
		const char* name;
		int object_count;
		int update_count;
		int spawn_count;
		int iterations;
		b4_Scalar speed;
		b4_Scalar amplitude;
	};
	struct Object
	{
		b4_Vector3 center;
		b4_Vector3 extents;
		b4_BroadphaseProxy* proxy;
		b4_Scalar time;
		void update(b4_Scalar speed, b4_Scalar amplitude, b4_BroadphaseInterface* pbi)
		{
			time += speed;
			center[0] = b4_Cos(time * (b4_Scalar)2.17) * amplitude +
						b4_Sin(time) * amplitude / 2;
			center[1] = b4_Cos(time * (b4_Scalar)1.38) * amplitude +
						b4_Sin(time) * amplitude;
			center[2] = b4_Sin(time * (b4_Scalar)0.777) * amplitude;
			pbi->setAabb(proxy, center - extents, center + extents, 0);
		}
	};
	static int UnsignedRand(int range = RAND_MAX - 1) { return (rand() % (range + 1)); }
	static b4_Scalar UnitRand() { return (UnsignedRand(16384) / (b4_Scalar)16384); }
	static void OutputTime(const char* name, b4_Clock& c, unsigned count = 0)
	{
		const unsigned long us = c.getTimeMicroseconds();
		const unsigned long ms = (us + 500) / 1000;
		const b4_Scalar sec = us / (b4_Scalar)(1000 * 1000);
		if (count > 0)
			printf("%s : %u us (%u ms), %.2f/s\r\n", name, us, ms, count / sec);
		else
			printf("%s : %u us (%u ms)\r\n", name, us, ms);
	}
};

void b4_DynamicBvhBroadphase::benchmark(b4_BroadphaseInterface* pbi)
{
	static const b4_BroadphaseBenchmark::Experiment experiments[] =
		{
			{"1024o.10%", 1024, 10, 0, 8192, (b4_Scalar)0.005, (b4_Scalar)100},
			/*{"4096o.10%",4096,10,0,8192,(b4_Scalar)0.005,(b4_Scalar)100},
		{"8192o.10%",8192,10,0,8192,(b4_Scalar)0.005,(b4_Scalar)100},*/
		};
	static const int nexperiments = sizeof(experiments) / sizeof(experiments[0]);
	b4_AlignedObjectArray<b4_BroadphaseBenchmark::Object*> objects;
	b4_Clock wallclock;
	/* Begin			*/
	for (int iexp = 0; iexp < nexperiments; ++iexp)
	{
		const b4_BroadphaseBenchmark::Experiment& experiment = experiments[iexp];
		const int object_count = experiment.object_count;
		const int update_count = (object_count * experiment.update_count) / 100;
		const int spawn_count = (object_count * experiment.spawn_count) / 100;
		const b4_Scalar speed = experiment.speed;
		const b4_Scalar amplitude = experiment.amplitude;
		printf("Experiment #%u '%s':\r\n", iexp, experiment.name);
		printf("\tObjects: %u\r\n", object_count);
		printf("\tUpdate: %u\r\n", update_count);
		printf("\tSpawn: %u\r\n", spawn_count);
		printf("\tSpeed: %f\r\n", speed);
		printf("\tAmplitude: %f\r\n", amplitude);
		srand(180673);
		/* Create objects	*/
		wallclock.reset();
		objects.reserve(object_count);
		for (int i = 0; i < object_count; ++i)
		{
			b4_BroadphaseBenchmark::Object* po = new b4_BroadphaseBenchmark::Object();
			po->center[0] = b4_BroadphaseBenchmark::UnitRand() * 50;
			po->center[1] = b4_BroadphaseBenchmark::UnitRand() * 50;
			po->center[2] = b4_BroadphaseBenchmark::UnitRand() * 50;
			po->extents[0] = b4_BroadphaseBenchmark::UnitRand() * 2 + 2;
			po->extents[1] = b4_BroadphaseBenchmark::UnitRand() * 2 + 2;
			po->extents[2] = b4_BroadphaseBenchmark::UnitRand() * 2 + 2;
			po->time = b4_BroadphaseBenchmark::UnitRand() * 2000;
			po->proxy = pbi->createProxy(po->center - po->extents, po->center + po->extents, 0, po, 1, 1, 0, 0);
			objects.push_back(po);
		}
		b4_BroadphaseBenchmark::OutputTime("\tInitialization", wallclock);
		/* First update		*/
		wallclock.reset();
		for (int i = 0; i < objects.size(); ++i)
		{
			objects[i]->update(speed, amplitude, pbi);
		}
		b4_BroadphaseBenchmark::OutputTime("\tFirst update", wallclock);
		/* Updates			*/
		wallclock.reset();
		for (int i = 0; i < experiment.iterations; ++i)
		{
			for (int j = 0; j < update_count; ++j)
			{
				objects[j]->update(speed, amplitude, pbi);
			}
			pbi->calculateOverlappingPairs(0);
		}
		b4_BroadphaseBenchmark::OutputTime("\tUpdate", wallclock, experiment.iterations);
		/* Clean up			*/
		wallclock.reset();
		for (int i = 0; i < objects.size(); ++i)
		{
			pbi->destroyProxy(objects[i]->proxy, 0);
			delete objects[i];
		}
		objects.resize(0);
		b4_BroadphaseBenchmark::OutputTime("\tRelease", wallclock);
	}
}
#else
/*void							b4_DynamicBvhBroadphase::benchmark(b4_BroadphaseInterface*)
{}
*/
#endif

#if B4_DBVT_BP_PROFILE
#undef B4_SPC
#endif
