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
#ifndef B4_DBVT_BROADPHASE_H
#define B4_DBVT_BROADPHASE_H

#include "bullet4/collision/broad_phase/dynamic_bvh.h"
#include "bullet4/collision/broad_phase/overlapping_pair_cache.h"
#include "bullet4/common/aligned_object_array.h"

#include "broadphase_callback.h"

//
// Compile time config
//

#define B4_DBVT_BP_PROFILE 0
//#define B4_DBVT_BP_SORTPAIRS				1
#define B4_DBVT_BP_PREVENTFALSEUPDATE 0
#define B4_DBVT_BP_ACCURATESLEEPING 0
#define B4_DBVT_BP_ENABLE_BENCHMARK 0
#define B4_DBVT_BP_MARGIN (b4_Scalar)0.05

#if B4_DBVT_BP_PROFILE
#define B4_DBVT_BP_PROFILING_RATE 256

#endif

B4_ATTRIBUTE_ALIGNED16(struct)
b4_BroadphaseProxy
{
	B4_DECLARE_ALIGNED_ALLOCATOR();

	///optional filtering to cull potential collisions
	enum CollisionFilterGroups
	{
		DefaultFilter = 1,
		StaticFilter = 2,
		KinematicFilter = 4,
		DebrisFilter = 8,
		SensorTrigger = 16,
		CharacterFilter = 32,
		AllFilter = -1  //all bits sets: DefaultFilter | StaticFilter | KinematicFilter | DebrisFilter | SensorTrigger
	};

	//Usually the client b4_CollisionObject or Rigidbody class
	void* m_clientObject;
	int m_collisionFilterGroup;
	int m_collisionFilterMask;
	int m_uniqueId;  //m_uniqueId is introduced for paircache. could get rid of this, by calculating the address offset etc.

	b4_Vector3 m_aabbMin;
	b4_Vector3 m_aabbMax;

	B4_FORCE_INLINE int getUid() const
	{
		return m_uniqueId;
	}

	//used for memory pools
	b4_BroadphaseProxy() : m_clientObject(0)
	{
	}

	b4_BroadphaseProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, void* userPtr, int collisionFilterGroup, int collisionFilterMask)
		: m_clientObject(userPtr),
		  m_collisionFilterGroup(collisionFilterGroup),
		  m_collisionFilterMask(collisionFilterMask),
		  m_aabbMin(aabbMin),
		  m_aabbMax(aabbMax)
	{
	}
};

//
// b4_DbvtProxy
//
struct b4_DbvtProxy : b4_BroadphaseProxy
{
	/* Fields		*/
	//b4_DbvtAabbMm	aabb;
	b4_DbvtNode* leaf;
	b4_DbvtProxy* links[2];
	int stage;
	/* ctor			*/

	explicit b4_DbvtProxy() {}
	b4_DbvtProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, void* userPtr, int collisionFilterGroup, int collisionFilterMask) : b4_BroadphaseProxy(aabbMin, aabbMax, userPtr, collisionFilterGroup, collisionFilterMask)
	{
		links[0] = links[1] = 0;
	}
};

typedef b4_AlignedObjectArray<b4_DbvtProxy*> b4_DbvtProxyArray;

///The b4_DynamicBvhBroadphase implements a broadphase using two dynamic AABB bounding volume hierarchies/trees (see b4_DynamicBvh).
///One tree is used for static/non-moving objects, and another tree is used for dynamic objects. Objects can move from one tree to the other.
///This is a very fast broadphase, especially for very dynamic worlds where many objects are moving. Its insert/add and remove of objects is generally faster than the sweep and prune broadphases b4_AxisSweep3 and b332BitAxisSweep3.
struct b4_DynamicBvhBroadphase
{
	/* Config		*/
	enum
	{
		DYNAMIC_SET = 0, /* Dynamic set index	*/
		FIXED_SET = 1,   /* Fixed set index		*/
		STAGECOUNT = 2   /* Number of stages		*/
	};
	/* Fields		*/
	b4_DynamicBvh m_sets[2];                     // Dbvt sets
	b4_DbvtProxy* m_stageRoots[STAGECOUNT + 1];  // Stages list

	b4_AlignedObjectArray<b4_DbvtProxy> m_proxies;
	b4_OverlappingPairCache* m_paircache;  // Pair cache
	b4_Scalar m_prediction;                // Velocity prediction
	int m_stageCurrent;                   // Current stage
	int m_fupdates;                       // % of fixed updates per frame
	int m_dupdates;                       // % of dynamic updates per frame
	int m_cupdates;                       // % of cleanup updates per frame
	int m_newpairs;                       // Number of pairs created
	int m_fixedleft;                      // Fixed optimization left
	unsigned m_updates_call;              // Number of updates call
	unsigned m_updates_done;              // Number of updates done
	b4_Scalar m_updates_ratio;             // m_updates_done/m_updates_call
	int m_pid;                            // Parse id
	int m_cid;                            // Cleanup index
	bool m_releasepaircache;              // Release pair cache on delete
	bool m_deferedcollide;                // Defere dynamic/static collision to collide call
	bool m_needcleanup;                   // Need to run cleanup?
#if B4_DBVT_BP_PROFILE
	b4_Clock m_clock;
	struct
	{
		unsigned long m_total;
		unsigned long m_ddcollide;
		unsigned long m_fdcollide;
		unsigned long m_cleanup;
		unsigned long m_jobcount;
	} m_profiling;
#endif
	/* Methods		*/
	b4_DynamicBvhBroadphase(int proxyCapacity, b4_OverlappingPairCache* paircache = 0);
	virtual ~b4_DynamicBvhBroadphase();
	void collide(b4_Dispatcher* dispatcher);
	void optimize();

	/* b4_BroadphaseInterface Implementation	*/
	b4_BroadphaseProxy* createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int objectIndex, void* userPtr, int collisionFilterGroup, int collisionFilterMask);
	virtual void destroyProxy(b4_BroadphaseProxy* proxy, b4_Dispatcher* dispatcher);
	virtual void setAabb(int objectId, const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, b4_Dispatcher* dispatcher);
	virtual void rayTest(const b4_Vector3& rayFrom, const b4_Vector3& rayTo, b4_BroadphaseRayCallback& rayCallback, const b4_Vector3& aabbMin = b4_MakeVector3(0, 0, 0), const b4_Vector3& aabbMax = b4_MakeVector3(0, 0, 0));
	virtual void aabbTest(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, b4_BroadphaseAabbCallback& callback);

	//virtual void					getAabb(b4_BroadphaseProxy* proxy,b4_Vector3& aabbMin, b4_Vector3& aabbMax ) const;
	virtual void getAabb(int objectId, b4_Vector3& aabbMin, b4_Vector3& aabbMax) const;
	virtual void calculateOverlappingPairs(b4_Dispatcher* dispatcher = 0);
	virtual b4_OverlappingPairCache* getOverlappingPairCache();
	virtual const b4_OverlappingPairCache* getOverlappingPairCache() const;
	virtual void getBroadphaseAabb(b4_Vector3& aabbMin, b4_Vector3& aabbMax) const;
	virtual void printStats();

	///reset broadphase internal structures, to ensure determinism/reproducability
	virtual void resetPool(b4_Dispatcher* dispatcher);

	void performDeferredRemoval(b4_Dispatcher* dispatcher);

	void setVelocityPrediction(b4_Scalar prediction)
	{
		m_prediction = prediction;
	}
	b4_Scalar getVelocityPrediction() const
	{
		return m_prediction;
	}

	///this setAabbForceUpdate is similar to setAabb but always forces the aabb update.
	///it is not part of the b4_BroadphaseInterface but specific to b4_DynamicBvhBroadphase.
	///it bypasses certain optimizations that prevent aabb updates (when the aabb shrinks), see
	///http://code.google.com/p/bullet/issues/detail?id=223
	void setAabbForceUpdate(b4_BroadphaseProxy* absproxy, const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, b4_Dispatcher* /*dispatcher*/);

	//static void						benchmark(b4_BroadphaseInterface*);
};

#endif
