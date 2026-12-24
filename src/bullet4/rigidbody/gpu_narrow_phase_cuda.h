// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuNarrowPhase.h
Originally written by Erwin Coumans.

Where the OpenCL version hands out `cl_mem` handles this one hands out raw
device pointers, which is what the CUDA kernel wrappers take.
*/
#ifndef B4_GPU_NARROWPHASE_CUDA_H
#define B4_GPU_NARROWPHASE_CUDA_H

#ifdef B4_CPU
#include "bullet4/cpu/cpu_recycle.h"
#endif
#include "bullet4/parallel/cuda_array.h"

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/vector3.h"
#include "bullet4/common/shared/int4.h"

///	The most vertices a convex hull's face may have. Every hull pair's clipping scratch holds twice the largest
///	face's (registerConvexHullShape), 16 bytes each, three times over.
#define B4_MAX_HULL_FACE_VERTICES 1024

class b4_GpuNarrowPhaseCUDA
{
protected:
	struct b4_GpuNarrowPhaseInternalDataCUDA* m_data;
	int m_acceleratedCompanionShapeIndex;
	int m_planeBodyIndex;
	int m_static0Index;

	cudaStream_t m_stream;

	int registerConvexHullShapeInternal(class b4_ConvexUtility* convexPtr, b4_Collidable& col);
	int registerConcaveMeshShape(b4_AlignedObjectArray<b4_Vector3>* vertices, b4_AlignedObjectArray<int>* indices, b4_Collidable& col, const float* scaling, bool identifyEdges = true);

public:
	b4_GpuNarrowPhaseCUDA(const struct b4_Config& config, cudaStream_t stream = 0);

	virtual ~b4_GpuNarrowPhaseCUDA(void);

	int registerSphereShape(float radius);
	///	A capsule along local z: the points within radius of the segment from -halfHeight to +halfHeight.
	int registerCapsuleShape(float radius, float halfHeight);
	int registerPlaneShape(const b4_Vector3& planeNormal, float planeConstant);

	int registerCompoundShape(b4_AlignedObjectArray<b4_GpuChildShape>* childShapes);
	int registerFace(const b4_Vector3& faceNormal, float faceConstant);

	///	identifyEdges computes the mesh's edge flags (b4_MeshEdgeFlags.h), which keep hulls from
	///	catching on the flat internal edges between its triangles.
	int registerConcaveMesh(b4_AlignedObjectArray<b4_Vector3>* vertices, b4_AlignedObjectArray<int>* indices, const float* scaling, bool identifyEdges = true);

	int registerConvexHullShape(class b4_ConvexUtility* utilPtr);
	int registerConvexHullShape(const float* vertices, int strideInBytes, int numVertices, const float* scaling);

	int registerRigidBody(int collidableIndex, float mass, const float* position, const float* orientation, const float* aabbMin, const float* aabbMax, bool writeToGpu);

	void writeAllBodiesToGpu();
	void reset();
	void readbackAllBodiesToCpu();
	bool getObjectTransformFromCpu(float* position, float* orientation, int bodyIndex) const;

	void setObjectTransformCpu(float* position, float* orientation, int bodyIndex);
	void setObjectVelocityCpu(float* linVel, float* angVel, int bodyIndex);

	///	@param gNumBroadphasePairs   the pair count as it lives on the device, or 0
	///	@param pairsLaunchCapacity   how many pairs the launch grids should cover,
	///	                             or 0 to size them from numBroadphasePairs
	///
	///	Passing both keeps the pair-indexed launches the same size from step to
	///	step, which is what lets them be captured into a CUDA graph once and
	///	replayed; see b4_CudaGraphRegionCUDA.
	virtual void computeContacts(b4_Int4* broadphasePairs, int numBroadphasePairs, b4_Aabb* aabbsWorldSpace,
								 int numObjects, const int* gNumBroadphasePairs = 0, int pairsLaunchCapacity = 0);
#ifdef B4_CPU
	///	The CPU backend: the solver's contact recycling test, which its hull pairs ask first (cpu/b4_CpuRecycle.h).
	void setRecycleTest(const b4_cpu::RecycleTest& test);
#endif

	///	Exact counts of the narrowphase's stages, read back with waiting for the
	///	stream (the default, as the stage API wants), or launch widths and capacities
	///	that follow earlier steps' counts, for steps that wait for nothing.
	void setExactCounts(bool exact);
	void setDeviceOnlyCounts(bool enabled);
	///	Room for at least these many concave (triangle) pairs and contacts per step from the start (see
	///	GpuSatCollisionCUDA::reserveCounts).
	void reserveCounts(int concavePairs, int contacts);
	///	The same for the contacts: without, computeContacts leaves a capacity of
	///	contacts (getNumContactSlots), and their count only on the device
	///	(getNumContactsGpuPtr).
	void setExactContactCount(bool exact);
	///	Concave pairs and contacts that had no room so far (with capacities; dropped
	///	for a step each). Waits for the stream.
	void getDropped(long long* compoundPairs, long long* concavePairs, long long* contacts);
	///	The most compound pairs, concave pairs and contacts one step has found so far (dropped ones
	///	included). Waits for the stream.
	void getPeaks(int* compoundPairs, int* concavePairs, int* contacts);

	struct b4_RigidBodyData* getBodiesGpu();
	const struct b4_RigidBodyData* getBodiesCpu() const;

	int getNumBodiesGpu() const;

	struct b4_InertiaData* getBodyInertiasGpu();
	int getNumBodyInertiasGpu() const;

	struct b4_Collidable* getCollidablesGpu();
	const struct b4_Collidable* getCollidablesCpu() const;
	int getNumCollidablesGpu() const;

	///	B4_COLLIDABLE_* bits (b4_Collidable.h) of a collidable: all its bodies' contacts get them. Default 0.
	bool setCollidableFlags(int collidableIndex, int flags);  // false: no such collidable
	int getCollidableFlags(int collidableIndex) const;
	///	How far apart shapes get contacts - speculative ones, while apart - convex hulls (with compounds'
	///	children and meshes' triangles) and spheres; 0, the default, for none. Their bounding boxes reach as
	///	far. The usual distances: B4_CU_CONVEX_SPECULATIVE_DISTANCE, B4_CU_SPHERE_SPECULATIVE_DISTANCE.
	void setSpeculativeDistances(float convex, float sphere);
	float getConvexSpeculativeDistance() const;
	///	The convex reach read from this device float at each collision detection instead of the distance set above
	///	(which stays its upper bound): one computed on the device, with no read-back. nullptr: that distance.
	void setConvexSpeculativeGpu(const float* reach);
	const float* getConvexSpeculativeGpu() const;
	///	Each body's own convex reach, read from these device floats (one per body) at each collision detection in
	///	place of the distance and the reach above: a body's bounding box reaches its own, a pair's contacts the mean
	///	of its two bodies' (b4_cuSpeculative::convexBodies). nullptr: one reach for all.
	void setConvexSpeculativeBodiesGpu(const float* reach);
	const float* getConvexSpeculativeBodiesGpu() const;
	float getSphereSpeculativeDistance() const;
	///	At most this many speculative (child, child) pairs per compound body pair, the most urgent (soonest impact
	///	at the children's closing speeds), spread out; 0, the default, for no limit. b4_cuSpeculative.
	void setMaxSpeculativePairs(int maxPairs);
	int getMaxSpeculativePairs() const;
	///	Triangle meshes one-sided, as Box3D's, Jolt's and PhysX's: a sphere, capsule or hull whose centre is behind a
	///	triangle (its plane from the winding, (v1 - v0) x (v2 - v0)) gets no contact with it, so a body pushed past a
	///	triangle comes out of its front instead of falling through. false (the default): two-sided. The environment's
	///	B4_ONE_SIDED_MESHES=0/1 overrides it. b4_cuSpeculative::oneSidedMeshes.
	void setOneSidedMeshes(bool oneSided);
	bool getOneSidedMeshes() const;

	///	How a capsule meets a convex hull (b4_CuCapsuleHullMode, collidable.h): B4_CU_CAPSULE_HULL_BOX3D (the default,
	///	Box3D's b3CollideHullAndCapsule: GJK closest points, two points clipped to a face, SAT when touching),
	///	B4_CU_CAPSULE_HULL_GJK (GJK and EPA, one point) or B4_CU_CAPSULE_HULL_SPHERES (the segment's ends and middle as
	///	spheres, the original). The environment's B4_CAPSULE_HULL=box3d|gjk|spheres overrides it. Out of range: ignored.
	void setCapsuleHullMode(int mode);
	int getCapsuleHullMode() const;
	///	The separating axis cache of hull-hull pairs, as Box3D's (narrowphase/kernels/sat_cache.h): a pair tests last
	///	step's axis alone first, and skips the full test while that axis still separates it or its separation has
	///	moved less than B4_SAT_CACHE_SLOP. B4_SAT_CACHE=0/1 overrides it.
	void setSatCache(bool enabled);
	bool getSatCache() const;
	///	Forgets every pair's cached axis (for when bodies are re-indexed or their shapes change).
	void clearSatCache();
	///	Cache inserts that found no room so far (waits for the stream): 0 unless something is wrong.
	long long getSatCacheOverflows();
	///	Gives a hull collidable the smooth shape it samples (b4_SupportShapeDesc, narrowphase/kernels/
	///	support_contacts_cuda.h: a tapered capsule, a cylinder, ... in Jolt's conventions, placed in the hull's frame).
	///	Its pairs with other hulls then get Jolt's GJK / EPA contacts on that shape - its rounded surface, its convex
	///	radius - instead of the separating axis test on the hull; everything else (bounds, mass, ray casts, contacts
	///	with spheres, capsules, planes, compounds and meshes) stays the hull's. False for a type it does not know.
	bool setCollidableSupportShape(int collidableIndex, const struct b4_SupportShapeDesc& desc);
	///	How hull pairs get their contacts: B4_HULL_CONTACT_GJK_SAT (the default; GJK for separated pairs, SAT + face
	///	clipping once they overlap), B4_HULL_CONTACT_SAT (pure SAT + clipping), or B4_HULL_CONTACT_GJK (full Jolt
	///	GJK / EPA). B4_HULL_CONTACT=sat|gjk|gjk_sat overrides it.
	void setHullContactMethod(int method);
	int getHullContactMethod() const;

	///	The flags on the device, one int per collidable; the buffer stays where it is.
	const int* getCollidableFlagsGpu() const;

	const struct b4_Aabb* getLocalSpaceAabbsCpu() const;

	const struct b4_Contact4* getContactsCPU() const;

	struct b4_Contact4* getContactsGpu();
	///	The last computeContacts' count (read back, waiting for the stream, if it
	///	was computed without an exact contact count).
	int getNumContactsGpu() const;
	///	The contacts the last computeContacts' launches cover: the count, or a
	///	capacity (see setExactContactCount).
	int getNumContactSlots() const;

	///	The same count as it lives on the device; see
	///	GpuSatCollisionCUDA::getNumContactsGpuPtr.
	const int* getNumContactsGpuPtr() const;

	///	The last step's compound child pairs as the midphase found them (b4_CompoundOverlappingPair: bodies and
	///	children, 4 ints; at most *capacity, the count on the device at *count), their SAT normals (float4, from B
	///	to A: a manifold's m_worldNormalOnB) and whether SAT kept them (an int: no axis separates the pair by more
	///	than the speculative reach). A kept pair can still clip to no contact points - apart and offset sideways -
	///	and then has no manifold: DAT (b4_DatCUDA::afterStep) checks these pairs too. Valid until the next step.
	void getCompoundPairsGpu(const int** pairs, const float** normals, const int** kept, const int** count,
							 int* capacity) const;

	///	How many compound child shapes are registered. When there are none, every
	///	contact's m_childIndexA/B is -1 and the two child-index passes of the
	///	deterministic contact sort are sorting a constant key - two full radix sorts
	///	that cannot change the order.
	int getNumChildShapes() const;

	struct b4_Aabb* getAabbLocalSpaceBufferGpu();

	int getNumRigidBodies() const;

	int allocateCollidable();

	int getStatic0Index() const
	{
		return m_static0Index;
	}
	b4_Collidable& getCollidableCpu(int collidableIndex);
	const b4_Collidable& getCollidableCpu(int collidableIndex) const;

	const b4_GpuNarrowPhaseInternalDataCUDA* getInternalData() const
	{
		return m_data;
	}

	b4_GpuNarrowPhaseInternalDataCUDA* getInternalData()
	{
		return m_data;
	}

	const struct b4_Aabb& getLocalSpaceAabb(int collidableIndex) const;

	///	Non-blocking async count poll, capacity snapshot, and ping-pong buffer parity advance
	///	used when replaying a cached whole-step CUDA graph without re-capturing.
	void pollCounts();
	void getCurrentCapacities(int& contactCap, int& concaveCap, int& compoundCap) const;
	void advanceContactBufferParity();
};

#endif  //B4_GPU_NARROWPHASE_CUDA_H
