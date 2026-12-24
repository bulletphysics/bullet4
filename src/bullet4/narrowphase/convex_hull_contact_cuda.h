// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/b4_ConvexHullContact.h
Originally written by Erwin Coumans.

Only the GPU code paths of the original are carried over. b4_ConvexHullContact.cpp
also carries a complete host mirror of every kernel, reachable through the
file-scope booleans `findSeparatingAxisOnGpu`, `clipConvexFacesAndFindContactsCPU`
and friends, plus a `CHECK_ON_HOST` build mode. All of those default to the GPU
path, the host mirror is byte-for-byte the code already living in
bullet4/collision/NarrowPhaseCollision/shared/, and the CUDA kernels are validated
against the OpenCL originals by the differential tests in test/Metamorphysics, so
reproducing the mirror here would add no coverage.
*/
#ifndef B4_CONVEX_HULL_CONTACT_CUDA_H
#define B4_CONVEX_HULL_CONTACT_CUDA_H

#include <algorithm>
#include "bullet4/parallel/cuda_array.h"

#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/convex_polyhedron_data.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/shared/int2.h"
#include "bullet4/common/shared/int4.h"
#include "bullet4/collision/narrow_phase/bvh_info.h"
#include "bullet4/parallel/async_counts_cuda.h"
#include "bullet4/collision/narrow_phase/optimized_bvh.h"
#ifdef B4_CPU
#include "bullet4/narrowphase/kernels/sat_clip_hull_contacts_cuda.h"
#endif
#include "bullet4/narrowphase/kernels/sat_cache.h"
#include "bullet4/narrowphase/kernels/support_contacts_cuda.h"

///	Which compound midphase runs: B4_COMPOUND_MIDPHASE_LEGACY or _FLAT, in
///	findCompoundPairsKernel and bvhTraversalKernel, or _BVH (the default), in
///	compoundMidphaseKernel. See Metamorphysics/shared/b4_CompoundMidphase.h.
extern int b4_CompoundMidphaseCUDA;

struct GpuSatCollisionCUDA
{
	cudaStream_t m_stream;

	b4_CudaArray<int> m_totalContactsOut;
	///	m_totalContactsOut clamped to the step's contacts (nContacts of
	///	computeConvexConvexContactsGPUSAT: the count, or a capacity).
	b4_CudaArray<int> m_numContacts;

	///	The contact count as it lives on the device. The solver takes this so its
	///	launch grids can be sized from a reserved capacity rather than the exact
	///	count, which keeps them fixed across steps; see b4_CudaGraphRegionCUDA.
	const int* getNumContactsGpuPtr() const { return m_numContacts.getDeviceBuffer(); }
	///	The count, read back (waiting for the stream) unless it is known on the host.
	int readNumContacts(int numContactSlots);

	b4_CudaArray<b4_Vector3> m_sepNormals;
	b4_CudaArray<float> m_dmins;
#ifdef B4_CPU
	///	The CPU backend's hull-hull pairs, every stage at once (b4_cuda::hullHullContactsCpu); B4_CPU_HULL_KERNELS=1
	///	runs the GPU's kernels instead.
	b4_cuda::HullHullCpuScratch m_hullHullCpu;
	b4_cpu::RecycleTest m_recycleTest{nullptr, nullptr, nullptr};  //	(b4_GpuNarrowPhaseCUDA::setRecycleTest)
#endif

	b4_CudaArray<int> m_hasSeparatingNormals;
	b4_CudaArray<b4_Vector3> m_concaveSepNormals;
	b4_CudaArray<int> m_concaveHasSeparatingNormals;
	b4_CudaArray<int> m_numConcavePairsOut;
	b4_CudaArray<b4_CompoundOverlappingPair> m_gpuCompoundPairs;
	b4_CudaArray<b4_Vector3> m_gpuCompoundSepNormals;
	b4_CudaArray<int> m_gpuHasCompoundSepNormals;
	b4_CudaArray<int> m_numCompoundPairsOut;

	///	The compound and concave pairs' counts stay on the device; their stages are
	///	sized by launch widths and capacities that follow the counts of earlier steps,
	///	read back without waiting (pollCounts).
	struct Counts
	{
		int compoundPairs;
		int concavePairs;
		int concaveCapacity;  // the step's
		int contacts;         // before clamping
		int contactCapacity;  // the step's
		int compoundCapacity;  // the step's
		int pad[2];
	};
	b4_AsyncCountsCUDA<Counts> m_counts;
	b4_FirstCountCUDA m_firstConcaveCount;
	int m_compoundHighWater = 0;
	int m_concaveHighWater = 0;
	long long m_droppedConcavePairs = 0;
	long long m_droppedCompoundPairs = 0;
	///	Exact counts (read back, waiting for the stream) instead of capacities: the
	///	default; the pipeline's step turns it off (see b4_GpuRigidBodyPipelineCUDA).
	bool m_exactCounts = true;
	/// Fixed configured capacities, GPU counts only, and fail on overflow.
	/// Used by the explicit device stage API; no asynchronous count readback either.
	bool m_deviceOnlyCounts = false;
	int m_exactConcavePairs = 0;
	///	The same for the contacts: with capacities, nContacts is one (the solver
	///	then reads the count at getNumContactsGpuPtr()), and contacts beyond it are
	///	dropped for a step.
	bool m_exactContactCount = true;
	bool m_contactCountExact = true;  // of the last call
	b4_FirstCountCUDA m_firstContactCount;
	int m_contactHighWater = 0;
	long long m_droppedContacts = 0;
	///	The most compound pairs, concave pairs and contacts one step has found (getPeaks)
	int m_compoundPeak = 0;
	int m_concavePeak = 0;
	int m_contactPeak = 0;
	void pollCounts();
	int compoundLaunchWidth(int capacity) const;
	int concavePairCapacity(int capacity) const;
	int contactCapacity(int capacity) const;
	///	Raises the counts the concave pairs' and the contacts' capacities follow, so that a step finds room for at
	///	least these many from the start (bodies landing on a mesh all at once otherwise outrun the capacities, which
	///	grow from the steps' counts, and lose contacts for a few steps).
	void reserveCounts(int concavePairs, int contacts)
	{
		m_concaveHighWater = std::max(m_concaveHighWater, (concavePairs + 1) / 2);
		m_contactHighWater = std::max(m_contactHighWater, (contacts + 1) / 2);
	}
	///	Compound child pairs, concave pairs and contacts beyond their capacities so far
	///	(dropped for a step each), after waiting for the stream.
	void getDropped(long long* compoundPairs, long long* concavePairs, long long* contacts);
	///	The most compound child pairs, concave pairs and contacts one step has found so far, those past the
	///	capacities included: how close a scene came to dropping some (getDropped), after waiting for the stream.
	void getPeaks(int* compoundPairs, int* concavePairs, int* contacts);

	///	How far apart convex shapes and spheres get contacts (speculative ones, while apart); 0 for none. See
	///	b4_cuSpeculative, Metamorphysics/shared/b4_Collidable.h.
	float m_convexSpeculativeDistance = 0.f;
	float m_sphereSpeculativeDistance = 0.f;
	///	Speculative (child, child) pairs kept per compound body pair (b4_cuSpeculative::maxSpeculativePairs); 0: all.
	int m_maxSpeculativePairs = 0;
	///	Triangle meshes one-sided (b4_cuSpeculative::oneSidedMeshes); B4_ONE_SIDED_MESHES=0/1 overrides it.
	int m_oneSidedMeshes = 0;
	///	How capsules meet convex hulls (b4_cuSpeculative::capsuleHullMode); B4_CAPSULE_HULL=box3d|gjk|spheres overrides it.
	int m_capsuleHullMode = 0;
	///	The separating axis cache of the hull-hull pairs (narrowphase/kernels/sat_cache.h): 1 on (the default), 0
	///	off; B4_SAT_CACHE=0/1 overrides it.
	int m_satCacheMode = 1;
	///	GPU: two halves of m_satCacheCapacity keys and entries; [0] of m_satCacheParity picks the half written this
	///	step, [1] counts the inserts that found no room. (The CPU's tables are in m_hullHullCpu.)
	b4_CudaArray<unsigned long long> m_satCacheKeys;
	b4_CudaArray<b4_cuSatCacheEntry> m_satCacheEntries;
	b4_CudaArray<int> m_satCacheParity;
	int m_satCacheCapacity = 0;
	///	Per pair: how its cached axis went (0 the full test, 1 taken, 2 apart) and the face kernel's entry
	b4_CudaArray<int> m_satState;
	b4_CudaArray<b4_cuSatCacheEntry> m_satPending;
	///	Whether the cache is on (B4_SAT_CACHE, else m_satCacheMode)
	bool satCacheEnabled() const;
	///	Forgets every pair's axis (bodies re-indexed or their shapes changed); the next step runs the full tests.
	void clearSatCache();
	///	Inserts that found no room in the cache so far (none while the tables are twice the pairs), after waiting.
	long long getSatCacheOverflows();

	///	Hull pairs by GJK / EPA (kernels/support_contacts_cuda.h): each collidable's support shape (its index in the
	///	shapes, -1 for none) and the shapes, on the host and the device (uploaded as they are set).
	b4_AlignedObjectArray<int> m_supportIndexCPU;
	b4_AlignedObjectArray<b4_cuSupportShape> m_supportShapesCPU;
	b4_CudaArray<int> m_supportIndexGpu;
	b4_CudaArray<b4_cuSupportShape> m_supportShapesGpu;
	///	b4_HullContactMethod; B4_HULL_CONTACT=sat|gjk|gjk_sat overrides it
	int m_hullContactMethod = B4_HULL_CONTACT_GJK_SAT;
	///	The GJK / EPA kernel's threads and their workspaces in global memory (a b4_gjk::ContactWorkspace each, ~25 KB):
	///	B4_GJK_THREADS overrides how many (default 4096)
	b4_CudaArray<b4_gjk::ContactWorkspace> m_gjkWorkspaces;
	///	Lightweight GJK-only separated-manifold workspaces (~4.5 KB each, no EPA) for B4_HULL_CONTACT_GJK_SAT.
	b4_CudaArray<b4_gjk::GjkManifoldWorkspace> m_gjkManifoldWorkspaces;
	bool setSupportShape(int collidableIndex, const b4_SupportShapeDesc& desc);
	///	Effective hull contact method (B4_HULL_CONTACT env override, else m_hullContactMethod)
	int hullContactMethod() const;
	///	The convex reach read from the device (b4_cuSpeculative::convexGpu); nullptr: m_convexSpeculativeDistance.
	const float* m_convexSpeculativeGpu = nullptr;
	const float* m_convexSpeculativeBodiesGpu = nullptr;  //	each body's own reach (b4_cuSpeculative::convexBodies)

	explicit GpuSatCollisionCUDA(cudaStream_t stream = 0);
	virtual ~GpuSatCollisionCUDA();

	void computeConvexConvexContactsGPUSAT(b4_CudaArray<b4_Int4>* pairs, int nPairs,
										   const b4_CudaArray<b4_RigidBodyData>* bodyBuf,
										   b4_CudaArray<b4_Contact4>* contactOut, int& nContacts,
										   const b4_CudaArray<b4_Contact4>* oldContacts,
										   int maxContactCapacity,
										   int compoundPairCapacity,
										   const b4_CudaArray<b4_ConvexPolyhedronData>& convexData,
										   const b4_CudaArray<b4_Vector3>& gpuVertices,
										   const b4_CudaArray<b4_Vector3>& gpuUniqueEdges,
										   const b4_CudaArray<b4_GpuFace>& gpuFaces,
										   const b4_CudaArray<int>& gpuIndices,
										   const b4_CudaArray<b4_Collidable>& gpuCollidables,
										   const b4_CudaArray<b4_GpuChildShape>& gpuChildShapes,

										   const b4_CudaArray<b4_Aabb>& clAabbsWorldSpace,
										   const b4_CudaArray<b4_Aabb>& clAabbsLocalSpace,

										   b4_CudaArray<b4_Vector3>& worldVertsB1GPU,
										   b4_CudaArray<b4_Int4>& clippingFacesOutGPU,
										   b4_CudaArray<b4_Vector3>& worldNormalsAGPU,
										   b4_CudaArray<b4_Vector3>& worldVertsA1GPU,
										   b4_CudaArray<b4_Vector3>& worldVertsB2GPU,
										   b4_AlignedObjectArray<class b4_OptimizedBvh*>& bvhDataUnused,
										   b4_CudaArray<b4_QuantizedBvhNode>* treeNodesGPU,
										   b4_CudaArray<b4_BvhSubtreeInfo>* subTreesGPU,
										   b4_CudaArray<b4_BvhInfo>* bvhInfo,
										   int numObjects,
										   int maxTriConvexPairCapacity,
										   b4_CudaArray<b4_Int4>& triangleConvexPairsOut,
										   int& numTriConvexPairsOut,

										   ///	The pair count as it lives on the device, and the number of pairs
										   ///	the launch grids should be sized for. Passing these lets every
										   ///	pair-indexed kernel launch keep the same dimensions from step to
										   ///	step - the grid covers the reserved capacity and each thread checks
										   ///	the real count itself - which is what a CUDA graph needs in order to
										   ///	be captured once and replayed. Leave them out for the old behaviour
										   ///	of sizing each launch from nPairs.
										   const int* gNumPairs = 0,
										   int nPairsLaunchCapacity = 0,
										   int vertexFaceCapacity = 64);
};

#endif  //B4_CONVEX_HULL_CONTACT_CUDA_H
