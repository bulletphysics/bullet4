// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/satClipHullContacts.cl
Written by Erwin Coumans.

Unlike the other narrowphase .cl files this one uses the shared MMP_*.h struct
types (b4_cuConvexPolyhedronData_t, b4_cuGpuFace_t with four int fields, b4_cuCollidable_t,
b4_cuRigidBodyData_t), so it builds on those ports rather than on the narrowphase
prelude's local copies.
*/
#ifndef B4_SAT_CLIP_HULL_CONTACTS_CUDA_H
#define B4_SAT_CLIP_HULL_CONTACTS_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/convex_polyhedron_data.h"
#include "bullet4/shared/rigid_body_data.h"
#ifdef B4_CPU
#include "bullet4/common/array.h"
#include "bullet4/cpu/cpu_recycle.h"
#include "bullet4/narrowphase/kernels/sat_cache.h"
struct b4_cuSupportShape;  //	(support_contacts_cuda.h)
#include <atomic>
#include <cstdint>
#endif

namespace b4_cuda
{
void extractManifoldAndAddContactKernel(int blocks, int blockSize, const b4_cuInt4* pairs,
										const b4_cuRigidBodyData_t* rigidBodies, const b4_cuFloat4* closestPointsWorld,
										const b4_cuFloat4* separatingNormalsWorld, const int* contactCounts,
										const int* contactOffsets, struct b4_cuContact4Data* contactsOut,
										int* nContactsOut, int contactCapacity, int numPairs, int pairIndex,
										cudaStream_t stream = 0);

void clipHullHullKernel(int blocks, int blockSize, b4_cuInt4* pairs, const b4_cuRigidBodyData_t* rigidBodies,
						const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* convexShapes,
						const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces,
						const int* indices, const b4_cuFloat4* separatingNormals, const int* hasSeparatingAxis,
						struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut, int numPairs,
						int contactCapacity, cudaStream_t stream = 0);

void clipCompoundsHullHullKernel(int blocks, int blockSize, const b4_cuInt4* gpuCompoundPairs,
								 const b4_cuRigidBodyData_t* rigidBodies, const b4_cuCollidable_t* collidables,
								 const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
								 const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces, const int* indices,
								 const b4_cuGpuChildShape_t* gpuChildShapes, const b4_cuFloat4* gpuCompoundSepNormalsOut,
								 const int* gpuHasCompoundSepNormalsOut, struct b4_cuContact4Data* globalContactsOut,
								 int* nGlobalContactsOut, int numCompoundPairs, int maxContactCapacity,
								 b4_cuFloat4* scratchB1, b4_cuFloat4* scratchB2, cudaStream_t stream = 0,
								 const int* gCount = 0, int vertexCapacity = 64);

void sphereSphereCollisionKernel(int blocks, int blockSize, const b4_cuInt4* pairs,
								 const b4_cuRigidBodyData_t* rigidBodies, const b4_cuCollidable_t* collidables,
								 const b4_cuFloat4* separatingNormals, const int* hasSeparatingAxis,
								 struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
								 int contactCapacity, int numPairs, cudaStream_t stream = 0);

void clipHullHullConcaveConvexKernel(int blocks, int blockSize, b4_cuInt4* concavePairsIn,
									 const b4_cuRigidBodyData_t* rigidBodies, const b4_cuCollidable_t* collidables,
									 const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
									 const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces, const int* indices,
									 const b4_cuGpuChildShape_t* gpuChildShapes, const b4_cuFloat4* separatingNormals,
									 struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
									 int contactCapacity, int numConcavePairs, cudaStream_t stream = 0);

void findClippingFacesKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* rigidBodies,
							 const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* convexShapes,
							 const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces,
							 const int* indices, const b4_cuFloat4* separatingNormals, const int* hasSeparatingAxis,
							 b4_cuInt4* clippingFacesOut, b4_cuFloat4* worldVertsA1, b4_cuFloat4* worldNormalsA1,
							 b4_cuFloat4* worldVertsB1, int capacityWorldVerts, int numPairs, cudaStream_t stream = 0, const int* gNumPairs = 0);

void clipFacesAndFindContactsKernel(int blocks, int blockSize, const b4_cuFloat4* separatingNormals,
									const int* hasSeparatingAxis, b4_cuInt4* clippingFacesOut, b4_cuFloat4* worldVertsA1,
									b4_cuFloat4* worldNormalsA1, b4_cuFloat4* worldVertsB1, b4_cuFloat4* worldVertsB2,
									int vertexFaceCapacity, int numPairs, int debugMode, cudaStream_t stream = 0, const int* gNumPairs = 0);

void newContactReductionKernel(int blocks, int blockSize, b4_cuInt4* pairs, const b4_cuRigidBodyData_t* rigidBodies,
							   const b4_cuFloat4* separatingNormals, const int* hasSeparatingAxis,
							   struct b4_cuContact4Data* globalContactsOut, b4_cuInt4* clippingFaces,
							   b4_cuFloat4* worldVertsB2, int* nGlobalContactsOut, int vertexFaceCapacity,
							   int contactCapacity, int numPairs, cudaStream_t stream = 0, const int* gNumPairs = 0);

#ifdef B4_CPU
///	The CPU backend's hull-hull contacts: for each pair of two convex hulls, every stage the GPU runs as a kernel of
///	its own - the separating axis tests of findSeparatingAxisVertexFaceKernel and findSeparatingAxisEdgeEdgeKernel
///	(Gauss-map pruned, sat_gauss_map.h), findClippingFaces, clipFacesAndFindContacts and newContactReductionKernel - in
///	one go, on the pair's vertices transformed once - unless the
///	solver will reuse the pair's manifold as it stands (recycle, cpu/b4_CpuRecycle.h), which it then gets. A pair's
///	manifold goes to the contacts in the pairs' order (after those already in contactsOut, *nContactsOut), so the
///	order does not depend on the threads. Pairs that are not two hulls are left to the other kernels; it returns how
///	many there are (of bodies not both static).
struct HullHullCpuScratch
{
	b4_Array<b4_cuContact4Data> pairContacts;  //	per pair, its manifold (no points: none)
	b4_Array<int> chunkCounts;
	b4_Array<uint64_t> faceSkip;  //	per hull, the faces opposite earlier ones (bit i: face i), of these:
	const void* faceSkipShapes = nullptr;
	const void* faceSkipFaces = nullptr;
	//	Precomputed local-space 8-wide SoA vertices per convex shape (for concaveHullContactsCpu).
	b4_Array<float> localSoaData;
	b4_Array<int> localSoaOffset;
	b4_Array<int> localSoaBlocks;
	const void* localSoaShapes = nullptr;
	const void* localSoaVertices = nullptr;
	std::atomic<int> otherPairs{0};
	bool primitivesDone = false;  //	the last call's pass took the primitive pairs too (primitiveContactCpu)
	int firstContact = 0, numContacts = 0;  //	the contacts the last call wrote
	//	per chunk of pairs, its contacts' determinism keys: the first, the last, and whether in order
	struct Order
	{
		uint64_t first, last;
		bool sorted, any;
	};
	b4_Array<Order> chunkOrder;
	b4_Array<b4_cuInt2> bodies;  //	per contact, its bodies' fields
	//	The separating axis cache (sat_cache.h): the previous step's table and this step's (satCurrent), each a power
	//	of two at least twice its step's pairs, growing only; swapped at the start of a call. satCacheOn: the caller's
	//	(GpuSatCollisionCUDA::satCacheEnabled), for the call.
	b4_Array<unsigned long long> satKeys[2];
	b4_Array<b4_cuSatCacheEntry> satEntries[2];
	int satCapacity[2] = {0, 0};
	int satCurrent = 0;
	b4_Array<unsigned long long> compoundSatKeys[2];
	b4_Array<b4_cuSatCacheEntry> compoundSatEntries[2];
	int compoundSatCapacity[2] = {0, 0};
	int compoundSatCurrent = 0;
	int satCacheOverflow = 0;  //	inserts that found no room, so far
	bool satCacheOn = false;
	void clearSatCache()
	{
		satCapacity[0] = satCapacity[1] = 0;
		compoundSatCapacity[0] = compoundSatCapacity[1] = 0;
	}
	//	The hull pairs that take GJK / EPA (support_contacts_cuda.h), set by the caller for the call: each collidable's
	//	support shape (-1 none), the shapes, and whether every hull pair does
	const int* supportIndex = nullptr;
	int numSupportIndices = 0;
	const ::b4_cuSupportShape* supports = nullptr;
	int gjkAllHulls = 0;
	int gjkSeparated = 0;
};

int hullHullContactsCpu(HullHullCpuScratch& scratch, b4_cuInt4* pairs, int numPairs,
						 const b4_cuRigidBodyData_t* rigidBodies, const b4_cuCollidable_t* collidables,
						 const b4_cuConvexPolyhedronData_t* convexShapes, int numConvexShapes, const b4_cuFloat4* vertices,
						 const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces, const int* indices,
						 float speculativeDistance, const b4_cpu::RecycleTest& recycle, int numBodies,
						 struct b4_cuContact4Data* contactsOut, int* nContactsOut, int contactCapacity,
						 const float* convexBodies = nullptr,  //	(each body's own reach, b4_cuSpeculative's)
						 //	The pairs of other shapes' primitive contacts (spheres, capsules, planes) in the same pass, in the
						 //	pairs' order, as primitiveContactsKernel's (then primitivesDone; B4_CPU_PRIMITIVES_FUSED=0: not):
						 //	the narrowphase's speculative distances and the compounds' children. nullptr: not.
						 const b4_cuSpeculative* primitives = nullptr, const b4_cuGpuChildShape_t* childShapes = nullptr);

///	The CPU backend's fused concave-triangle narrowphase: for hulls, local-B AVX2 SAT, flat internal-edge ghost
///	suppression, stack clipping, and 4-point reduction; for spheres and capsules (and a compound's sphere and capsule
///	children), findConcaveSphereContactsKernel's contacts (concaveSphereContactCpu). One deterministic parallel pass in
///	the pairs' order, without global clipping buffers or per-contact atomics. Returns the count of concave pairs that
///	still need findConcaveSphereContactsKernel: 0, unless B4_CPU_CONCAVE_SPHERES_FUSED=0 leaves the spheres to it.
int concaveHullContactsCpu(HullHullCpuScratch& scratch, b4_cuInt4* concavePairs, int numConcavePairs,
						   const b4_cuRigidBodyData_t* rigidBodies, const b4_cuCollidable_t* collidables,
						   const b4_cuConvexPolyhedronData_t* convexShapes, int numConvexShapes,
						   const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces,
						   const int* indices, const b4_cuGpuChildShape_t* gpuChildShapes,
						   const b4_cuFloat4* aabbsMinMax, const b4_cuSpeculative& speculative,
						   struct b4_cuContact4Data* contactsOut, int* nContactsOut, int contactCapacity);

///	The CPU backend's fused compound child hull-hull narrowphase: SAT (with per-child-pair SAT cache, precomputed
///	8-wide SoA projections, opposite-face skipping, and Gauss-map edge pruning) + Box3D contact feature selection +
///	local-scratch face clipping + 4-point reduction in one deterministic parallel pass. Still populates
///	gpuCompoundSepNormalsOut and gpuHasCompoundSepNormalsOut so DAT keptPairs sees the exact same kept child pairs.
///	Returns the count of non-hull compound pairs that still need processCompoundPairsPrimitivesKernel.
int compoundHullContactsCpu(HullHullCpuScratch& scratch, const b4_cuInt4* compoundPairs, int numCompoundPairs,
							const b4_cuRigidBodyData_t* rigidBodies, const b4_cuCollidable_t* collidables,
							const b4_cuConvexPolyhedronData_t* convexShapes, int numConvexShapes,
							const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const b4_cuGpuFace_t* faces,
							const int* indices, const b4_cuGpuChildShape_t* gpuChildShapes,
							const b4_cuSpeculative& speculative, b4_cuFloat4* gpuCompoundSepNormalsOut,
							int* gpuHasCompoundSepNormalsOut, struct b4_cuContact4Data* contactsOut, int* nContactsOut,
							int contactCapacity);
#endif

}  // namespace b4_cuda


#endif  //B4_SAT_CLIP_HULL_CONTACTS_CUDA_H
