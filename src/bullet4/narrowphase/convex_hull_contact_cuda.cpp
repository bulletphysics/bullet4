// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/b4_ConvexHullContact.cpp
Originally written by Erwin Coumans.

See b4_ConvexHullContactCUDA.h for why only the GPU paths are carried over.
The kernel sequence and contact capacity clamping follow the original.
Clipping scratch capacity follows the registered faces and retains allocation
headroom; its previous contents are discarded between clipping stages.
*/
#include "bullet4/narrowphase/convex_hull_contact_cuda.h"

#include <algorithm>
#include <cstring>

#include "bullet4/narrowphase/kernels/bvh_traversal_cuda.h"
#include "bullet4/narrowphase/kernels/compound_midphase_cuda.h"
#include "bullet4/narrowphase/kernels/primitive_contacts_cuda.h"
#include "bullet4/narrowphase/kernels/sat_cuda.h"
#include "bullet4/narrowphase/kernels/sat_clip_hull_contacts_cuda.h"
#include "bullet4/narrowphase/kernels/sat_concave_cuda.h"
#include "bullet4/parallel/kernels/copy_kernels_cuda.h"
#include "bullet4/common/logging.h"

///Matches the reqd_work_group_size(64,1,1) the narrowphase .cl kernels declare.
#define B4_NP_WG_SIZE 64

static int b4_NpBlocks(int n) { return (n + B4_NP_WG_SIZE - 1) / B4_NP_WG_SIZE; }

///	Which children of a compound go to the narrowphase. LEGACY is Bullet3's: every
///	child against a convex shape or a triangle, and two compounds' BVHs walked in
///	world space. FLAT tests each child's box, in the compound's frame. BVH walks the
///	compound's tree, in one shape's frame. See b4_CompoundMidphase.h.
int b4_CompoundMidphaseCUDA = B4_COMPOUND_MIDPHASE_BVH;

///The device-side structs live in their own namespaces with a b4_cu prefix so the
///CUDA tree stays free of collisions with Bullet's host headers; every one of
///them is laid out to match the host struct it mirrors, so the buffers can be
///handed to the kernels unchanged.
#define B4_NP_CAST(type, expr) reinterpret_cast<type*>(expr)
#define B4_NP_CCAST(type, expr) reinterpret_cast<const type*>(expr)

namespace {
template <class T>
void resizeClippingScratch(b4_CudaArray<T>& buffer, size_t count)
{
	if (count > buffer.capacity())
		buffer.reserve(count + count / 8, false);
	buffer.resize(count, false);
}
}

GpuSatCollisionCUDA::GpuSatCollisionCUDA(cudaStream_t stream)
	: m_stream(stream),
	  m_totalContactsOut(stream),
	  m_numContacts(stream),
	  m_sepNormals(stream),
	  m_dmins(stream),
	  m_hasSeparatingNormals(stream),
	  m_concaveSepNormals(stream),
	  m_concaveHasSeparatingNormals(stream),
	  m_numConcavePairsOut(stream),
	  m_gpuCompoundPairs(stream),
	  m_gpuCompoundSepNormals(stream),
	  m_gpuHasCompoundSepNormals(stream),
	  m_numCompoundPairsOut(stream),
	  m_gjkWorkspaces(stream),
	  m_gjkManifoldWorkspaces(stream)
{
	m_totalContactsOut.push_back(0);
	m_numContacts.push_back(0);
}

GpuSatCollisionCUDA::~GpuSatCollisionCUDA() {}

void GpuSatCollisionCUDA::pollCounts()
{
	m_counts.poll([this](const Counts& c) {
		m_compoundHighWater = std::max(m_compoundHighWater, std::min(c.compoundPairs, c.compoundCapacity));
		if (c.compoundPairs > c.compoundCapacity)
			m_droppedCompoundPairs += c.compoundPairs - c.compoundCapacity;
		m_concaveHighWater = std::max(m_concaveHighWater, c.concavePairs);
		if (c.concavePairs > c.concaveCapacity)
			m_droppedConcavePairs += c.concavePairs - c.concaveCapacity;
		m_contactHighWater = std::max(m_contactHighWater, c.contacts);
		if (c.contacts > c.contactCapacity)
			m_droppedContacts += c.contacts - c.contactCapacity;
		m_compoundPeak = std::max(m_compoundPeak, c.compoundPairs);
		m_concavePeak = std::max(m_concavePeak, c.concavePairs);
		m_contactPeak = std::max(m_contactPeak, c.contacts);
	});
}

void GpuSatCollisionCUDA::getDropped(long long* compoundPairs, long long* concavePairs, long long* contacts)
{
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	pollCounts();
	*compoundPairs = m_droppedCompoundPairs;
	*concavePairs = m_droppedConcavePairs;
	*contacts = m_droppedContacts;
	m_counts.peek([&](const Counts& c) {
		*compoundPairs += std::max(c.compoundPairs - c.compoundCapacity, 0);
		*concavePairs += std::max(c.concavePairs - c.concaveCapacity, 0);
		*contacts += std::max(c.contacts - c.contactCapacity, 0);
	});
}

void GpuSatCollisionCUDA::getPeaks(int* compoundPairs, int* concavePairs, int* contacts)
{
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	pollCounts();
	*compoundPairs = m_compoundPeak;
	*concavePairs = m_concavePeak;
	*contacts = m_contactPeak;
	m_counts.peek([&](const Counts& c) {
		*compoundPairs = std::max(*compoundPairs, c.compoundPairs);
		*concavePairs = std::max(*concavePairs, c.concavePairs);
		*contacts = std::max(*contacts, c.contacts);
	});
}

bool GpuSatCollisionCUDA::satCacheEnabled() const
{
	static const int fromEnv = []() {
		const char* e = getenv("B4_SAT_CACHE");
		return (e && e[0]) ? (atoi(e) != 0 ? 1 : 0) : -1;
	}();
	return (fromEnv >= 0 ? fromEnv : m_satCacheMode) != 0;
}

void GpuSatCollisionCUDA::clearSatCache()
{
	//	(the next step empties both halves)
	m_satCacheParity.resize(0);
#ifdef B4_CPU
	m_hullHullCpu.clearSatCache();
#endif
}

long long GpuSatCollisionCUDA::getSatCacheOverflows()
{
	long long n = 0;
	if (m_satCacheParity.size() >= 2)
	{
		int counts[2] = {0, 0};
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		m_satCacheParity.copyToHostPointer(counts, 2, 0, true);
		n += counts[1];
	}
#ifdef B4_CPU
	n += m_hullHullCpu.satCacheOverflow;
#endif
	return n;
}

bool GpuSatCollisionCUDA::setSupportShape(int collidableIndex, const b4_SupportShapeDesc& desc)
{
	b4_cuSupportShape shape;
	if (collidableIndex < 0 || !b4_MakeSupportShape(desc, shape))
		return false;
	while (m_supportIndexCPU.size() <= collidableIndex)
		m_supportIndexCPU.push_back(-1);
	if (m_supportIndexCPU[collidableIndex] >= 0)
		m_supportShapesCPU[m_supportIndexCPU[collidableIndex]] = shape;
	else
	{
		m_supportIndexCPU[collidableIndex] = m_supportShapesCPU.size();
		m_supportShapesCPU.push_back(shape);
	}
	m_supportIndexGpu.copyFromHost(m_supportIndexCPU);
	m_supportShapesGpu.copyFromHost(m_supportShapesCPU);
	return true;
}

int GpuSatCollisionCUDA::hullContactMethod() const
{
	static const int fromEnv = []() {
		const char* e = getenv("B4_HULL_CONTACT");
		if (!e || !e[0])
			return -1;
		if (strcmp(e, "gjk") == 0)
			return (int)B4_HULL_CONTACT_GJK;
		if (strcmp(e, "gjk_sat") == 0 || strcmp(e, "hybrid") == 0)
			return (int)B4_HULL_CONTACT_GJK_SAT;
		return (int)B4_HULL_CONTACT_SAT;
	}();
	return fromEnv >= 0 ? fromEnv : m_hullContactMethod;
}

int GpuSatCollisionCUDA::readNumContacts(int numContactSlots)
{
	if (m_contactCountExact)
		return numContactSlots;
	int n = 0;
	B4_CUDA_CHECK(cudaMemcpyAsync(&n, m_numContacts.getDeviceBuffer(), sizeof(int), cudaMemcpyDeviceToHost, m_stream));
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	return n;
}

int GpuSatCollisionCUDA::contactCapacity(int capacity) const
{
	if (m_deviceOnlyCounts) return capacity;
	const int granularity = 4096;
	return std::min(capacity, ((2 * m_contactHighWater) / granularity + 1) * granularity);
}

int GpuSatCollisionCUDA::compoundLaunchWidth(int capacity) const
{
	if (m_deviceOnlyCounts) return capacity;
	//	coarse steps, so that the launches (and a graph of them) stay the same
	const int granularity = 4096;
	return std::min(capacity, ((2 * m_compoundHighWater) / granularity + 1) * granularity);
}

int GpuSatCollisionCUDA::concavePairCapacity(int capacity) const
{
	if (m_deviceOnlyCounts) return capacity;
	const int granularity = 4096;
	return std::min(capacity, ((2 * m_concaveHighWater) / granularity + 1) * granularity);
}

void GpuSatCollisionCUDA::computeConvexConvexContactsGPUSAT(b4_CudaArray<b4_Int4>* pairs, int nPairs,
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
															const int* gNumPairs,
															int nPairsLaunchCapacity, int vertexFaceCapacity)
{
	(void)oldContacts;
	(void)bvhDataUnused;
	(void)numObjects;
	(void)numTriConvexPairsOut;
	if (!m_deviceOnlyCounts) pollCounts();

	if (!nPairs)
		return;

	//	The contacts take memory as they need it: contactOut has an address range of
	//	maxContactCapacity (b4_GpuNarrowPhaseCUDA) with memory for the capacity the
	//	counts so far ask for, and the kernels write as many contacts as that has room
	//	for, counting all. Where the count is read back, a step with more contacts is
	//	run again with room for them (see the end).
	const int nContactsIn = nContacts;
	int contactRoom = maxContactCapacity;
	if (contactOut->hasAddressSpace())
	{
		contactOut->reserve(contactCapacity(maxContactCapacity), false);
		contactRoom = (int)std::min<size_t>(maxContactCapacity, contactOut->capacity());
	}

	//	Pair-indexed launches cover this many pairs; each thread compares its index
	//	against gNumPairs on the device, so the grid can stay the same size while
	//	the real count moves. Defaults to the exact count, which is what the
	//	differential tests and any caller that does not care about graphs get.
	const int nPairsLaunch = nPairsLaunchCapacity > 0 ? nPairsLaunchCapacity : nPairs;
	static const int oneSidedEnv = getenv("B4_ONE_SIDED_MESHES") ? (atoi(getenv("B4_ONE_SIDED_MESHES")) != 0 ? 1 : 0) : -1;
	//	B4_CAPSULE_HULL=box3d|gjk|spheres (or 0|1|2) overrides m_capsuleHullMode (b4_CuCapsuleHullMode)
	static const int capsuleHullEnv = []() {
		const char* v = getenv("B4_CAPSULE_HULL");
		if (!v) return -1;
		if (!strcmp(v, "box3d")) return (int)B4_CU_CAPSULE_HULL_BOX3D;
		if (!strcmp(v, "gjk")) return (int)B4_CU_CAPSULE_HULL_GJK;
		if (!strcmp(v, "spheres")) return (int)B4_CU_CAPSULE_HULL_SPHERES;
		const int mode = atoi(v);
		return mode >= B4_CU_CAPSULE_HULL_BOX3D && mode <= B4_CU_CAPSULE_HULL_SPHERES ? mode : -1;
	}();
	const b4_cuSpeculative speculative = {m_convexSpeculativeDistance, m_sphereSpeculativeDistance,
										   m_maxSpeculativePairs, m_convexSpeculativeGpu,
										   m_convexSpeculativeBodiesGpu,
										   oneSidedEnv >= 0 ? oneSidedEnv : m_oneSidedMeshes,
										   capsuleHullEnv >= 0 ? capsuleHullEnv : m_capsuleHullMode};

	//	Sphere and plane contacts, plus the per-frame reset of the running contact
	//	counter. This is the `#else` (non-CHECK_ON_HOST) branch at the top of the
	//	original, and it is what makes the counter per-frame: nContacts is still
	//	the zero b4_GpuNarrowPhase::computeContacts passed in.
	//	(without waiting for the copy: the step is not to wait for anything)
	if (nContacts == 0)
		m_totalContactsOut.fillZeroAsync(1);
	else
		m_totalContactsOut.copyFromHostPointer(&nContacts, 1, 0, false);

	//	The CPU backend: the hull-hull pairs first, all of a pair's stages at once, in the pairs' order, instead of
	//	the separating axis kernels and the clipping kernels below (which then do not run); the kernels that go over
	//	every pair for other shapes only where there are pairs of other shapes.
	bool otherPairs = true;
#ifdef B4_CPU
	static const bool hullKernels = getenv("B4_CPU_HULL_KERNELS") && atoi(getenv("B4_CPU_HULL_KERNELS")) != 0;
	const bool hullPairsDone = !hullKernels;
	if (hullPairsDone)
	{
		B4_PROFILE("hullHullContactsCpu");
		//	(the counts are host memory on the CPU backend)
		const int numPairs = gNumPairs ? std::min(*gNumPairs, nPairs) : nPairs;
		m_hullHullCpu.satCacheOn = satCacheEnabled();
		//	(the hull pairs that take GJK / EPA or GJK-separated: the CPU engine's "device" buffers are host memory)
		const int cpuHullMethod = hullContactMethod();
		m_hullHullCpu.gjkAllHulls = (cpuHullMethod == B4_HULL_CONTACT_GJK) ? 1 : 0;
		m_hullHullCpu.gjkSeparated = (cpuHullMethod == B4_HULL_CONTACT_GJK_SAT) ? 1 : 0;
		m_hullHullCpu.numSupportIndices = (int)m_supportIndexGpu.size();
		m_hullHullCpu.supportIndex = m_supportIndexGpu.size() ? m_supportIndexGpu.getDeviceBuffer() : nullptr;
		m_hullHullCpu.supports = m_supportShapesGpu.size() ? m_supportShapesGpu.getDeviceBuffer() : nullptr;
		otherPairs = b4_cuda::hullHullContactsCpu(
			m_hullHullCpu, B4_NP_CAST(b4_cuInt4, pairs->getDeviceBuffer()), numPairs,
			B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
			B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()), (int)convexData.size(),
			B4_NP_CCAST(b4_cuFloat4, gpuVertices.getDeviceBuffer()), B4_NP_CCAST(b4_cuFloat4, gpuUniqueEdges.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), gpuIndices.getDeviceBuffer(),
			speculative.convexGpu ? *speculative.convexGpu : speculative.convex, m_recycleTest,
			bodyBuf->size(),
			B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()),
			m_totalContactsOut.getDeviceBuffer(), contactRoom, speculative.convexBodies, &speculative,
			gpuChildShapes.size() ? B4_NP_CCAST(b4_cuGpuChildShape_t, gpuChildShapes.getDeviceBuffer()) : nullptr) > 0;
	}
#else
	const bool hullPairsDone = false;
#endif

	//	The separating axis cache of the hull-hull pairs (kernels/sat_cache.h): the GPU's two halves, twice the pairs
	//	each, the step's half cleared and made current before the separating axis kernels. (The CPU's are
	//	hullHullContactsCpu's; its B4_CPU_HULL_KERNELS path runs without.)
	b4_cuSatCache satCache = {};
#ifndef B4_CPU
	if (satCacheEnabled() && nPairs > 0)
	{
		int capacity = 1024;
		while (capacity < 2 * nPairs)
			capacity <<= 1;
		if (capacity > m_satCacheCapacity || m_satCacheParity.size() < 2)
		{
			//	(new tables, or clearSatCache: both halves empty)
			capacity = std::max(capacity, m_satCacheCapacity);
			m_satCacheKeys.resize((size_t)2 * capacity, false);
			m_satCacheEntries.resize((size_t)2 * capacity, false);
			m_satCacheParity.resize(2);
			B4_CUDA_CHECK(cudaMemsetAsync(m_satCacheKeys.getDeviceBuffer(), 0xFF,
										  sizeof(unsigned long long) * 2 * (size_t)capacity, m_stream));
			B4_CUDA_CHECK(cudaMemsetAsync(m_satCacheParity.getDeviceBuffer(), 0, 2 * sizeof(int), m_stream));
			m_satCacheCapacity = capacity;
		}
		m_satState.resize(nPairs, false);
		m_satPending.resize(nPairs, false);
		b4_cuda::satCacheBeginStepKernel(m_satCacheKeys.getDeviceBuffer(), m_satCacheCapacity,
										 m_satCacheParity.getDeviceBuffer(), m_stream);
		satCache.keys = m_satCacheKeys.getDeviceBuffer();
		satCache.entries = m_satCacheEntries.getDeviceBuffer();
		satCache.capacity = m_satCacheCapacity;
		satCache.parity = m_satCacheParity.getDeviceBuffer();
		satCache.overflow = m_satCacheParity.getDeviceBuffer() + 1;
		satCache.slop = B4_SAT_CACHE_SLOP;
	}
#endif
	int* satState = satCache.capacity > 0 ? m_satState.getDeviceBuffer() : nullptr;
	b4_cuSatCacheEntry* satPending = satCache.capacity > 0 ? m_satPending.getDeviceBuffer() : nullptr;
	//	Hull contact method (kernels/support_contacts_cuda.h):
	//	  - B4_HULL_CONTACT_GJK:     full Jolt GJK/EPA for every hull pair (supportContactsKernel)
	//	  - B4_HULL_CONTACT_GJK_SAT: GJK for separated pairs (only when speculative reach > 0), SAT + clipping once overlapping
	//	  - B4_HULL_CONTACT_SAT:     pure SAT + clipping
	const int method = hullContactMethod();
	const int gjkAllHulls = (method == B4_HULL_CONTACT_GJK) ? 1 : 0;
	const bool hasSpeculativeReach =
		speculative.convex > 0.f || speculative.convexGpu != nullptr || speculative.convexBodies != nullptr;
	const bool gjkSeparatedActive = (method == B4_HULL_CONTACT_GJK_SAT) && hasSpeculativeReach;
	//	Compound child pairs already use warp-parallel SAT + DAT keptPairs (and diagonal neighbor wedges inside dense
	//	multi-hull compounds inflate raw contact counts under GJK corner-corner fallback); opt-in via B4_COMPOUND_GJK_SEP=1.
	static const bool compoundGjkSepEnv =
		getenv("B4_COMPOUND_GJK_SEP") && atoi(getenv("B4_COMPOUND_GJK_SEP")) != 0;
	const bool compoundGjkSeparated = gjkSeparatedActive && compoundGjkSepEnv;
	const int numSupportIndices = (int)m_supportIndexGpu.size();
	const int* supportIndex = numSupportIndices > 0 ? m_supportIndexGpu.getDeviceBuffer() : nullptr;
	const bool supportPairs = gjkAllHulls || numSupportIndices > 0;
	static const int gjkThreads =
		std::max(64, getenv("B4_GJK_THREADS") ? atoi(getenv("B4_GJK_THREADS")) : 4096);
	if (((!hullPairsDone && gjkSeparatedActive) || (compoundGjkSeparated && gpuChildShapes.size())) &&
		(int)m_gjkManifoldWorkspaces.size() < gjkThreads)
		m_gjkManifoldWorkspaces.resize(gjkThreads, false);
#ifdef B4_CPU
	//	(the CPU's hull pass took the primitive pairs too, in the pairs' order: primitiveContactCpu)
	const bool primitivesDone = hullPairsDone && m_hullHullCpu.primitivesDone;
#else
	const bool primitivesDone = false;
#endif
	if (otherPairs && !primitivesDone)
	{
		B4_PROFILE("primitiveContactsKernel");
		b4_cuda::primitiveContactsKernel(
			b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, B4_NP_CAST(b4_cuInt4, pairs->getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuFloat4, gpuVertices.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuFloat4, gpuUniqueEdges.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()),
			gpuIndices.getDeviceBuffer(),
			B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), m_totalContactsOut.getDeviceBuffer(),
			nPairs, contactRoom, m_stream, gNumPairs, speculative,
			//	(a compound of one capsule or sphere as that child: singleChildCapsulePair; the midphase leaves them)
			gpuChildShapes.size() ? B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer())
								  : nullptr);
	}

	B4_PROFILE("computeConvexConvexContactsGPUSAT");


	//	Shorthands for the buffers every kernel takes, in the device-side spelling.
	const b4_cuInt4* pairsIn = B4_NP_CCAST(b4_cuInt4, pairs->getDeviceBuffer());
	b4_cuInt4* pairsInOut = B4_NP_CAST(b4_cuInt4, pairs->getDeviceBuffer());
	const b4_cuFloat4* verticesIn = B4_NP_CCAST(b4_cuFloat4, gpuVertices.getDeviceBuffer());
	const b4_cuFloat4* uniqueEdgesIn = B4_NP_CCAST(b4_cuFloat4, gpuUniqueEdges.getDeviceBuffer());
	const int* indicesIn = gpuIndices.getDeviceBuffer();
	int* totalContactsOut = m_totalContactsOut.getDeviceBuffer();
	b4_cuFloat4* sepNormals = B4_NP_CAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer());
	int* hasSepNormals = m_hasSeparatingNormals.getDeviceBuffer();

	m_sepNormals.resize(nPairs);
	m_hasSeparatingNormals.resize(nPairs);
	//	resize may reallocate, so re-read the pointers that depend on it
	sepNormals = B4_NP_CAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer());
	hasSepNormals = m_hasSeparatingNormals.getDeviceBuffer();

	int concaveCapacity = maxTriConvexPairCapacity;
	m_concaveSepNormals.resize(concaveCapacity);
	m_concaveHasSeparatingNormals.resize(concaveCapacity);
	m_numConcavePairsOut.resizeAndZeroAsync(1);

	m_gpuCompoundPairs.resize(compoundPairCapacity);
	m_gpuCompoundSepNormals.resize(compoundPairCapacity);
	m_gpuHasCompoundSepNormals.resize(compoundPairCapacity);

	m_numCompoundPairsOut.resizeAndZeroAsync(1);

	int numCompoundPairs = 0;
	int numConcavePairs = 0;
	bool compoundHullsDone = false;
	bool runCompoundPrimitives = true;

	{
		m_dmins.resize(nPairs);

		//	The compound midphase's BVH version runs on its own, a warp per pair;
		//	findCompoundPairsKernel and bvhTraversalKernel then skip compounds. It
		//	appends to both the compound pairs and the concave (triangle) pairs.
		if (b4_CompoundMidphaseCUDA == B4_COMPOUND_MIDPHASE_BVH && gpuChildShapes.size())
		{
			B4_PROFILE("compoundMidphaseKernel");
			b4_cuda::compoundMidphaseKernel(
				nPairsLaunch, pairsIn,
				B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
				B4_NP_CCAST(b4_cuAabb_t, clAabbsLocalSpace.getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::b4_cuQuantizedBvhNode, treeNodesGPU->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::b4_cuBvhInfo, bvhInfo->getDeviceBuffer()),
				B4_NP_CAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()), m_numCompoundPairsOut.getDeviceBuffer(),
				compoundPairCapacity, B4_NP_CAST(b4_cuInt4, triangleConvexPairsOut.getDeviceBuffer()),
				m_numConcavePairsOut.getDeviceBuffer(), maxTriConvexPairCapacity, nPairs, m_stream, gNumPairs,
				speculative,
				//	(the pairs primitiveContactsKernel took as a compound's one child: only when it ran)
				otherPairs ? B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer())
						   : nullptr);
		}

		//	numCompoundPairs is not read back before this: the counter is reset
		//	above and only the midphase kernels write it, so that would have been a
		//	synchronised copy for nothing.
		if (otherPairs && gpuChildShapes.size())
		{
			B4_PROFILE("findCompoundPairsKernel");
			b4_cuda::findCompoundPairsKernel(
				b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsIn,
				B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
				verticesIn, uniqueEdgesIn,
				B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
				B4_NP_CAST(b4_cuAabb_t, clAabbsLocalSpace.getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer()),
				B4_NP_CAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()),
				m_numCompoundPairsOut.getDeviceBuffer(),
				B4_NP_CCAST(b4_cuda::narrowphase::b4_cuBvhSubtreeInfo, subTreesGPU->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::b4_cuQuantizedBvhNode, treeNodesGPU->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::narrowphase::b4_cuBvhInfo, bvhInfo->getDeviceBuffer()),
				nPairs, compoundPairCapacity, m_stream, gNumPairs, b4_CompoundMidphaseCUDA, speculative);

		}

		//	The compound pairs' count stays on the device: the stages below loop over it
		//	(at most compoundPairCapacity, the buffers' size) with a launch width that
		//	follows earlier steps' counts.
		if (m_deviceOnlyCounts)
		{
			b4_cuda::ClampCount(m_numCompoundPairsOut.getDeviceBuffer(), compoundPairCapacity,
				m_numCompoundPairsOut.getDeviceBuffer(), m_stream, true);
			b4_cuda::ClampCount(m_numConcavePairsOut.getDeviceBuffer(), maxTriConvexPairCapacity,
				m_numConcavePairsOut.getDeviceBuffer(), m_stream, true);
		}
		numCompoundPairs = compoundPairCapacity;
		if (gpuChildShapes.size())
		{
#ifdef B4_CPU
			static const bool cpuCompoundHull =
				!getenv("B4_COMPOUND_HULL_CPU") || atoi(getenv("B4_COMPOUND_HULL_CPU")) != 0;
			if (cpuCompoundHull && !compoundGjkSeparated)
			{
				B4_PROFILE("compoundHullContactsCpu");
				const int exactCompound = std::min(m_numCompoundPairsOut.at(0), compoundPairCapacity);
				m_hullHullCpu.satCacheOn = satCacheEnabled();
				const int compoundOthers = b4_cuda::compoundHullContactsCpu(
					m_hullHullCpu,
					B4_NP_CCAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()), exactCompound,
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()), (int)convexData.size(),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CCAST(b4_cuGpuChildShape_t, gpuChildShapes.getDeviceBuffer()),
					speculative,
					B4_NP_CAST(b4_cuFloat4, m_gpuCompoundSepNormals.getDeviceBuffer()),
					m_gpuHasCompoundSepNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), totalContactsOut, contactRoom);
				compoundHullsDone = true;
				runCompoundPrimitives = (compoundOthers > 0);
			}
#endif
			if (runCompoundPrimitives)
			{
				B4_PROFILE("processCompoundPairsPrimitivesKernel");
				b4_cuda::processCompoundPairsPrimitivesKernel(
					b4_NpBlocks(compoundLaunchWidth(compoundPairCapacity)), B4_NP_WG_SIZE,
					B4_NP_CCAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CAST(b4_cuda::narrowphase::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer()),
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), totalContactsOut,
					numCompoundPairs, contactRoom, m_stream, m_numCompoundPairsOut.getDeviceBuffer(), speculative);
			}

			if (!compoundHullsDone && compoundGjkSeparated)
			{
				B4_PROFILE("gjkSeparatedCompoundKernel");
				b4_cuda::gjkSeparatedCompoundKernel(
					m_gjkManifoldWorkspaces.getDeviceBuffer(), gjkThreads,
					B4_NP_CCAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()),
					verticesIn, B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CCAST(b4_cuGpuChildShape_t, gpuChildShapes.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, m_gpuCompoundSepNormals.getDeviceBuffer()),
					m_gpuHasCompoundSepNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), totalContactsOut,
					numCompoundPairs, contactRoom, m_numCompoundPairsOut.getDeviceBuffer(), speculative, m_stream);
			}

			if (!compoundHullsDone)
			{
				B4_PROFILE("processCompoundPairsKernel");
				b4_cuda::processCompoundPairsKernel(
					b4_NpBlocks(compoundLaunchWidth(compoundPairCapacity)), B4_NP_WG_SIZE,
					B4_NP_CCAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CAST(b4_cuda::narrowphase::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, m_gpuCompoundSepNormals.getDeviceBuffer()),
					m_gpuHasCompoundSepNormals.getDeviceBuffer(), numCompoundPairs, m_stream,
					m_numCompoundPairsOut.getDeviceBuffer(), speculative, compoundGjkSeparated ? 1 : 0);
			}
		}
	}


	bool concaveHullsDone = false;
	bool runConcaveSpheres = true;
	if (treeNodesGPU->size())
	{
		{
			B4_PROFILE("bvhTraversalKernel");
			b4_cuda::bvhTraversalKernel(
				b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsIn,
				B4_NP_CCAST(b4_cuda::bvh::BodyData, bodyBuf->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::bvh::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
				B4_NP_CAST(b4_cuda::bvh::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
				B4_NP_CAST(b4_cuInt4, triangleConvexPairsOut.getDeviceBuffer()),
				m_numConcavePairsOut.getDeviceBuffer(),
				B4_NP_CCAST(b4_cuda::bvh::btBvhSubtreeInfo, subTreesGPU->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::bvh::btQuantizedBvhNode, treeNodesGPU->getDeviceBuffer()),
				B4_NP_CCAST(b4_cuda::bvh::b4_cuBvhInfo, bvhInfo->getDeviceBuffer()),
				nPairs, maxTriConvexPairCapacity, m_stream, gNumPairs, b4_CompoundMidphaseCUDA, speculative);
		}

		//	The concave (triangle) pairs' count stays on the device. Their clipping
		//	scratch, and the launch width, are sized by a capacity that follows earlier
		//	steps' counts (pollCounts); pairs beyond it are dropped for a step, and
		//	counted (getDropped).
		if (!m_deviceOnlyCounts && (m_exactCounts || m_firstConcaveCount.needed()))
		{
			//	(exact counts: read back, as the stage API and B4_EXACT_COUNTS want; else
			//	for the first capacity)
			const int count = std::min(m_numConcavePairsOut.at(0), maxTriConvexPairCapacity);
			m_concaveHighWater = std::max(m_concaveHighWater, count);
			m_firstConcaveCount.read(count);
			if (m_exactCounts)
				m_exactConcavePairs = count;
		}
		numConcavePairs = !m_deviceOnlyCounts && m_exactCounts ? m_exactConcavePairs : concavePairCapacity(maxTriConvexPairCapacity);
		if (numConcavePairs)
		{
#ifdef B4_CPU
			static const bool cpuConcaveHull =
				!getenv("B4_CONCAVE_HULL_CPU") || atoi(getenv("B4_CONCAVE_HULL_CPU")) != 0;
			if (cpuConcaveHull)
			{
				B4_PROFILE("concaveHullContactsCpu");
				const int exactConcave = std::min(m_numConcavePairsOut.at(0), numConcavePairs);
				const int concaveOthers = b4_cuda::concaveHullContactsCpu(
					m_hullHullCpu, B4_NP_CAST(b4_cuInt4, triangleConvexPairsOut.getDeviceBuffer()), exactConcave,
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()), (int)convexData.size(),
					verticesIn, uniqueEdgesIn, B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CCAST(b4_cuGpuChildShape_t, gpuChildShapes.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuFloat4, clAabbsWorldSpace.getDeviceBuffer()), speculative,
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), totalContactsOut, contactRoom);
				concaveHullsDone = true;
				runConcaveSpheres = (concaveOthers > 0);
			}
#endif
			if (!concaveHullsDone)
			{
				resizeClippingScratch(clippingFacesOutGPU, numConcavePairs);
				resizeClippingScratch(worldNormalsAGPU, numConcavePairs);
				resizeClippingScratch(worldVertsA1GPU, vertexFaceCapacity * numConcavePairs);
				resizeClippingScratch(worldVertsB1GPU, vertexFaceCapacity * numConcavePairs);

				B4_PROFILE("findConcaveSeparatingAxisKernel");
				b4_cuda::findConcaveSeparatingAxisKernel(
					b4_NpBlocks(numConcavePairs), B4_NP_WG_SIZE,
					B4_NP_CAST(b4_cuInt4, triangleConvexPairsOut.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer()),
					B4_NP_CAST(b4_cuda::narrowphase::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, m_concaveSepNormals.getDeviceBuffer()),
					m_concaveHasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsA1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldNormalsAGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB1GPU.getDeviceBuffer()),
					vertexFaceCapacity, numConcavePairs, m_stream, m_numConcavePairsOut.getDeviceBuffer(), speculative);
			}
		}
	}

	if (numConcavePairs && runConcaveSpheres)
	{
		B4_PROFILE("findConcaveSphereContactsKernel");
		b4_cuda::findConcaveSphereContactsKernel(
			b4_NpBlocks(numConcavePairs), B4_NP_WG_SIZE,
			B4_NP_CAST(b4_cuInt4, triangleConvexPairsOut.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
			B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
			verticesIn, uniqueEdgesIn,
			B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
			B4_NP_CCAST(b4_cuda::narrowphase::btGpuChildShape, gpuChildShapes.getDeviceBuffer()),
			B4_NP_CAST(b4_cuda::narrowphase::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
			B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), totalContactsOut,
			numConcavePairs, contactRoom, m_stream, m_numConcavePairsOut.getDeviceBuffer(), speculative);
	}

	//	contact clipping
	{

		//concave-convex contact clipping
		if (numConcavePairs && !concaveHullsDone)
		{
			resizeClippingScratch(worldVertsB2GPU, vertexFaceCapacity * numConcavePairs);

			{
				B4_PROFILE("clipFacesAndFindContacts");
				b4_cuda::clipFacesAndFindContactsKernel(
					b4_NpBlocks(numConcavePairs), B4_NP_WG_SIZE,
					B4_NP_CCAST(b4_cuFloat4, m_concaveSepNormals.getDeviceBuffer()),
					m_concaveHasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsA1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldNormalsAGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()),
					vertexFaceCapacity, numConcavePairs, 0 /*debugMode*/, m_stream,
					m_numConcavePairsOut.getDeviceBuffer());
			}

			{
				B4_PROFILE("newContactReductionKernel");
				//	The kernel compares the *global* running contact index against
				//	this capacity, so it has to be the real size of contactOut.
				//	The original passed nContacts + numConcavePairs, and nContacts
				//	is the host-side count, which is 0 here - the device counter is
				//	reset per frame. That made the cap just numConcavePairs, so as
				//	soon as anything else in the scene had produced more contacts
				//	than there were concave pairs, every convex-against-triangle
				//	contact was silently discarded - and a body with no mesh contact
				//	falls through a mesh for good. Contacts from unrelated bodies
				//	metres away were enough to do it. The convex-convex reduction
				//	below already uses the room for contacts for exactly this reason,
				//	and findConcaveSphereContactsKernel always did, which is why
				//	spheres on a mesh were unaffected and boxes were not.
				const int newContactCapacity = contactRoom;

				b4_cuda::newContactReductionKernel(
					b4_NpBlocks(numConcavePairs), B4_NP_WG_SIZE,
					B4_NP_CAST(b4_cuInt4, triangleConvexPairsOut.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuFloat4, m_concaveSepNormals.getDeviceBuffer()),
					m_concaveHasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()),
					totalContactsOut, vertexFaceCapacity, newContactCapacity, numConcavePairs, m_stream,
					m_numConcavePairsOut.getDeviceBuffer());
			}
		}

		//convex-convex contact clipping
		{
			B4_PROFILE("clipHullHullKernel");

			if (!hullPairsDone)
			{
				resizeClippingScratch(worldVertsB1GPU, vertexFaceCapacity * nPairs);
				resizeClippingScratch(clippingFacesOutGPU, nPairs);
				resizeClippingScratch(worldNormalsAGPU, nPairs);
				resizeClippingScratch(worldVertsA1GPU, vertexFaceCapacity * nPairs);
				resizeClippingScratch(worldVertsB2GPU, vertexFaceCapacity * nPairs);
			}

			if (!hullPairsDone)
			{
				B4_PROFILE("findSeparatingAxisVertexFaceKernel");
				b4_cuda::findSeparatingAxisVertexFaceKernel(
					b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsIn,
					B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CAST(b4_cuda::narrowphase::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
					sepNormals, hasSepNormals, m_dmins.getDeviceBuffer(), nPairs, m_stream, gNumPairs, speculative,
					satCache, satState, satPending, supportIndex, numSupportIndices, gjkAllHulls,
					gjkSeparatedActive ? 1 : 0);
			}

			if (!hullPairsDone)
			{
				B4_PROFILE("findSeparatingAxisEdgeEdgeKernel");
				b4_cuda::findSeparatingAxisEdgeEdgeKernel(
					b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsIn,
					B4_NP_CCAST(b4_cuda::narrowphase::BodyData, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::btCollidableGpu, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuda::narrowphase::ConvexPolyhedronCL, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuda::narrowphase::btGpuFace, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CAST(b4_cuda::narrowphase::btAabbCL, clAabbsWorldSpace.getDeviceBuffer()),
					sepNormals, hasSepNormals, m_dmins.getDeviceBuffer(), nPairs, m_stream, gNumPairs, speculative,
					satCache, satState, satPending, gjkSeparatedActive ? 1 : 0);
			}

			//	Under B4_HULL_CONTACT_GJK_SAT, SAT marked strictly separated speculative pairs (flag 2); resolve ONLY
			//	those with GJK + supporting-face manifold (zero GJK work on overlapping or far-apart pairs!).
			if (!hullPairsDone && gjkSeparatedActive)
			{
				B4_PROFILE("gjkSeparatedHullKernel");
				b4_cuda::gjkSeparatedHullKernel(
					m_gjkManifoldWorkspaces.getDeviceBuffer(), gjkThreads, pairsIn,
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()), verticesIn,
					B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn, supportIndex,
					numSupportIndices, B4_NP_CAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer()),
					m_hasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()), vertexFaceCapacity, nPairs, gNumPairs,
					speculative, m_stream);
			}

			if (!hullPairsDone)
			{
				B4_PROFILE("findClippingFacesKernel");
				b4_cuda::findClippingFacesKernel(
					b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsIn,
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CCAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer()),
					m_hasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsA1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldNormalsAGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB1GPU.getDeviceBuffer()),
					vertexFaceCapacity, nPairs, m_stream, gNumPairs);
			}

			if (!hullPairsDone)
			{
				B4_PROFILE("clipFacesAndFindContacts");
				b4_cuda::clipFacesAndFindContactsKernel(
					b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE,
					B4_NP_CCAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer()),
					m_hasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsA1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldNormalsAGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()),
					vertexFaceCapacity, nPairs, 0 /*debugMode*/, m_stream, gNumPairs);
			}

			//	The hull pairs that take GJK / EPA, which the separating axis kernels and the clipping left alone: their
			//	contacts where the clipping puts a pair's, for the reduction (kernels/support_contacts_cuda.h)
			if (!hullPairsDone && supportPairs)
			{
				B4_PROFILE("supportContactsKernel");
				//	(a fixed number of threads, each with its workspace in global memory: see supportContactsKernel)
				if ((int)m_gjkWorkspaces.size() < gjkThreads)
					m_gjkWorkspaces.resize(gjkThreads, false);
				b4_cuda::supportContactsKernel(
					m_gjkWorkspaces.getDeviceBuffer(), gjkThreads, pairsIn,
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()), verticesIn,
					B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn, supportIndex,
					numSupportIndices, numSupportIndices > 0 ? m_supportShapesGpu.getDeviceBuffer() : nullptr,
					gjkAllHulls, B4_NP_CAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer()),
					m_hasSeparatingNormals.getDeviceBuffer(), B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()), vertexFaceCapacity, nPairs, gNumPairs,
					speculative, m_stream);
			}

			if (!hullPairsDone)
			{
				//	Was nContacts + nPairs, which needed the count on the host. The
				//	kernel emits at most one contact per pair and contactOut has
				//	room for contactRoom, so this is the same
				//	bound in every non-overflowing case - and in an overflowing one
				//	the kernel's own dstIdx < capacity test is what protects it.
				const int newContactCapacity = contactRoom;

				B4_PROFILE("newContactReductionKernel");
				b4_cuda::newContactReductionKernel(
					b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsInOut,
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuFloat4, m_sepNormals.getDeviceBuffer()),
					m_hasSeparatingNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()),
					B4_NP_CAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()),
					totalContactsOut, vertexFaceCapacity, newContactCapacity, nPairs, m_stream, gNumPairs);
			}

			//	(a pair whose cached axis was taken but clipped to no points: its entry goes, see sat_cache.h)
			if (!hullPairsDone && satCache.capacity > 0)
			{
				b4_cuda::satCacheDropUntouchedKernel(
					b4_NpBlocks(nPairsLaunch), B4_NP_WG_SIZE, pairsIn, satState, hasSepNormals,
					B4_NP_CCAST(b4_cuInt4, clippingFacesOutGPU.getDeviceBuffer()), nPairs, gNumPairs, satCache,
					m_stream);
				//	B4_SAT_CACHE_STATS=n: every n steps, how the hull pairs' cached axes went (waits for the stream)
				//	(not while the step is captured into a CUDA graph: nothing can wait then)
				static const int statsEvery = getenv("B4_SAT_CACHE_STATS") ? atoi(getenv("B4_SAT_CACHE_STATS")) : 0;
				static int statsStep = 0;
				cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
				if (statsEvery > 0)
					B4_CUDA_CHECK(cudaStreamIsCapturing(m_stream, &capture));
				if (statsEvery > 0 && capture == cudaStreamCaptureStatusNone && ++statsStep % statsEvery == 0)
				{
					int n = nPairs;
					if (gNumPairs)
						B4_CUDA_CHECK(cudaMemcpyAsync(&n, gNumPairs, sizeof(int), cudaMemcpyDeviceToHost, m_stream));
					B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
					n = std::min(n, nPairs);
					b4_Array<int> states;
					states.resizeNoInit((size_t)std::max(n, 1));
					if (n > 0)
						m_satState.copyToHostPointer(states.data(), (size_t)n, 0, true);
					int count[4] = {0, 0, 0, 0};
					for (int k = 0; k < n; k++)
						count[states[(size_t)k] & 3]++;
					printf("SAT cache, step %d: %d hull pairs: %d taken, %d apart by the cached axis, %d full tests\n",
						   statsStep, count[1] + count[2] + count[3], count[1], count[2], count[3]);
				}
			}

			if (gpuChildShapes.size() && !compoundHullsDone)
			{
				B4_PROFILE("clipCompoundsHullHullKernel");
				//	(the clipped faces of each of the launch's threads, after the convex
				//	pairs' are done with the scratch; the kernel strides over the pairs, so
				//	its launch is capped: the scratch, 2 x vertexFaceCapacity vertices a thread -
				//	64 with faces of up to 32 - stays at most what 1M threads of 64 needed
				//	(2 GB) however large the capacity or the largest face)
				const int maxThreads = std::max(B4_NP_WG_SIZE, (64 << 20) / std::max(vertexFaceCapacity, 1));
				const int blocks =
					b4_NpBlocks(std::min(std::min(compoundLaunchWidth(compoundPairCapacity), 1 << 20), maxThreads));
				const size_t scratch = (size_t)vertexFaceCapacity * blocks * B4_NP_WG_SIZE;
				resizeClippingScratch(worldVertsB1GPU, scratch);
				resizeClippingScratch(worldVertsB2GPU, scratch);
				b4_cuda::clipCompoundsHullHullKernel(
					blocks, B4_NP_WG_SIZE,
					B4_NP_CCAST(b4_cuInt4, m_gpuCompoundPairs.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuRigidBodyData_t, bodyBuf->getDeviceBuffer()),
					B4_NP_CCAST(b4_cuCollidable_t, gpuCollidables.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuConvexPolyhedronData_t, convexData.getDeviceBuffer()),
					verticesIn, uniqueEdgesIn,
					B4_NP_CCAST(b4_cuGpuFace_t, gpuFaces.getDeviceBuffer()), indicesIn,
					B4_NP_CCAST(b4_cuGpuChildShape_t, gpuChildShapes.getDeviceBuffer()),
					B4_NP_CCAST(b4_cuFloat4, m_gpuCompoundSepNormals.getDeviceBuffer()),
					m_gpuHasCompoundSepNormals.getDeviceBuffer(),
					B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer()), totalContactsOut,
					compoundPairCapacity, contactRoom, B4_NP_CAST(b4_cuFloat4, worldVertsB1GPU.getDeviceBuffer()),
					B4_NP_CAST(b4_cuFloat4, worldVertsB2GPU.getDeviceBuffer()), m_stream,
					m_numCompoundPairsOut.getDeviceBuffer(), vertexFaceCapacity);
			}
		}
	}

	//	The running contact count stays on the device. With exact counts (and for
	//	the first capacity) it is read back here, waiting for the stream; else
	//	the step's contacts are a capacity that follows the earlier steps' counts,
	//	and the solver reads the count, clamped to it, on the device.
	if (!m_deviceOnlyCounts && (m_exactContactCount || m_firstContactCount.needed()))
	{
		nContacts = m_totalContactsOut.at(0);
		if (nContacts > contactRoom && contactRoom < maxContactCapacity)
		{
			//	More than there was room for: again, with room for them (the counters
			//	and the pairs' contact indices are all written anew).
			m_contactHighWater = std::max(m_contactHighWater, std::min(nContacts, maxContactCapacity));
			nContacts = nContactsIn;
			computeConvexConvexContactsGPUSAT(
				pairs, nPairs, bodyBuf, contactOut, nContacts, oldContacts, maxContactCapacity, compoundPairCapacity,
				convexData, gpuVertices, gpuUniqueEdges, gpuFaces, gpuIndices, gpuCollidables, gpuChildShapes,
				clAabbsWorldSpace, clAabbsLocalSpace, worldVertsB1GPU, clippingFacesOutGPU, worldNormalsAGPU,
				worldVertsA1GPU, worldVertsB2GPU, bvhDataUnused, treeNodesGPU, subTreesGPU, bvhInfo, numObjects,
				maxTriConvexPairCapacity, triangleConvexPairsOut, numTriConvexPairsOut, gNumPairs, nPairsLaunchCapacity,
				vertexFaceCapacity);
			return;
		}
		if (nContacts > maxContactCapacity)
		{
			b4_Error("Error: contacts exceeds capacity (%d/%d)\n", nContacts, maxContactCapacity);
			nContacts = maxContactCapacity;
		}
		m_contactHighWater = std::max(m_contactHighWater, nContacts);
		m_firstContactCount.read(nContacts);
	}
#ifdef B4_CPU
	{
		//	(m_unused2 is the recycled manifold's cache entry, from hullHullContactsCpu: nothing on the others' contacts;
		//	the counts are host memory on the CPU backend)
		const int count = std::min(m_totalContactsOut.at(0), contactRoom);
		b4_cuContact4Data* contacts = B4_NP_CAST(b4_cuContact4Data, contactOut->getDeviceBuffer());
		const int hullFirst = hullPairsDone ? m_hullHullCpu.firstContact : 0;
		const int hullLast = hullPairsDone ? std::min(hullFirst + m_hullHullCpu.numContacts, count) : 0;
		for (int i = 0; i < std::min(hullFirst, count); i++)
			contacts[i].m_unused2 = 0;
		for (int i = std::max(hullLast, hullFirst); i < count; i++)
			contacts[i].m_unused2 = 0;
	}
#endif
	if (m_deviceOnlyCounts || !m_exactContactCount)
		nContacts = contactCapacity(maxContactCapacity);
	m_contactCountExact = !m_deviceOnlyCounts && m_exactContactCount;
	b4_cuda::ClampCount(totalContactsOut, nContacts, m_numContacts.getDeviceBuffer(), m_stream, m_deviceOnlyCounts);
	contactOut->resize(nContacts);

	//	The compound and concave pairs' and the contacts' counts, for the next steps'
	//	launch widths and capacities, without waiting.
	using AsyncCounts = b4_AsyncCountsCUDA<Counts>;
	if (!m_deviceOnlyCounts)
		m_counts.issue(m_stream, {AsyncCounts::field(offsetof(Counts, compoundPairs), m_numCompoundPairsOut.getDeviceBuffer()),
							  AsyncCounts::field(offsetof(Counts, concavePairs), m_numConcavePairsOut.getDeviceBuffer()),
							  AsyncCounts::field(offsetof(Counts, contacts), totalContactsOut),
							  AsyncCounts::value(offsetof(Counts, concaveCapacity), numConcavePairs),
							  AsyncCounts::value(offsetof(Counts, contactCapacity), nContacts),
							  AsyncCounts::value(offsetof(Counts, compoundCapacity), compoundPairCapacity)});
}
