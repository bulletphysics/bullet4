// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/Raycast/b4_GpuRaycast.cpp
Originally written by Erwin Coumans.
*/
#include "bullet4/raycast/gpu_raycast_cuda.h"

#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"
#include "bullet4/broadphase/gpu_parallel_linear_bvh_cuda.h"
#include "bullet4/parallel/fill_cuda.h"
#include "bullet4/parallel/radix_sort32_cuda.h"
#include "bullet4/raycast/kernels/ray_cast_kernels_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"

#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/logging.h"
#include "bullet4/collision/narrow_phase/bvh_info.h"
#include "bullet4/collision/narrow_phase/quantized_bvh.h"

#include <cstdlib>
#include <cstring>

static_assert(sizeof(b4_cuda::RayCastBvhInfo) == sizeof(b4_BvhInfo), "RayCastBvhInfo is b4_BvhInfo");
static_assert(sizeof(b4_cuda::RayCastBvhNode) == sizeof(b4_QuantizedBvhNode), "RayCastBvhNode is b4_QuantizedBvhNode");

#define B4_RAYCAST_WG_SIZE 64

static int b4_RaycastBlocks(int n) { return (n + B4_RAYCAST_WG_SIZE - 1) / B4_RAYCAST_WG_SIZE; }

struct b4_GpuRaycastInternalDataCUDA
{
	cudaStream_t m_stream;

	b4_GpuParallelLinearBvhCUDA* m_plbvh;
	b4_RadixSort32CUDA* m_radixSorter;
	b4_FillCUDA* m_fill;

	//1 element per ray
	b4_CudaArray<b4_RayInfo>* m_gpuRays;
	b4_CudaArray<b4_RayHit>* m_gpuHitResults;
	b4_CudaArray<int>* m_firstRayRigidPairIndexPerRay;
	b4_CudaArray<int>* m_numRayRigidPairsPerRay;

	//1 element per (ray index, rigid index) pair, where the ray intersects with the rigid's AABB
	b4_CudaArray<int>* m_gpuNumRayRigidPairs;
	b4_CudaArray<b4_cuInt2>* m_gpuRayRigidPairs;  //x == ray index, y == rigid index
	b4_CudaArray<b4_QueryFilter>* m_gpuFilters;    //	castRays' per-ray filters, uploaded
	b4_CudaArray<b4_cuFloat4>* m_packedSmall;      //	the PLBVH's nodes packed for the fused walk
	b4_CudaArray<b4_cuFloat4>* m_packedLarge;      //	(and its large-AABB tree's)
	b4_CudaArray<unsigned>* m_childGroups;         //	packing scratch
	b4_CudaArray<int>* m_visits;
	bool m_packedValid;                            //	packed from the current BVH,
	const void* m_packedProps;                     //	these body properties
	int m_packedPropsVersion;                      //	at this version

	///	How many candidate bodies each ray is given room for. The original fixes
	///	this at 16; it grows here when a cast overflows, and is kept so the next
	///	cast starts from a size that worked.
	int m_rayRigidPairsPerRay;
	bool m_bvhValid;
	const void* m_lastBroadphase;
	size_t m_lastNumAabbs;
};

///	Overflow means re-running the ray traversal, so bound it. Each attempt grows by
///	half again past what was actually needed, so this is far more headroom than a
///	scene can realistically ask for.
static const int kMaxRaycastGrowAttempts = 8;

b4_GpuRaycastCUDA::b4_GpuRaycastCUDA(cudaStream_t stream)
{
	m_data = new b4_GpuRaycastInternalDataCUDA;
	m_data->m_stream = stream;
	m_data->m_rayRigidPairsPerRay = 16;
	m_data->m_bvhValid = false;
	m_data->m_lastBroadphase = nullptr;
	m_data->m_lastNumAabbs = 0;

	m_data->m_plbvh = new b4_GpuParallelLinearBvhCUDA(stream);
	m_data->m_radixSorter = new b4_RadixSort32CUDA(stream);
	m_data->m_fill = new b4_FillCUDA(stream);

	m_data->m_gpuRays = new b4_CudaArray<b4_RayInfo>(stream);
	m_data->m_gpuHitResults = new b4_CudaArray<b4_RayHit>(stream);
	m_data->m_firstRayRigidPairIndexPerRay = new b4_CudaArray<int>(stream);
	m_data->m_numRayRigidPairsPerRay = new b4_CudaArray<int>(stream);
	m_data->m_gpuNumRayRigidPairs = new b4_CudaArray<int>(stream);
	m_data->m_gpuRayRigidPairs = new b4_CudaArray<b4_cuInt2>(stream);
	m_data->m_gpuFilters = new b4_CudaArray<b4_QueryFilter>(stream);
	m_data->m_packedSmall = new b4_CudaArray<b4_cuFloat4>(stream);
	m_data->m_packedLarge = new b4_CudaArray<b4_cuFloat4>(stream);
	m_data->m_childGroups = new b4_CudaArray<unsigned>(stream);
	m_data->m_visits = new b4_CudaArray<int>(stream);
	m_data->m_packedValid = false;
	m_data->m_packedProps = nullptr;
	m_data->m_packedPropsVersion = 0;
}

b4_GpuRaycastCUDA::~b4_GpuRaycastCUDA()
{
	delete m_data->m_plbvh;
	delete m_data->m_radixSorter;
	delete m_data->m_fill;

	delete m_data->m_gpuRays;
	delete m_data->m_gpuHitResults;
	delete m_data->m_firstRayRigidPairIndexPerRay;
	delete m_data->m_numRayRigidPairsPerRay;
	delete m_data->m_gpuNumRayRigidPairs;
	delete m_data->m_gpuRayRigidPairs;
	delete m_data->m_gpuFilters;
	delete m_data->m_packedSmall;
	delete m_data->m_packedLarge;
	delete m_data->m_childGroups;
	delete m_data->m_visits;

	delete m_data;
}

int b4_GpuRaycastCUDA::resolveMethod(int method)
{
	if (method == B4_RAYCAST_METHOD_FUSED || method == B4_RAYCAST_METHOD_LEGACY)
		return method;
	static const int fromEnv = []() {
		const char* e = getenv("B4_RAYCAST");
		return (e && !strcmp(e, "legacy")) ? (int)B4_RAYCAST_METHOD_LEGACY : (int)B4_RAYCAST_METHOD_FUSED;
	}();
	return fromEnv;
}

namespace
{
b4_bvhq::TreeView treeView(const b4_GpuParallelLinearBvhCUDA& t)
{
	b4_bvhq::TreeView v;
	v.root = t.getRootNodeIndexGpu();
	v.children = t.getInternalNodeChildNodesGpu();
	v.nodeAabbs = t.getInternalNodeAabbsGpu();
	v.leaves = t.getLeavesGpu();
	v.leafAabbs = t.getLeafNodeAabbsGpu();
	v.internalParents = t.getInternalNodeParentNodesGpu();
	v.leafParents = t.getLeafNodeParentNodesGpu();
	v.numLeaves = t.getNumLeaves();
	return v;
}

//	t's internal nodes packed into `packed` (b4_bvhq::packNode), with the bodies' groups.
void packTree(const b4_GpuParallelLinearBvhCUDA& t, const b4_RayCastBodyFilter& bodies, b4_CudaArray<b4_cuFloat4>& packed,
			  b4_CudaArray<unsigned>& childGroups, b4_CudaArray<int>& visits, cudaStream_t stream)
{
	const int numInternal = t.getNumLeaves() - 1;
	if (numInternal <= 0)
	{
		packed.resize(0);
		return;
	}
	packed.resize((size_t)numInternal * 4, false);
	childGroups.resize((size_t)numInternal * 2, false);
	visits.resize((size_t)numInternal, false);
	b4_cuda::packBvhNodes(treeView(t), numInternal, bodies.m_props, bodies.m_props ? bodies.m_numProps : 0,
						  childGroups.getDeviceBuffer(), visits.getDeviceBuffer(), packed.getDeviceBuffer(), stream);
}

b4_bvhq::PackedTree packedView(const b4_GpuParallelLinearBvhCUDA& t, const b4_CudaArray<b4_cuFloat4>& packed)
{
	b4_bvhq::PackedTree p;
	p.tree = treeView(t);
	p.nodes = packed.size() > 0 ? packed.getDeviceBuffer() : nullptr;
	return p;
}
}  // namespace

///	The raycast PLBVH over the broadphase's AABBs, built when they changed (invalidateBvh) or the broadphase did.
void b4_GpuRaycastCUDA::ensureBvh(b4_GpuBroadphaseInterfaceCUDA* broadphase)
{
	const size_t numAabbs = broadphase->getAllAabbsGPU().size();
	if (!m_data->m_bvhValid || m_data->m_lastBroadphase != broadphase || m_data->m_lastNumAabbs != numAabbs)
	{
		//	Avoid a mid-build host sync for small/medium scenes where depth <= 64 costs almost nothing.
		const bool deviceOnly = broadphase->getSmallAabbIndicesGPU().size() <= 256;
		m_data->m_plbvh->build(broadphase->getAllAabbsGPU(), broadphase->getSmallAabbIndicesGPU(),
							   broadphase->getLargeAabbIndicesGPU(), deviceOnly);
		m_data->m_packedValid = false;
		m_data->m_bvhValid = true;
		m_data->m_lastBroadphase = broadphase;
		m_data->m_lastNumAabbs = numAabbs;
	}
}


bool b4_GpuRaycastCUDA::prepareQueryTrees(b4_GpuBroadphaseInterfaceCUDA* broadphase,
										  const b4_RayCastBodyFilter& bodyFilter, b4_cuda::RayCastTrees* trees)
{
	const size_t numAabbs = broadphase->getAllAabbsGPU().size();
	if (numAabbs == 0 || (broadphase->getSmallAabbIndicesGPU().size() == 0 && broadphase->getLargeAabbIndicesGPU().size() == 0))
		return false;
	ensureBvh(broadphase);
	const b4_GpuParallelLinearBvhCUDA& tree = *m_data->m_plbvh;
	if (!m_data->m_packedValid || m_data->m_packedProps != bodyFilter.m_props ||
		m_data->m_packedPropsVersion != bodyFilter.m_propsVersion)
	{
		packTree(tree, bodyFilter, *m_data->m_packedSmall, *m_data->m_childGroups, *m_data->m_visits, m_data->m_stream);
		if (const b4_GpuParallelLinearBvhCUDA* large = tree.getLargeBvh())
			packTree(*large, bodyFilter, *m_data->m_packedLarge, *m_data->m_childGroups, *m_data->m_visits,
					 m_data->m_stream);
		else
			m_data->m_packedLarge->resize(0);
		m_data->m_packedValid = true;
		m_data->m_packedProps = bodyFilter.m_props;
		m_data->m_packedPropsVersion = bodyFilter.m_propsVersion;
	}
	trees->small = packedView(tree, *m_data->m_packedSmall);
	const b4_GpuParallelLinearBvhCUDA* large = tree.getLargeBvh();
	trees->largeIsTree = large != nullptr;
	if (large)
		trees->large = packedView(*large, *m_data->m_packedLarge);
	else
	{
		trees->large = trees->small;
		trees->large.tree.numLeaves = 0;
	}
	trees->largeList.aabbs = tree.getLargeAabbsGpu();
	trees->largeList.count = large ? 0 : tree.getNumLargeAabbs();
	return true;
}

///	The GPU half of a cast, shared by the host-array and device-pointer entry
///	points. Everything it touches is already on the device.
void b4_GpuRaycastCUDA::castRaysInternal(b4_CudaArray<b4_RayInfo>& gpuRays, b4_CudaArray<b4_RayHit>& gpuHitResults,
										int numRays,
										const b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
										b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastOptions& options,
										const b4_QueryFilter* filtersGpu, const b4_RayCastBodyFilter& bodyFilter)
{
	B4_PROFILE("castRaysGPU");

	if (!numRays)
		return;

	const size_t numAabbs = broadphase->getAllAabbsGPU().size();
	//	An empty world (no bodies yet, e.g. a scene that spawns everything later) has nothing to hit: the hit results
	//	keep the misses the caller initialized them with. Building a PLBVH over zero AABBs is not defined.
	if (numAabbs == 0 || (broadphase->getSmallAabbIndicesGPU().size() == 0 && broadphase->getLargeAabbIndicesGPU().size() == 0))
		return;
	ensureBvh(broadphase);

	b4_cuda::RayCastQueries queries;
	queries.rays = reinterpret_cast<const b4_cuda::b4_RayInfo*>(gpuRays.getDeviceBuffer());
	queries.hits = reinterpret_cast<b4_cuda::b4_RayHit*>(gpuHitResults.getDeviceBuffer());
	queries.numRays = numRays;
	queries.filters = filtersGpu;
	queries.filter = options.m_filter;
	queries.anyHit = options.m_anyHit;

	b4_cuda::RayCastWorld world;
	world.bodies = reinterpret_cast<const b4_cuda::RayCastBody*>(narrowphaseData->m_bodyBufferGPU->getDeviceBuffer());
	world.collidables =
		reinterpret_cast<const b4_cuda::RayCastCollidable*>(narrowphaseData->m_collidablesGPU->getDeviceBuffer());
	world.faces = reinterpret_cast<const b4_cuda::RayCastGpuFace*>(narrowphaseData->m_convexFacesGPU->getDeviceBuffer());
	world.convexShapes =
		reinterpret_cast<const b4_cuda::RayCastConvexPolyhedron*>(narrowphaseData->m_convexPolyhedraGPU->getDeviceBuffer());
	world.childShapes =
		reinterpret_cast<const b4_cuda::RayCastChildShape*>(narrowphaseData->m_gpuChildShapes->getDeviceBuffer());
	world.meshes = b4_cuda::RayCastMeshes{
		reinterpret_cast<const b4_cuda::RayCastBvhInfo*>(narrowphaseData->m_bvhInfoGPU->getDeviceBuffer()),
		reinterpret_cast<const b4_cuda::RayCastBvhNode*>(narrowphaseData->m_treeNodesGPU->getDeviceBuffer()),
		reinterpret_cast<const b4_cuFloat4*>(narrowphaseData->m_convexVerticesGPU->getDeviceBuffer()),
		narrowphaseData->m_convexIndicesGPU->getDeviceBuffer()};
	world.props = bodyFilter.m_props;
	world.numProps = bodyFilter.m_props ? bodyFilter.m_numProps : 0;
	world.bodyEnvs = bodyFilter.m_envs;
	world.numBodyEnvs = bodyFilter.m_envs ? bodyFilter.m_numEnvs : 0;

	if (resolveMethod(options.m_method) == B4_RAYCAST_METHOD_FUSED)
	{
		B4_PROFILE("ray cast fused");
		b4_cuda::RayCastTrees trees;
		if (!prepareQueryTrees(broadphase, bodyFilter, &trees))
			return;
		b4_cuda::rayCastFused(queries, world, trees, m_data->m_stream);
		return;
	}

	{
		m_data->m_firstRayRigidPairIndexPerRay->resize(numRays);
		m_data->m_numRayRigidPairsPerRay->resize(numRays);

		m_data->m_gpuNumRayRigidPairs->resize(1);
		//	Candidate bodies per ray for the broadphase pass. The original fixes this
		//	at 16 and, when a ray overlaps more, simply clamps the count - keeping an
		//	arbitrary 16 of them. The kept subset is not the nearest, so the ray then
		//	reports a body that is not the first one along it. An oblique ray through
		//	a dense pile overlaps far more than 16 AABBs, which is exactly the case
		//	mouse picking generates, so the buffer is grown and the pass retried
		//	below instead.
		m_data->m_gpuRayRigidPairs->resize(numRays * m_data->m_rayRigidPairsPerRay);
	}

	int numRayRigidPairs = -1;
	for (int attempt = 0;; attempt++)
	{
		m_data->m_plbvh->testRaysAgainstBvhAabbs(gpuRays, *m_data->m_gpuNumRayRigidPairs,
												 *m_data->m_gpuRayRigidPairs);

		m_data->m_gpuNumRayRigidPairs->copyToHostPointer(&numRayRigidPairs, 1);
		if (numRayRigidPairs <= (int)m_data->m_gpuRayRigidPairs->size())
			break;

		//	Overflowed. The counter tells us exactly how many were needed, so grow
		//	past that and run the pass again - the BVH is already built, so a retry
		//	is just the ray traversal. The per-ray figure is remembered so a scene
		//	that needs more only pays for the retry once.
		const int needed = (numRayRigidPairs + numRays - 1) / numRays;
		const int grown = needed + needed / 2 + 1;
		if (attempt >= kMaxRaycastGrowAttempts || grown <= m_data->m_rayRigidPairsPerRay)
		{
			b4_Error("Error running out of rayRigid pairs: numRayRigidPairs = %d, capacity = %d.\n",
					numRayRigidPairs, (int)m_data->m_gpuRayRigidPairs->size());
			numRayRigidPairs = (int)m_data->m_gpuRayRigidPairs->size();
			m_data->m_gpuNumRayRigidPairs->copyFromHostPointer(&numRayRigidPairs, 1);
			break;
		}
		m_data->m_rayRigidPairsPerRay = grown;
		m_data->m_gpuRayRigidPairs->resize(numRays * m_data->m_rayRigidPairsPerRay);
	}

	m_data->m_gpuRayRigidPairs->resize(numRayRigidPairs);  //Radix sort needs size() to be correct

	//Sort ray-rigid pairs by ray index
	if (numRayRigidPairs)
	{
		B4_PROFILE("sort ray-rigid pairs");
		m_data->m_radixSorter->execute(*reinterpret_cast<b4_CudaArray<b4_SortData>*>(m_data->m_gpuRayRigidPairs));
	}

	//detect start,count of each ray pair
	{
		B4_PROFILE("detect ray-rigid pair index ranges");

		{
			B4_PROFILE("reset ray-rigid pair index ranges");
			//atomic_min is used to find the first index
			m_data->m_fill->execute(*m_data->m_firstRayRigidPairIndexPerRay, numRayRigidPairs, numRays);
			m_data->m_fill->execute(*m_data->m_numRayRigidPairsPerRay, 0, numRays);
		}

		if (numRayRigidPairs)
		{
			b4_cuda::findRayRigidPairIndexRanges(b4_RaycastBlocks(numRayRigidPairs), B4_RAYCAST_WG_SIZE,
												m_data->m_gpuRayRigidPairs->getDeviceBuffer(),
												m_data->m_firstRayRigidPairIndexPerRay->getDeviceBuffer(),
												m_data->m_numRayRigidPairsPerRay->getDeviceBuffer(), numRayRigidPairs,
												m_data->m_stream);
		}
	}

	{
		B4_PROFILE("ray-rigid intersection");

		b4_cuda::rayCastPairsKernel(b4_RaycastBlocks(numRays), B4_RAYCAST_WG_SIZE, queries,
									m_data->m_firstRayRigidPairIndexPerRay->getDeviceBuffer(),
									m_data->m_numRayRigidPairsPerRay->getDeviceBuffer(),
									m_data->m_gpuRayRigidPairs->getDeviceBuffer(), world, m_data->m_stream);
	}
}

void b4_GpuRaycastCUDA::castRays(const b4_AlignedObjectArray<b4_RayInfo>& rays, b4_AlignedObjectArray<b4_RayHit>& hitResults,
								int numBodies, const b4_RigidBodyData* bodies, int numCollidables,
								const b4_Collidable* collidables,
								const b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
								b4_GpuBroadphaseInterfaceCUDA* broadphase)
{
	(void)numBodies;
	(void)bodies;
	(void)numCollidables;
	(void)collidables;
	castRays(rays, hitResults, narrowphaseData, broadphase, b4_RayCastOptions(), b4_RayCastBodyFilter());
}

void b4_GpuRaycastCUDA::castRays(const b4_AlignedObjectArray<b4_RayInfo>& rays, b4_AlignedObjectArray<b4_RayHit>& hitResults,
								const b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
								b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastOptions& options,
								const b4_RayCastBodyFilter& bodyFilter)
{
	const int numRays = hitResults.size();
	{
		B4_PROFILE("raycast copyFromHost");
		//	copyToHost(hitResults) at the end of castRays synchronizes m_stream before returning, so
		//	host inputs stay alive without 2-3 extra blocking stream syncs on every raycast.
		m_data->m_gpuRays->copyFromHost(rays, false);
		m_data->m_gpuHitResults->copyFromHost(hitResults, false);
	}
	const b4_QueryFilter* filtersGpu = nullptr;
	if (options.m_filters && numRays > 0)
	{
		m_data->m_gpuFilters->resize(numRays, false);
		m_data->m_gpuFilters->copyFromHostPointer(options.m_filters, numRays, 0, false);
		filtersGpu = m_data->m_gpuFilters->getDeviceBuffer();
	}

	castRaysInternal(*m_data->m_gpuRays, *m_data->m_gpuHitResults, numRays, narrowphaseData, broadphase, options,
					 filtersGpu, bodyFilter);

	{
		B4_PROFILE("raycast copyToHost");
		m_data->m_gpuHitResults->copyToHost(hitResults);
	}
}

///	Same cast, but the rays and the hit results already live on the device and stay
///	there. A 640x480 depth image is ~10 MB of rays up and ~15 MB of hits back; this
///	moves neither.
void b4_GpuRaycastCUDA::castRaysDevice(b4_RayInfo* raysGpu, b4_RayHit* hitResultsGpu, int numRays,
									  const b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
									  b4_GpuBroadphaseInterfaceCUDA* broadphase)
{
	castRaysDevice(raysGpu, hitResultsGpu, numRays, narrowphaseData, broadphase, b4_RayCastOptions(),
				   b4_RayCastBodyFilter());
}

void b4_GpuRaycastCUDA::castRaysDevice(b4_RayInfo* raysGpu, b4_RayHit* hitResultsGpu, int numRays,
									  const b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
									  b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastOptions& options,
									  const b4_RayCastBodyFilter& bodyFilter)
{
	if (numRays <= 0 || !raysGpu || !hitResultsGpu)
		return;

	//	Wrappers, not owners - setFromDeviceBuffer takes no ownership, so the
	//	caller's allocations are left alone.
	b4_CudaArray<b4_RayInfo> rays(m_data->m_stream);
	rays.setFromDeviceBuffer(raysGpu, numRays);
	b4_CudaArray<b4_RayHit> hits(m_data->m_stream);
	hits.setFromDeviceBuffer(hitResultsGpu, numRays);

	castRaysInternal(rays, hits, numRays, narrowphaseData, broadphase, options, options.m_filters, bodyFilter);
}

void b4_GpuRaycastCUDA::invalidateBvh()
{
	m_data->m_bvhValid = false;
}
