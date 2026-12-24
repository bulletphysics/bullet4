// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/Raycast/b4_GpuRaycast.h
Originally written by Erwin Coumans.

Two methods, selected per batch (b4_RayCastOptions::m_method) or by the env var B4_RAYCAST=fused|legacy:
	* fused (the default): each ray walks the PLBVH once, nearest subtree first, and runs the exact test of each body
	  it reaches, every hit shortening the ray (Bullet 2's btDbvt ray walk on Bullet 3's GPU tree;
	  raycast/kernels/bvh_query_cuda.h). No pair buffer, sort or readback.
	* legacy: Bullet 3's OpenCL pipeline - every ray/AABB overlap into a pair buffer (its count read back, the buffer
	  grown and the pass rerun on overflow), the pairs sorted by ray, then the exact tests.
Both run the same exact test per body and the same filter, so they report the same hits.

`castRaysHost`, the brute-force host mirror the original keeps for debugging, is
not carried over: it is never called (the one call site is commented out) and it
is plain CPU code.
*/
#ifndef B4_GPU_RAYCAST_CUDA_H
#define B4_GPU_RAYCAST_CUDA_H

#include "bullet4/parallel/cuda_array.h"

#include "bullet4/collision/narrow_phase/raycast_info.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/vector3.h"

namespace b4_cuda
{
struct RayCastTrees;
}

///	What ray filters read of the bodies, on the device: their properties (collision groups, sensor/disabled flags)
///	and their environments (-1: shared). nullptr: none set.
struct b4_RayCastBodyFilter
{
	const struct b4_BodyProperties* m_props = nullptr;
	int m_numProps = 0;
	int m_propsVersion = 0;  //	changes when the properties do (the BVH's group masks are rebuilt then)
	const int* m_envs = nullptr;
	int m_numEnvs = 0;
};

class b4_GpuRaycastCUDA
{
protected:
	struct b4_GpuRaycastInternalDataCUDA* m_data;

public:
	explicit b4_GpuRaycastCUDA(cudaStream_t stream = 0);
	virtual ~b4_GpuRaycastCUDA();

	void castRays(const b4_AlignedObjectArray<b4_RayInfo>& rays, b4_AlignedObjectArray<b4_RayHit>& hitResults,
				  int numBodies, const struct b4_RigidBodyData* bodies, int numCollidables,
				  const struct b4_Collidable* collidables,
				  const struct b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
				  class b4_GpuBroadphaseInterfaceCUDA* broadphase);

	///	The same cast with the rays and hit results already on the device, so
	///	neither crosses the bus. `raysGpu` is numRays b4_RayInfo and `hitResultsGpu`
	///	numRays b4_RayHit; the caller owns both and must have initialised each hit's
	///	m_hitFraction to 1 and m_hitBody to -1, exactly as the host entry point
	///	expects.
	///
	///	Worth it once the rays are generated on the GPU anyway: a 640x480 depth
	///	image is about 10 MB of rays up and 15 MB of hits back.
	void castRaysDevice(b4_RayInfo* raysGpu, b4_RayHit* hitResultsGpu, int numRays,
						const struct b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
						class b4_GpuBroadphaseInterfaceCUDA* broadphase);

	///	castRays / castRaysDevice with options: per-ray or common filters (collision mask, environment, ignored body),
	///	any-hit rays, and the method (b4_RayCastOptions). With options.m_filters, castRays takes them in host memory
	///	(one per ray) and castRaysDevice in device memory.
	void castRays(const b4_AlignedObjectArray<b4_RayInfo>& rays, b4_AlignedObjectArray<b4_RayHit>& hitResults,
				  const struct b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
				  class b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastOptions& options,
				  const b4_RayCastBodyFilter& bodyFilter);
	void castRaysDevice(b4_RayInfo* raysGpu, b4_RayHit* hitResultsGpu, int numRays,
						const struct b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
						class b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastOptions& options,
						const b4_RayCastBodyFilter& bodyFilter);

	///	The fused walk's trees for other batched queries (shape casts, overlaps): the PLBVH over the broadphase's
	///	AABBs built if needed and packed with the bodies' groups (raycast/kernels/bvh_query_cuda.h). false: nothing to
	///	query (no AABBs). The views stay valid until the next build or invalidateBvh.
	bool prepareQueryTrees(class b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastBodyFilter& bodyFilter,
						   b4_cuda::RayCastTrees* trees);

	/// Mark cached raycast PLBVH dirty (called automatically when body AABBs change).
	void invalidateBvh();

	///	The method a cast with options.m_method uses (B4_RAYCAST_METHOD_DEFAULT: the env var B4_RAYCAST=fused|legacy,
	///	fused if unset).
	static int resolveMethod(int method);

private:
	void castRaysInternal(b4_CudaArray<b4_RayInfo>& gpuRays, b4_CudaArray<b4_RayHit>& gpuHitResults, int numRays,
						  const struct b4_GpuNarrowPhaseInternalDataCUDA* narrowphaseData,
						  class b4_GpuBroadphaseInterfaceCUDA* broadphase, const b4_RayCastOptions& options,
						  const b4_QueryFilter* filtersGpu, const b4_RayCastBodyFilter& bodyFilter);
	void ensureBvh(class b4_GpuBroadphaseInterfaceCUDA* broadphase);
};

#endif  //B4_GPU_RAYCAST_CUDA_H
