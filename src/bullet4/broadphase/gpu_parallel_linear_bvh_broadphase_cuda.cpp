// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/b4_GpuParallelLinearBvhBroadphase.cpp.
See the header.
*/
#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"

#include "bullet4/broadphase/gpu_active_bodies_cuda.h"
#include "bullet4/parallel/kernels/copy_kernels_cuda.h"
#include "bullet4/common/logging.h"

b4_GpuParallelLinearBvhBroadphaseCUDA::b4_GpuParallelLinearBvhBroadphaseCUDA(cudaStream_t stream)
	: m_stream(stream),
	  m_plbvh(stream),
	  m_overlappingPairs(stream),
	  m_allAabbsGPU(stream),
	  m_smallAabbsMappingGPU(stream),
	  m_largeAabbsMappingGPU(stream)
{
}

void b4_GpuParallelLinearBvhBroadphaseCUDA::createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
													   int collisionFilterGroup, int collisionFilterMask)
{
	b4_SapAabbCUDA aabb;
	for (int i = 0; i < 4; i++)
	{
		aabb.m_min[i] = aabbMin[i];
		aabb.m_max[i] = aabbMax[i];
	}
	aabb.m_minIndices[3] = userPtr;
	aabb.m_signedMaxIndices[3] = m_allAabbsCPU.size();
	m_smallAabbsMappingCPU.push_back(m_allAabbsCPU.size());
	m_allAabbsCPU.push_back(aabb);
}

void b4_GpuParallelLinearBvhBroadphaseCUDA::createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax,
															int userPtr, int collisionFilterGroup,
															int collisionFilterMask)
{
	b4_SapAabbCUDA aabb;
	for (int i = 0; i < 4; i++)
	{
		aabb.m_min[i] = aabbMin[i];
		aabb.m_max[i] = aabbMax[i];
	}
	aabb.m_minIndices[3] = userPtr;
	aabb.m_signedMaxIndices[3] = m_allAabbsCPU.size();
	m_largeAabbsMappingCPU.push_back(m_allAabbsCPU.size());
	m_allAabbsCPU.push_back(aabb);
}

void b4_GpuParallelLinearBvhBroadphaseCUDA::calculateOverlappingPairs(int maxPairs)
{
	if (m_active && m_active->ready())
	{
		//	The listed bodies' BVH, of them only, with itself; then the listed dynamic bodies
		//	with the static BVH: no pair of two static bodies, but of two listed ones (frozen in
		//	this step, or parked). The lists' counts stay on the device; so does the pair count
		//	with device-only pairs.
		m_plbvh.buildCounted(m_allAabbsGPU, m_active->smallList(), m_active->numSmallGpu(), m_active->maxSmall(),
							 m_active->largeList(), m_active->numLargeGpu(), m_active->maxLarge());
		m_overlappingPairs.resize(m_deviceOnlyPairs && m_pairCapacity > 0 ? b4_Min(maxPairs, m_pairCapacity) : maxPairs);
		const int capacity = (int)m_overlappingPairs.size();
		m_plbvh.countOverlappingPairs(m_overlappingPairs);
		m_active->appendStaticPairs(*this, m_overlappingPairs.getDeviceBuffer(), capacity, m_plbvh.getNumPairsGpu(),
									m_pairFilter);
		if (m_deviceOnlyPairs)
		{
			b4_cuda::ClampCount(m_plbvh.getNumPairsGpu(), capacity, m_plbvh.getNumPairsGpu(), m_stream, true);
			return;
		}
		int numPairs = m_plbvh.readNumPairs();
		if (numPairs > capacity)
		{
			b4_Error("Error running out of pairs: numPairs = %d, maxPairs = %d.\n", numPairs, capacity);
			numPairs = capacity;
			b4_cuda::ClampCount(m_plbvh.getNumPairsGpu(), capacity, m_plbvh.getNumPairsGpu(), m_stream);
		}
		m_overlappingPairs.resize(numPairs);
		return;
	}
	//	Rebuild the BVH from this step's AABBs, then query it with every AABB.
	m_plbvh.build(m_allAabbsGPU, m_smallAabbsMappingGPU, m_largeAabbsMappingGPU, m_deviceOnlyPairs);
	m_overlappingPairs.resize(m_deviceOnlyPairs && m_pairCapacity > 0 ? b4_Min(maxPairs, m_pairCapacity) : maxPairs);
	m_plbvh.calculateOverlappingPairs(m_overlappingPairs, m_deviceOnlyPairs);
}

int b4_GpuParallelLinearBvhBroadphaseCUDA::readNumOverlap()
{
	return m_plbvh.readNumPairs();
}

void b4_GpuParallelLinearBvhBroadphaseCUDA::calculateOverlappingPairsHost(int maxPairs)
{
	b4_Assert(0);  //	no CPU version, as in the original
}

void b4_GpuParallelLinearBvhBroadphaseCUDA::writeAabbsToGpu()
{
	m_allAabbsGPU.copyFromHost(m_allAabbsCPU);
	m_smallAabbsMappingGPU.copyFromHost(m_smallAabbsMappingCPU);
	m_largeAabbsMappingGPU.copyFromHost(m_largeAabbsMappingCPU);
}
