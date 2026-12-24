// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Two-Tree Dynamic AABB BVH Broadphase implementation (B4_CPU only).
See dynamic_bvh_broadphase.h.
*/
#ifdef B4_CPU

#include "bullet4/broadphase/dynamic_bvh_broadphase.h"

#include "bullet4/common/logging.h"

#include <algorithm>
#include <cstring>

b4_DynamicBvhBroadphase::b4_DynamicBvhBroadphase(cudaStream_t stream)
	: m_allAabbsGPU(stream),
	  m_smallAabbsMappingGPU(stream),
	  m_largeAabbsMappingGPU(stream),
	  m_overlappingPairs(stream),
	  m_numPairsGpu(stream)
{
	m_numPairsGpu.resizeAndZeroAsync(1);
}

void b4_DynamicBvhBroadphase::createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
										  int /*collisionFilterGroup*/, int /*collisionFilterMask*/)
{
	++m_proxyVersion;
	m_cacheValid = false;
	b4_SapAabbCUDA aabb;
	for (int i = 0; i < 4; ++i)
	{
		aabb.m_min[i] = aabbMin[i];
		aabb.m_max[i] = aabbMax[i];
	}
	aabb.m_minIndices[3] = userPtr;
	aabb.m_signedMaxIndices[3] = m_allAabbsCPU.size();
	m_smallAabbsMappingCPU.push_back(m_allAabbsCPU.size());
	m_allAabbsCPU.push_back(aabb);
	m_smallProxyIds.push_back(m_dynamicTree.createProxy(aabb.m_min, aabb.m_max, userPtr));
}

void b4_DynamicBvhBroadphase::createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
											   int /*collisionFilterGroup*/, int /*collisionFilterMask*/)
{
	++m_proxyVersion;
	m_cacheValid = false;
	b4_SapAabbCUDA aabb;
	for (int i = 0; i < 4; ++i)
	{
		aabb.m_min[i] = aabbMin[i];
		aabb.m_max[i] = aabbMax[i];
	}
	aabb.m_minIndices[3] = userPtr;
	aabb.m_signedMaxIndices[3] = m_allAabbsCPU.size();
	m_largeAabbsMappingCPU.push_back(m_allAabbsCPU.size());
	m_allAabbsCPU.push_back(aabb);
	m_largeProxyIds.push_back(m_staticTree.createProxy(aabb.m_min, aabb.m_max, userPtr));
}

void b4_DynamicBvhBroadphase::writeAabbsToGpu()
{
	m_smallAabbsMappingGPU.copyFromHost(m_smallAabbsMappingCPU);
	m_largeAabbsMappingGPU.copyFromHost(m_largeAabbsMappingCPU);
	m_allAabbsGPU.copyFromHost(m_allAabbsCPU);
	m_cacheValid = false;
}

void b4_DynamicBvhBroadphase::setPairFilter(b4_cuda::SapPairFilter filter)
{
	m_pairFilter = filter;
	m_cacheValid = false;
}

void b4_DynamicBvhBroadphase::calculateOverlappingPairs(int maxPairs)
{
	B4_PROFILE("Dynamic BVH calculateOverlappingPairs");
	const int pairRoom =
		(m_deviceOnlyPairs && m_devicePairCapacity > 0) ? std::min(maxPairs, m_devicePairCapacity) : maxPairs;

	const b4_SapAabbCUDA* aabbs = m_allAabbsGPU.getDeviceBuffer();
	const int numSmall = m_smallAabbsMappingCPU.size();
	const int numLarge = m_largeAabbsMappingCPU.size();
	int changedDyn = 0;
	int changedStatic = 0;
	if (aabbs)
	{
		if (numSmall > 0)
			changedDyn =
				m_dynamicTree.updateFromAabbs(aabbs, &m_smallAabbsMappingCPU[0], m_smallProxyIds.data(), numSmall);
		if (numLarge > 0)
			changedStatic =
				m_staticTree.updateFromAabbs(aabbs, &m_largeAabbsMappingCPU[0], m_largeProxyIds.data(), numLarge);
	}

	// Fast path: if zero AABBs changed since the previous step and trees are already built,
	// restore pristine pairs from m_cachedPairs (downstream filterPairs / narrowphase mutate
	// m_overlappingPairs in place).
	if (m_cacheValid && changedDyn == 0 && changedStatic == 0 && m_cachedMaxPairs == pairRoom &&
		m_dynamicTree.isDfsOrdered() && m_staticTree.isDfsOrdered())
	{
		const int cachedCount = int(m_cachedPairs.size());
		if (int(m_overlappingPairs.capacity()) < cachedCount) m_overlappingPairs.reserve(size_t(cachedCount), false);
		m_overlappingPairs.resize(size_t(cachedCount));
		if (cachedCount > 0)
			std::memcpy(m_overlappingPairs.getDeviceBuffer(), m_cachedPairs.data(),
						size_t(cachedCount) * sizeof(b4_cuInt4));
		m_numOverlap = cachedCount;
		if (m_numPairsGpu.size() != 1) m_numPairsGpu.resize(1);
		*m_numPairsGpu.getDeviceBuffer() = cachedCount;
		return;
	}

	// First call (or after createProxy/destroyProxy): establish optimal DFS layout before querying.
	if (!m_dynamicTree.isDfsOrdered()) m_dynamicTree.rebuild(true);
	if (!m_staticTree.isDfsOrdered()) m_staticTree.rebuild(true);

	// Linear backwards refit on whichever tree(s) had moved leaves.
	if (m_dynamicTree.hasMoved()) m_dynamicTree.refit();
	if (m_staticTree.hasMoved()) m_staticTree.refit();

	if (int(m_overlappingPairs.capacity()) < pairRoom) m_overlappingPairs.reserve(size_t(pairRoom), false);
	m_overlappingPairs.resize(size_t(pairRoom));
	b4_cuInt4* outBuf = m_overlappingPairs.getDeviceBuffer();

	int totalPairs = 0;
	if (numSmall > 1)
		totalPairs += m_dynamicTree.findSelfPairs(outBuf, pairRoom, /*movedOnly=*/false, m_pairFilter);
	if (numSmall > 0 && numLarge > 0)
	{
		const int rem = (totalPairs < pairRoom) ? (pairRoom - totalPairs) : 0;
		totalPairs += b4_DynamicAabbTree::findCrossPairs(m_dynamicTree, m_staticTree, outBuf + totalPairs, rem,
														 /*movedOnly=*/false, m_pairFilter);
	}

	// Partial rebuild only when refit expanded internal node surface area past the SAH threshold;
	// otherwise clear MOVED bits in O(N) linear scan (~2 us) and keep the already-optimal tree.
	if (m_dynamicTree.hasMoved())
	{
		if (m_dynamicTree.needsRebuild())
			m_dynamicTree.rebuild(false);
		else
			m_dynamicTree.clearMoved();
	}
	if (m_staticTree.hasMoved())
	{
		if (m_staticTree.needsRebuild())
			m_staticTree.rebuild(false);
		else
			m_staticTree.clearMoved();
	}

	if (totalPairs > pairRoom)
	{
		b4_Error("Error running out of pairs in DynamicBVH: numPairs = %d, maxPairs = %d.\n", totalPairs, pairRoom);
		totalPairs = pairRoom;
	}
	m_cachedPairs.resizeNoInit(size_t(totalPairs));
	if (totalPairs > 0) std::memcpy(m_cachedPairs.data(), outBuf, size_t(totalPairs) * sizeof(b4_cuInt4));

	m_numOverlap = totalPairs;
	m_cachedMaxPairs = pairRoom;
	m_cacheValid = true;

	m_overlappingPairs.resize(size_t(totalPairs));
	if (m_numPairsGpu.size() != 1) m_numPairsGpu.resize(1);
	*m_numPairsGpu.getDeviceBuffer() = totalPairs;
}

#endif  // B4_CPU
