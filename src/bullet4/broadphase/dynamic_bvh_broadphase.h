// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Two-Tree Dynamic AABB BVH Broadphase (CPU backend, B4_CPU).

Maintains two b4_DynamicAabbTree trees (credit: Bullet 3's btDbvtBroadphase):
  - Dynamic tree for small / moving proxies (createProxy)
  - Static tree for large / static proxies (createLargeProxy), never rebuilt unless changed

Runs zero-copy directly on host memory with static-frame pair caching, linear DFS refit,
deterministic parallel partial rebuild, and parallel O(N) cross-subtree pair finding.
*/
#ifndef B4_DYNAMIC_BVH_BROADPHASE_H
#define B4_DYNAMIC_BVH_BROADPHASE_H

#ifdef B4_CPU

#include "bullet4/broadphase/dynamic_aabb_tree.h"
#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"

class b4_DynamicBvhBroadphase : public b4_GpuBroadphaseInterfaceCUDA
{
public:
	explicit b4_DynamicBvhBroadphase(cudaStream_t stream = 0);
	~b4_DynamicBvhBroadphase() override = default;

	b4_GpuBroadphaseKind getBroadphaseKind() const override { return B4_BROADPHASE_DBVH; }
	static b4_GpuBroadphaseInterfaceCUDA* CreateFunc(cudaStream_t s) { return new b4_DynamicBvhBroadphase(s); }

	void createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr, int collisionFilterGroup,
					 int collisionFilterMask) override;
	void createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr, int collisionFilterGroup,
						  int collisionFilterMask) override;

	void calculateOverlappingPairs(int maxPairs) override;
	void calculateOverlappingPairsHost(int maxPairs) override { calculateOverlappingPairs(maxPairs); }

	void writeAabbsToGpu() override;

	b4_SapAabbCUDA* getAabbBufferWS() override { return m_allAabbsGPU.getDeviceBuffer(); }
	int getNumOverlap() override { return m_numOverlap; }
	const int* getNumOverlapGpu() const override { return m_numPairsGpu.getDeviceBuffer(); }
	bool setDeviceOnlyPairs(bool enabled, int capacity = 0) override
	{
		m_deviceOnlyPairs = enabled;
		m_devicePairCapacity = capacity;
		return true;
	}
	int readNumOverlap() override { return m_numOverlap; }
	unsigned getProxyVersion() const override { return m_proxyVersion; }
	b4_cuInt4* getOverlappingPairBuffer() override { return m_overlappingPairs.getDeviceBuffer(); }

	b4_CudaArray<b4_cuInt4>& getOverlappingPairsGPU() override { return m_overlappingPairs; }
	b4_CudaArray<int>& getSmallAabbIndicesGPU() override { return m_smallAabbsMappingGPU; }
	b4_CudaArray<int>& getLargeAabbIndicesGPU() override { return m_largeAabbsMappingGPU; }
	b4_CudaArray<b4_SapAabbCUDA>& getAllAabbsGPU() override { return m_allAabbsGPU; }
	b4_AlignedObjectArray<b4_SapAabbCUDA>& getAllAabbsCPU() override { return m_allAabbsCPU; }

	/// Optional world/mask filter (same struct as b4_GpuSapBroadphaseCUDA).
	void setPairFilter(b4_cuda::SapPairFilter filter);

	/// Direct access to the dynamic and static trees (for raycasts, AABB queries, or validation).
	const b4_DynamicAabbTree& dynamicTree() const { return m_dynamicTree; }
	const b4_DynamicAabbTree& staticTree() const { return m_staticTree; }

private:
	b4_DynamicAabbTree m_dynamicTree;
	b4_DynamicAabbTree m_staticTree;

	b4_CudaArray<b4_SapAabbCUDA> m_allAabbsGPU;
	b4_AlignedObjectArray<b4_SapAabbCUDA> m_allAabbsCPU;

	b4_CudaArray<int> m_smallAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_smallAabbsMappingCPU;
	b4_Array<int> m_smallProxyIds;

	b4_CudaArray<int> m_largeAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_largeAabbsMappingCPU;
	b4_Array<int> m_largeProxyIds;

	b4_CudaArray<b4_cuInt4> m_overlappingPairs;
	b4_Array<b4_cuInt4> m_cachedPairs;
	b4_CudaArray<int> m_numPairsGpu;
	b4_cuda::SapPairFilter m_pairFilter;

	int m_numOverlap = 0;
	int m_cachedMaxPairs = 0;
	unsigned m_proxyVersion = 0;
	bool m_cacheValid = false;
	bool m_deviceOnlyPairs = false;
	int m_devicePairCapacity = 0;
};

#endif  // B4_CPU

#endif  // B4_DYNAMIC_BVH_BROADPHASE_H
