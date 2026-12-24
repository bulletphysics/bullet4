// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/b4_GpuParallelLinearBvhBroadphase.h
(initial author Jackson Lee, 2014): the broadphase as a parallel linear BVH,
rebuilt every step and queried with every AABB.

The 1-axis SAP sweeps along one axis, so each AABB is tested against every
AABB whose interval on that axis overlaps its own. In a dense 3D pile that is
the whole cross-section around it - ~7000 tests per box in a 60^3 pile, where
it has ~26 real neighbours. The BVH query costs O(log n + neighbours) instead.
*/
#ifndef B4_GPU_PARALLEL_LINEAR_BVH_BROADPHASE_CUDA_H
#define B4_GPU_PARALLEL_LINEAR_BVH_BROADPHASE_CUDA_H

#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"
#include "bullet4/broadphase/gpu_parallel_linear_bvh_cuda.h"

class b4_GpuParallelLinearBvhBroadphaseCUDA : public b4_GpuBroadphaseInterfaceCUDA
{
	cudaStream_t m_stream;
	b4_GpuParallelLinearBvhCUDA m_plbvh;
	//	Pairs only of the bodies that can move (see b4_GpuActiveBodiesCUDA), or 0: of all.
	class b4_GpuActiveBodiesCUDA* m_active = nullptr;

	b4_CudaArray<b4_cuInt4> m_overlappingPairs;
	bool m_deviceOnlyPairs = false;
	int m_pairCapacity = 0;

	b4_CudaArray<b4_SapAabbCUDA> m_allAabbsGPU;
	b4_AlignedObjectArray<b4_SapAabbCUDA> m_allAabbsCPU;

	b4_CudaArray<int> m_smallAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_smallAabbsMappingCPU;

	b4_CudaArray<int> m_largeAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_largeAabbsMappingCPU;
	b4_cuda::SapPairFilter m_pairFilter;

public:
	explicit b4_GpuParallelLinearBvhBroadphaseCUDA(cudaStream_t stream = 0);
	virtual ~b4_GpuParallelLinearBvhBroadphaseCUDA() {}
	b4_GpuBroadphaseKind getBroadphaseKind() const override { return B4_BROADPHASE_LBVH; }

	static b4_GpuBroadphaseInterfaceCUDA* CreateFunc(cudaStream_t s) { return new b4_GpuParallelLinearBvhBroadphaseCUDA(s); }

	virtual void createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr, int collisionFilterGroup,
							 int collisionFilterMask);
	virtual void createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
								  int collisionFilterGroup, int collisionFilterMask);

	virtual void calculateOverlappingPairs(int maxPairs);
	///	Pairs only of the bodies b4_GpuActiveBodiesCUDA lists (its update() run first), with
	///	m_plbvh their BVH (built with their counts on the device), or 0: of all bodies.
	void setActiveBodies(class b4_GpuActiveBodiesCUDA* active) { m_active = active; }
	class b4_GpuActiveBodiesCUDA* getActiveBodies() const { return m_active; }
	void setPairFilter(b4_cuda::SapPairFilter filter)
	{
		m_pairFilter = filter;
		m_plbvh.setPairFilter(filter);
	}
	virtual void calculateOverlappingPairsHost(int maxPairs);

	virtual void writeAabbsToGpu();

	virtual b4_SapAabbCUDA* getAabbBufferWS() { return m_allAabbsGPU.getDeviceBuffer(); }
	virtual int getNumOverlap() { return (int)m_overlappingPairs.size(); }
	virtual const int* getNumOverlapGpu() const { return m_plbvh.getNumPairsGpu(); }
	bool setDeviceOnlyPairs(bool enabled, int capacity = 0) override
	{
		m_deviceOnlyPairs = enabled;
		m_pairCapacity = capacity;
		return true;
	}
	int readNumOverlap() override;
	virtual b4_cuInt4* getOverlappingPairBuffer() { return m_overlappingPairs.getDeviceBuffer(); }

	virtual b4_CudaArray<b4_cuInt4>& getOverlappingPairsGPU() { return m_overlappingPairs; }
	virtual b4_CudaArray<int>& getSmallAabbIndicesGPU() { return m_smallAabbsMappingGPU; }
	virtual b4_CudaArray<int>& getLargeAabbIndicesGPU() { return m_largeAabbsMappingGPU; }

	virtual b4_CudaArray<b4_SapAabbCUDA>& getAllAabbsGPU() { return m_allAabbsGPU; }
	virtual b4_AlignedObjectArray<b4_SapAabbCUDA>& getAllAabbsCPU() { return m_allAabbsCPU; }
};

#endif  //B4_GPU_PARALLEL_LINEAR_BVH_BROADPHASE_CUDA_H
