// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/b4_GpuBroadphaseInterface.h

The OpenCL interface hands out cl_mem handles; here the equivalent accessors
return device pointers and b4_CudaArray references.
*/
#ifndef B4_GPU_BROADPHASE_INTERFACE_CUDA_H
#define B4_GPU_BROADPHASE_INTERFACE_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/common/vector3.h"
#include "bullet4/broadphase/sap_aabb_cuda.h"
#include "bullet4/shared/cuda_math.h"

enum b4_GpuBroadphaseKind
{
	B4_BROADPHASE_OTHER = 0,
	B4_BROADPHASE_SAP = 1,
	B4_BROADPHASE_LBVH = 2,
	B4_BROADPHASE_ROBOT = 3,
	B4_BROADPHASE_DBVH = 4,
};

class b4_GpuBroadphaseInterfaceCUDA
{
public:
	virtual ~b4_GpuBroadphaseInterfaceCUDA() {}
	virtual b4_GpuBroadphaseKind getBroadphaseKind() const { return B4_BROADPHASE_OTHER; }

	virtual void createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
							 int collisionFilterGroup, int collisionFilterMask) = 0;
	virtual void createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
								  int collisionFilterGroup, int collisionFilterMask) = 0;

	virtual void calculateOverlappingPairs(int maxPairs) = 0;
	virtual void calculateOverlappingPairsHost(int maxPairs) = 0;

	//call writeAabbsToGpu after done making all changes (createProxy etc)
	virtual void writeAabbsToGpu() = 0;

	virtual b4_SapAabbCUDA* getAabbBufferWS() = 0;
	virtual int getNumOverlap() = 0;

	///	The pair count as it lives on the device, or 0 if the implementation does
	///	not keep one there. Lets a consumer size its launch grids from a reserved
	///	capacity and leave the exact count to the kernels; see
	///	b4_CudaGraphRegionCUDA.
	virtual const int* getNumOverlapGpu() const { return 0; }
	///	Exact pair counts (the default), or, where an implementation supports it, a
	///	capacity that follows earlier steps' counts: getNumOverlap() is then the
	///	capacity, the count only on the device (getNumOverlapGpu()), and pairs
	///	beyond the capacity are dropped for a step.
	virtual void setExactCounts(bool exact) { (void)exact; }
	///	Where the pairs' capacity follows earlier steps' counts: room for at least this many from the start.
	virtual void reservePairs(int pairs) { (void)pairs; }
	// Keep counts on the device within a configured capacity (0: use maxPairs).
	// Returns false when this backend cannot provide that guarantee.
	virtual bool setDeviceOnlyPairs(bool enabled, int capacity = 0) { return !enabled; }
	///	The count of the last calculateOverlappingPairs (read back, waiting for the
	///	stream, if it is only on the device).
	virtual int readNumOverlap() { return getNumOverlap(); }
	///	Pairs that had no room so far (with capacities; dropped for a step). Waits
	///	for the stream.
	virtual long long getDroppedPairs() { return 0; }
	///	Non-blocking poll of any async pair-count readbacks (for step-graph replay).
	virtual void pollCounts() {}
	virtual int getCurrentPairCapacity(int maxPairs) const { return maxPairs; }
	virtual unsigned getProxyVersion() const { return 0; }
	virtual b4_cuInt4* getOverlappingPairBuffer() = 0;

	virtual b4_CudaArray<b4_cuInt4>& getOverlappingPairsGPU() = 0;
	virtual b4_CudaArray<int>& getSmallAabbIndicesGPU() = 0;
	virtual b4_CudaArray<int>& getLargeAabbIndicesGPU() = 0;

	virtual b4_CudaArray<b4_SapAabbCUDA>& getAllAabbsGPU() = 0;
	virtual b4_AlignedObjectArray<b4_SapAabbCUDA>& getAllAabbsCPU() = 0;
};

#endif  //B4_GPU_BROADPHASE_INTERFACE_CUDA_H
