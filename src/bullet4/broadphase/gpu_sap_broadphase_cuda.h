// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/b4_GpuSapBroadphase.h
Originally written by Erwin Coumans.

The incremental 3-axis SAP host path of the original is not carried over: it is
guarded off in the OpenCL version too (b4_GpuRigidBodyPipeline never calls it),
and it is pure host code that would be identical here.
*/
#ifndef B4_GPU_SAP_BROADPHASE_CUDA_H
#define B4_GPU_SAP_BROADPHASE_CUDA_H

#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"
#include "bullet4/broadphase/kernels/sap_kernels_cuda.h"
#include "bullet4/parallel/sort_data.h"
#include "bullet4/common/span.h"
#include "bullet4/parallel/async_counts_cuda.h"

class b4_GpuSapBroadphaseCUDA : public b4_GpuBroadphaseInterfaceCUDA
{
	cudaStream_t m_stream;

	class b4_RadixSort32CUDA* m_sorter;

public:
	b4_GpuBroadphaseKind getBroadphaseKind() const override { return B4_BROADPHASE_SAP; }
	b4_CudaArray<int> m_pairCount;

	///	The sweep axis, kept on the device. Choosing it used to synchronise and read
	///	two prefix-scan totals back every step, which drained the pipeline and was
	///	the single largest item of host time in a step.
	b4_CudaArray<int> m_bestAxisGpu;
	///	Second destination for the variance scan, so both totals survive until the
	///	axis kernel reads them.
	///	Per-block partial sums for the variance reduction; the second pass folds
	///	them into element 0.
	b4_CudaArray<b4_Vector3> m_variancePartials;
	b4_CudaArray<b4_Vector3> m_variancePartials2;
	///	Body count the variance buffers were last sized and zero-padded for, so that
	///	work happens when it changes rather than every step.
	int m_varianceSizedFor;

	b4_CudaArray<b4_SapAabbCUDA> m_allAabbsGPU;
	b4_AlignedObjectArray<b4_SapAabbCUDA> m_allAabbsCPU;

	virtual b4_CudaArray<b4_SapAabbCUDA>& getAllAabbsGPU() { return m_allAabbsGPU; }
	virtual b4_AlignedObjectArray<b4_SapAabbCUDA>& getAllAabbsCPU() { return m_allAabbsCPU; }

	b4_CudaArray<b4_Vector3> m_sum;
	b4_CudaArray<b4_Vector3> m_sum2;

	b4_CudaArray<int> m_smallAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_smallAabbsMappingCPU;

	b4_CudaArray<int> m_largeAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_largeAabbsMappingCPU;

	b4_CudaArray<b4_cuInt4> m_overlappingPairs;

	//temporary gpu work memory
	b4_CudaArray<b4_SortData> m_gpuSmallSortData;
	b4_CudaArray<b4_SapAabbCUDA> m_gpuSmallSortedAabbs;
	// Maximum small-AABB width on the sweep axis, encoded as positive float bits.
	// Bounds the binary search for large/small pairs without a host readback.
	b4_CudaArray<unsigned int> m_smallMaxExtentGpu;

	enum b4_GpuSapKernelType
	{
		B4_GPU_SAP_KERNEL_BRUTE_FORCE_CPU = 1,
		B4_GPU_SAP_KERNEL_BRUTE_FORCE_GPU,
		B4_GPU_SAP_KERNEL_ORIGINAL,
		B4_GPU_SAP_KERNEL_BARRIER,
		B4_GPU_SAP_KERNEL_LOCAL_SHARED_MEMORY
	};

	//	The default pair search: a block sweeps a tile of the sorted AABBs in shared memory - on the CPU backend, each
	//	thread its own sweep (ORIGINAL), as a block's threads there take turns and every barrier costs a switch.
#ifdef B4_CPU
	static const b4_GpuSapKernelType kDefaultKernelType = B4_GPU_SAP_KERNEL_ORIGINAL;
#else
	static const b4_GpuSapKernelType kDefaultKernelType = B4_GPU_SAP_KERNEL_LOCAL_SHARED_MEMORY;
#endif

	explicit b4_GpuSapBroadphaseCUDA(cudaStream_t stream = 0, b4_GpuSapKernelType kernelType = kDefaultKernelType);
	virtual ~b4_GpuSapBroadphaseCUDA();

	static b4_GpuBroadphaseInterfaceCUDA* CreateFuncBruteForceGpu(cudaStream_t s)
	{
		return new b4_GpuSapBroadphaseCUDA(s, B4_GPU_SAP_KERNEL_BRUTE_FORCE_GPU);
	}
	static b4_GpuBroadphaseInterfaceCUDA* CreateFuncOriginal(cudaStream_t s)
	{
		return new b4_GpuSapBroadphaseCUDA(s, B4_GPU_SAP_KERNEL_ORIGINAL);
	}
	static b4_GpuBroadphaseInterfaceCUDA* CreateFuncBarrier(cudaStream_t s)
	{
		return new b4_GpuSapBroadphaseCUDA(s, B4_GPU_SAP_KERNEL_BARRIER);
	}
	static b4_GpuBroadphaseInterfaceCUDA* CreateFuncLocalMemory(cudaStream_t s)
	{
		return new b4_GpuSapBroadphaseCUDA(s, B4_GPU_SAP_KERNEL_LOCAL_SHARED_MEMORY);
	}

	virtual void calculateOverlappingPairs(int maxPairs);
	virtual void calculateOverlappingPairsHost(int maxPairs);

	void reset();

	virtual void createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
							 int collisionFilterGroup, int collisionFilterMask);
	virtual void createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
								  int collisionFilterGroup, int collisionFilterMask);

	//call writeAabbsToGpu after done making all changes (createProxy etc)
	virtual void writeAabbsToGpu();

	virtual b4_SapAabbCUDA* getAabbBufferWS();
	virtual int getNumOverlap();

	///	The pair count as it lives on the device. Kernels that consume the pair
	///	buffer take this so their launch grids can be sized from a reserved
	///	capacity instead of the exact count, which is what lets those launches stay
	///	fixed across steps - see b4_CudaGraphRegionCUDA.
	virtual const int* getNumOverlapGpu() const { return m_numPairs.getDeviceBuffer(); }
	virtual void setExactCounts(bool exact) { m_exactCounts = exact; }
	void reservePairs(int pairs) override { m_pairHighWater = std::max(m_pairHighWater, (pairs + 1) / 2); }
	bool setDeviceOnlyPairs(bool enabled, int capacity = 0) override
	{
		if (enabled && m_kernelType == B4_GPU_SAP_KERNEL_BRUTE_FORCE_CPU) return false;
		m_deviceOnlyPairs = enabled;
		m_devicePairCapacity = capacity;
		return true;
	}
	virtual int readNumOverlap();
	virtual long long getDroppedPairs();
	void pollCounts() override { pollPairCount(); }
	int getCurrentPairCapacity(int maxPairs) const override { return pairCapacity(maxPairs); }
	virtual b4_cuInt4* getOverlappingPairBuffer();

	virtual b4_CudaArray<b4_cuInt4>& getOverlappingPairsGPU();
	virtual b4_CudaArray<int>& getSmallAabbIndicesGPU();
	virtual b4_CudaArray<int>& getLargeAabbIndicesGPU();

	/// Borrow the pipeline's current device tables for the sweep and the candidate list.
	void setPairFilter(b4_cuda::SapPairFilter filter) { m_pairFilter = filter; }

	///	The pair-list mode, as MuJoCo Warp's NXN broadphase: only these pairs of proxies, given by their
	///	userPtr (the body), are tested, each AABB against the other, instead of the sweep and its sort. For
	///	scenes whose possible pairs are known, such as robots in pair-filter worlds of their own
	///	(b4_GpuArticulationsCUDA::robotPairCandidates). Pairs of bodies without a proxy are left out; an
	///	empty list turns the mode off.
	void setCandidatePairs(b4_Span<const b4_cuInt2> bodyPairs);
	int getNumCandidatePairs() const { return m_numCandidates; }
	///	Changes whenever a proxy is created or the proxies are reset, so a pair list can be remade.
	unsigned getProxyVersion() const { return m_proxyVersion; }

private:
	b4_GpuSapKernelType m_kernelType;
	b4_cuda::SapPairFilter m_pairFilter;
	b4_CudaArray<b4_cuInt2> m_candidates;  // indices into the AABBs, the pairs of two small ones first
	b4_CudaArray<int> m_smallIndexOf;       // per AABB, its place in the small AABBs or -1
	int m_numCandidates = 0;
	int m_numSmallCandidates = 0;
	unsigned m_proxyVersion = 0;
	void calculateCandidatePairs(int maxPairs);
	///	The sweep axis on the device (m_bestAxisGpu), from the small AABBs' variance; 0 without any.
	const int* computeBestAxis();

	///	m_pairCount clamped to the last calculateOverlappingPairs' pairs (the count,
	///	or a capacity).
	b4_CudaArray<int> m_numPairs;
	struct PairCounts
	{
		int count;     // before clamping
		int capacity;  // the step's
	};
	b4_AsyncCountsCUDA<PairCounts> m_pairCounts;  // read back without waiting
	b4_FirstCountCUDA m_firstPairCount;
	bool m_exactCounts = true;
	bool m_deviceOnlyPairs = false;
	int m_devicePairCapacity = 0;
	bool m_countExact = true;  // of the last calculateOverlappingPairs
	int m_pairHighWater = 0;
	long long m_droppedPairs = 0;
	void pollPairCount();
	int pairCapacity(int maxPairs) const;
	///	m_numPairs = min(m_pairCount, numPairs), and numPairs the pairs.
	void setPairs(int numPairs);
};

#endif  //B4_GPU_SAP_BROADPHASE_CUDA_H
