// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/kernels/sap.cl
Originally written by Erwin Coumans.
*/
#ifndef B4_SAP_KERNELS_CUDA_H
#define B4_SAP_KERNELS_CUDA_H

#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
//	This .cl file declares its own AABB struct rather than using b4_Aabb.
struct btAabbCL
{
	union
	{
		b4_cuFloat4 m_min;
		float m_minElems[4];
		int m_minIndices[4];
	};
	union
	{
		b4_cuFloat4 m_max;
		float m_maxElems[4];
		int m_maxIndices[4];
	};
};

//	computePairsKernelLocalSharedMemory stages 128 AABBs in shared memory for a
//	64-wide work group; both that kernel and computePairsKernelBarrier require
//	exactly this work-group size.
const int B4_SAP_WG_SIZE = 64;

// Optional device tables indexed by the body ID in m_minIndices[3], not the sorted proxy index.
// Mirror filterPairsKernel's world and mask tests before reserving bounded pair storage.
struct SapPairFilter
{
	const int* worlds = nullptr;
	const b4_cuInt2* masks = nullptr;
	int numBodies = 0;

	__host__ __device__ bool active() const { return worlds || masks; }
	__host__ __device__ __forceinline__ bool allows(int a, int b) const
	{
		if (!active()) return true;
		if ((unsigned)a >= (unsigned)numBodies || (unsigned)b >= (unsigned)numBodies) return false;
		if (worlds)
		{
			const int wa = worlds[a], wb = worlds[b];
			if (wa >= 0 && wb >= 0 && wa != wb) return false;
		}
		if (!masks) return true;
		const b4_cuInt2 fa = masks[a], fb = masks[b];
		return ((fa.x & fb.y) | (fb.x & fa.y)) != 0;
	}
};

void computePairsKernelTwoArrays(dim3 blocks, dim3 blockSize, const btAabbCL* unsortedAabbs,
								 const int* unsortedAabbMapping, const int* unsortedAabbMapping2, b4_cuInt4* pairsOut,
								 int* pairCount, int numUnsortedAabbs, int numUnSortedAabbs2, int axis, int maxPairs,
								 cudaStream_t stream = 0, const int* gAxis = 0, SapPairFilter filter = {});

// Many large/static proxies against the existing small-AABB sweep. Scratch is
// one unsigned int, zeroed by the caller; holds a conservative maximum width.
// All small AABBs must be sorted by their minimum on axis (or *gAxis).
//	The pair-list mode: the overlapping ones of the candidate pairs (indices into allAabbs).
//	The first numSmallPairs are of two small AABBs, oriented as the sweep orients them along gAxis.
void computePairsFromCandidates(const btAabbCL* allAabbs, const b4_cuInt2* candidates, int numCandidates,
								int numSmallPairs, const int* smallIndexOf, const int* gAxis, b4_cuInt4* pairsOut,
								int* pairCount, int maxPairs, cudaStream_t stream = 0, SapPairFilter filter = {});

void computePairsLargeSorted(const btAabbCL* allAabbs, const int* largeMapping, int numLarge,
                             const btAabbCL* sortedSmall, int numSmall, unsigned int* maxExtent,
                             b4_cuInt4* pairsOut, int* pairCount, int axis, int maxPairs,
                             cudaStream_t stream = 0, const int* gAxis = 0, SapPairFilter filter = {});

void computePairsKernelBruteForce(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut, int* pairCount,
								  int numObjects, int axis, int maxPairs, cudaStream_t stream = 0, const int* gAxis = 0,
								  SapPairFilter filter = {});

void computePairsKernelOriginal(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut, int* pairCount,
								int numObjects, int axis, int maxPairs, cudaStream_t stream = 0, const int* gAxis = 0,
								SapPairFilter filter = {});

void computePairsKernelBarrier(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut, int* pairCount,
							   int numObjects, int axis, int maxPairs, cudaStream_t stream = 0, const int* gAxis = 0,
							   SapPairFilter filter = {});

void computePairsKernelLocalSharedMemory(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut,
										 int* pairCount, int numObjects, int axis, int maxPairs,
										 cudaStream_t stream = 0, const int* gAxis = 0, SapPairFilter filter = {});

void copyAabbsKernel(int blocks, int blockSize, const btAabbCL* allAabbs, btAabbCL* destAabbs, int numObjects,
					 cudaStream_t stream = 0);

void flipFloatKernel(int blocks, int blockSize, const btAabbCL* allAabbs, const int* smallAabbMapping,
					 b4_cuInt2* sortData, int numObjects, int axis, cudaStream_t stream = 0, const int* gAxis = 0);

void scatterKernel(int blocks, int blockSize, const btAabbCL* allAabbs, const int* smallAabbMapping,
				   const b4_cuInt2* sortData, btAabbCL* sortedAabbs, int numObjects, cudaStream_t stream = 0);

void prepareSumVarianceKernel(int blocks, int blockSize, const btAabbCL* allAabbs, const int* smallAabbMapping,
							  b4_cuFloat4* sum, b4_cuFloat4* sum2, int numAabbs, cudaStream_t stream = 0);

///	Sums two float4 arrays into per-block partials. Run it twice - once over the
///	data, once over the partials - to get the totals, with no element-count
///	ceiling; see the implementation for why this replaced a prefix scan.
void reduceVarianceSumsKernel(int blocks, int blockSize, const b4_cuFloat4* sum, const b4_cuFloat4* sum2, int n,
							  b4_cuFloat4* partials, b4_cuFloat4* partials2, cudaStream_t stream = 0);

///	Picks the sweep axis on the device from the two prefix-scanned variance sums,
///	so the host never has to read them back. The formula matches the host code it
///	replaces exactly; see the implementation.
void selectBestVarianceAxisKernel(const b4_cuFloat4* sumTotal, const b4_cuFloat4* sum2Total, int numAabbs, int* axisOut,
								  cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_SAP_KERNELS_CUDA_H
