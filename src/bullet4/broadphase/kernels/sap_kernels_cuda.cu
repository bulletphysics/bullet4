// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
/*
CUDA port of b4_OpenCL/BroadphaseCollision/kernels/sap.cl
Originally written by Erwin Coumans.
*/
#include "sap_kernels_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
#define NEW_PAIR_MARKER -1

// Specialize at launch so ordinary sweeps keep their original inner loops.
struct AllowAllPairs
{
	__device__ __forceinline__ bool allows(int, int) const { return true; }
};

template <class Launch>
void withPairFilter(SapPairFilter filter, Launch launch)
{
	if (filter.active())
		launch(filter);
	else
		launch(AllowAllPairs{});
}

/// conservative test for overlap between two aabbs
__device__ bool TestAabbAgainstAabb2(const btAabbCL* aabb1, const btAabbCL* aabb2)
{
	bool overlap = true;
	overlap = (aabb1->m_min.x > aabb2->m_max.x || aabb1->m_max.x < aabb2->m_min.x) ? false : overlap;
	overlap = (aabb1->m_min.z > aabb2->m_max.z || aabb1->m_max.z < aabb2->m_min.z) ? false : overlap;
	overlap = (aabb1->m_min.y > aabb2->m_max.y || aabb1->m_max.y < aabb2->m_min.y) ? false : overlap;
	return overlap;
}

//	The .cl file has three copies of this differing only in address space, which
//	CUDA does not distinguish; they all forward to the one above.
__device__ __forceinline__ bool TestAabbAgainstAabb2GlobalGlobal(const btAabbCL* a, const btAabbCL* b)
{
	return TestAabbAgainstAabb2(a, b);
}
__device__ __forceinline__ bool TestAabbAgainstAabb2Global(const btAabbCL* a, const btAabbCL* b)
{
	return TestAabbAgainstAabb2(a, b);
}

template <class Filter>
__global__ void computePairsKernelTwoArraysImpl(const btAabbCL* unsortedAabbs, const int* unsortedAabbMapping,
												const int* unsortedAabbMapping2, b4_cuInt4* pairsOut,
												volatile int* pairCount, int numUnsortedAabbs, int numUnSortedAabbs2,
												int axis, int maxPairs, const int* gAxis, Filter filter)
{
	//	The sweep axis is picked from a variance computed on the GPU. Reading it
	//	back to pass it by value cost a full pipeline drain every step, so it is
	//	left in device memory and fetched here instead.
	if (gAxis)
		axis = *gAxis;

	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numUnsortedAabbs)
		return;

	int j = blockIdx.y * blockDim.y + threadIdx.y;
	if (j >= numUnSortedAabbs2)
		return;

	const btAabbCL* unsortedAabbPtr = &unsortedAabbs[unsortedAabbMapping[i]];
	const btAabbCL* unsortedAabbPtr2 = &unsortedAabbs[unsortedAabbMapping2[j]];

	if (TestAabbAgainstAabb2GlobalGlobal(unsortedAabbPtr, unsortedAabbPtr2))
	{
		b4_cuInt4 myPair;

		int xIndex = unsortedAabbPtr[0].m_minIndices[3];
		int yIndex = unsortedAabbPtr2[0].m_minIndices[3];
		if (!filter.allows(xIndex, yIndex)) return;
		if (xIndex > yIndex)
		{
			int tmp = xIndex;
			xIndex = yIndex;
			yIndex = tmp;
		}

		myPair.x = xIndex;
		myPair.y = yIndex;
		myPair.z = NEW_PAIR_MARKER;
		myPair.w = NEW_PAIR_MARKER;

		int curPair = atomic_inc((int*)pairCount);
		if (curPair < maxPairs)
		{
			pairsOut[curPair] = myPair;  //flush to main memory
		}
	}
}

__device__ unsigned int FloatFlip(float fl);

//	The pair-list mode (b4_GpuSapBroadphaseCUDA::setCandidatePairs): each candidate pair of AABBs (indices
//	into allAabbs) tested against each other, the overlapping ones written as the sweep would write them: the
//	first numSmallPairs (two small AABBs) in the order of the sweep's sort (the minimum along the axis, as a
//	sortable key, then the place in the small AABBs), the others (a large AABB and a small one) as the smaller
//	userPtr first, as computePairsKernelTwoArrays. The narrowphase's contacts depend on a pair's order.
template <class Filter>
__global__ void computePairsFromCandidatesImpl(const btAabbCL* allAabbs, const b4_cuInt2* candidates, int numCandidates,
											   int numSmallPairs, const int* smallIndexOf, const int* gAxis,
											   b4_cuInt4* pairsOut, volatile int* pairCount, int maxPairs, Filter filter)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numCandidates)
		return;
	const b4_cuInt2 c = candidates[i];
	const btAabbCL* a = &allAabbs[c.x];
	const btAabbCL* b = &allAabbs[c.y];
	if (!TestAabbAgainstAabb2GlobalGlobal(a, b))
		return;
	int xIndex = a->m_minIndices[3];
	int yIndex = b->m_minIndices[3];
	if (!filter.allows(xIndex, yIndex)) return;
	bool swap;
	if (i < numSmallPairs)
	{
		const int axis = gAxis ? *gAxis : 0;
		const unsigned int ka = FloatFlip(a->m_minElems[axis]), kb = FloatFlip(b->m_minElems[axis]);
		swap = ka > kb || (ka == kb && smallIndexOf[c.x] > smallIndexOf[c.y]);
	}
	else
		swap = xIndex > yIndex;
	if (swap)
	{
		const int tmp = xIndex;
		xIndex = yIndex;
		yIndex = tmp;
	}
	b4_cuInt4 pair;
	pair.x = xIndex;
	pair.y = yIndex;
	pair.z = NEW_PAIR_MARKER;
	pair.w = NEW_PAIR_MARKER;
	const int at = atomic_inc((int*)pairCount);
	if (at < maxPairs)
		pairsOut[at] = pair;
}

__global__ void maxSmallExtentKernel(const btAabbCL* aabbs, int count, int axis,
								   const int* gAxis, unsigned int* maximum)
{
	if (gAxis) axis = *gAxis;
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	float extent = 0.f;
	if (i < count)
		// Round outwards: ordinary subtraction can underestimate the width and
		// make the subsequent lower bound miss an exactly touching pair.
		extent = __fsub_ru(aabbs[i].m_maxElems[axis], aabbs[i].m_minElems[axis]);
	for (int offset = 16; offset; offset >>= 1)
		extent = fmaxf(extent, __shfl_down_sync(0xffffffff, extent, offset));
	if ((threadIdx.x & 31) == 0)
		atomicMax(maximum, __float_as_uint(extent));
}

template <class Filter>
__global__ void computePairsLargeSortedImpl(const btAabbCL* allAabbs, const int* largeMapping,
	int numLarge, const btAabbCL* small, int numSmall, const unsigned int* maxExtent,
	b4_cuInt4* pairsOut, int* pairCount, int axis, int maxPairs, const int* gAxis, Filter filter)
{
	// One warp per query: binary searches run in lane 0, then adjacent lanes
	// read adjacent candidates. All lanes participate in ballots, even at tails.
	const int query = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
	const int lane = threadIdx.x & 31;
	if (query >= numLarge) return;
	if (gAxis) axis = *gAxis;
	const btAabbCL large = allAabbs[largeMapping[query]];
	int begin = 0, end = numSmall;
	if (lane == 0)
	{
		const float lower = __fsub_rd(large.m_minElems[axis], __uint_as_float(*maxExtent));
		// Every overlapping small AABB has min >= large.min - maximum width.
		int lo = 0, hi = numSmall;
		while (lo < hi)
		{
			const int mid = lo + (hi - lo) / 2;
			if (small[mid].m_minElems[axis] < lower) lo = mid + 1;
			else hi = mid;
		}
		begin = lo;
		hi = numSmall;
		while (lo < hi)
		{
			const int mid = lo + (hi - lo) / 2;
			if (small[mid].m_minElems[axis] <= large.m_maxElems[axis]) lo = mid + 1;
			else hi = mid;
		}
		end = lo;
	}
	begin = __shfl_sync(0xffffffff, begin, 0);
	end = __shfl_sync(0xffffffff, end, 0);
	for (int base = begin; base < end; base += 32)
	{
		const int j = base + lane;
		btAabbCL candidate;
		bool overlap = false;
		if (j < end)
		{
			candidate = small[j];
			overlap = TestAabbAgainstAabb2(&large, &candidate) &&
				filter.allows(large.m_minIndices[3], candidate.m_minIndices[3]);
		}
		const unsigned int hits = __ballot_sync(0xffffffff, overlap);
		if (hits)
		{
			// One counter reservation per warp, including pairs past capacity so
			// the caller retains the original overflow detection semantics.
			int start = 0;
			if (lane == 0) start = atomicAdd(pairCount, __popc(hits));
			start = __shfl_sync(0xffffffff, start, 0);
			const int slot = start + __popc(hits & ((1u << lane) - 1));
			if (overlap && slot < maxPairs)
			{
				const int a = large.m_minIndices[3], b = candidate.m_minIndices[3];
				pairsOut[slot] = {min(a, b), max(a, b), NEW_PAIR_MARKER, NEW_PAIR_MARKER};
			}
		}
	}
}

template <class Filter>
__global__ void computePairsKernelBruteForceImpl(const btAabbCL* aabbs, b4_cuInt4* pairsOut, volatile int* pairCount,
												 int numObjects, int axis, int maxPairs, const int* gAxis, Filter filter)
{
	//	The sweep axis is picked from a variance computed on the GPU. Reading it
	//	back to pass it by value cost a full pipeline drain every step, so it is
	//	left in device memory and fetched here instead.
	if (gAxis)
		axis = *gAxis;

	int i = get_global_id(0);
	if (i >= numObjects)
		return;
	for (int j = i + 1; j < numObjects; j++)
	{
		if (TestAabbAgainstAabb2GlobalGlobal(&aabbs[i], &aabbs[j]) &&
			filter.allows(aabbs[i].m_minIndices[3], aabbs[j].m_minIndices[3]))
		{
			b4_cuInt4 myPair;
			myPair.x = aabbs[i].m_minIndices[3];
			myPair.y = aabbs[j].m_minIndices[3];
			myPair.z = NEW_PAIR_MARKER;
			myPair.w = NEW_PAIR_MARKER;

			int curPair = atomic_inc((int*)pairCount);
			if (curPair < maxPairs)
			{
				pairsOut[curPair] = myPair;  //flush to main memory
			}
		}
	}
}

template <class Filter>
__global__ void computePairsKernelOriginalImpl(const btAabbCL* aabbs, b4_cuInt4* pairsOut, volatile int* pairCount,
											   int numObjects, int axis, int maxPairs, const int* gAxis, Filter filter)
{
	//	The sweep axis is picked from a variance computed on the GPU. Reading it
	//	back to pass it by value cost a full pipeline drain every step, so it is
	//	left in device memory and fetched here instead.
	if (gAxis)
		axis = *gAxis;

	int i = get_global_id(0);
	if (i >= numObjects)
		return;
	for (int j = i + 1; j < numObjects; j++)
	{
		if (aabbs[i].m_maxElems[axis] < (aabbs[j].m_minElems[axis]))
		{
			break;
		}
		if (TestAabbAgainstAabb2GlobalGlobal(&aabbs[i], &aabbs[j]) &&
			filter.allows(aabbs[i].m_minIndices[3], aabbs[j].m_minIndices[3]))
		{
			b4_cuInt4 myPair;
			myPair.x = aabbs[i].m_minIndices[3];
			myPair.y = aabbs[j].m_minIndices[3];
			myPair.z = NEW_PAIR_MARKER;
			myPair.w = NEW_PAIR_MARKER;

			int curPair = atomic_inc((int*)pairCount);
			if (curPair < maxPairs)
			{
				pairsOut[curPair] = myPair;  //flush to main memory
			}
		}
	}
}

template <class Filter>
__global__ void computePairsKernelBarrierImpl(const btAabbCL* aabbs, b4_cuInt4* pairsOut, volatile int* pairCount,
											  int numObjects, int axis, int maxPairs, const int* gAxis, Filter filter)
{
	//	The sweep axis is picked from a variance computed on the GPU. Reading it
	//	back to pass it by value cost a full pipeline drain every step, so it is
	//	left in device memory and fetched here instead.
	if (gAxis)
		axis = *gAxis;

	int i = get_global_id(0);
	int localId = get_local_id(0);

	__shared__ int numActiveWgItems[1];
	__shared__ int breakRequest[1];

	if (localId == 0)
	{
		numActiveWgItems[0] = 0;
		breakRequest[0] = 0;
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	atomic_inc(numActiveWgItems);
	barrier(CLK_LOCAL_MEM_FENCE);
	int localBreak = 0;

	int j = i + 1;
	do
	{
		barrier(CLK_LOCAL_MEM_FENCE);

		if (j < numObjects)
		{
			if (aabbs[i].m_maxElems[axis] < (aabbs[j].m_minElems[axis]))
			{
				if (!localBreak)
				{
					atomic_inc(breakRequest);
					localBreak = 1;
				}
			}
		}

		barrier(CLK_LOCAL_MEM_FENCE);

		if (j >= numObjects && !localBreak)
		{
			atomic_inc(breakRequest);
			localBreak = 1;
		}
		barrier(CLK_LOCAL_MEM_FENCE);

		if (!localBreak)
		{
			if (TestAabbAgainstAabb2GlobalGlobal(&aabbs[i], &aabbs[j]) &&
				filter.allows(aabbs[i].m_minIndices[3], aabbs[j].m_minIndices[3]))
			{
				b4_cuInt4 myPair;
				myPair.x = aabbs[i].m_minIndices[3];
				myPair.y = aabbs[j].m_minIndices[3];
				myPair.z = NEW_PAIR_MARKER;
				myPair.w = NEW_PAIR_MARKER;

				int curPair = atomic_inc((int*)pairCount);
				if (curPair < maxPairs)
				{
					pairsOut[curPair] = myPair;  //flush to main memory
				}
			}
		}
		j++;

	} while (breakRequest[0] < numActiveWgItems[0]);
}

template <class Filter>
__global__ void computePairsKernelLocalSharedMemoryImpl(const btAabbCL* aabbs, b4_cuInt4* pairsOut,
														volatile int* pairCount, int numObjects, int axis,
														int maxPairs, const int* gAxis, Filter filter)
{
	//	The sweep axis is picked from a variance computed on the GPU. Reading it
	//	back to pass it by value cost a full pipeline drain every step, so it is
	//	left in device memory and fetched here instead.
	if (gAxis)
		axis = *gAxis;

	int i = get_global_id(0);
	int localId = get_local_id(0);

	__shared__ int numActiveWgItems[1];
	__shared__ int breakRequest[1];
	__shared__ btAabbCL localAabbs[128];  // = aabbs[i];

	btAabbCL myAabb;

	myAabb = (i < numObjects) ? aabbs[i] : aabbs[0];
	float testValue = myAabb.m_maxElems[axis];

	if (localId == 0)
	{
		numActiveWgItems[0] = 0;
		breakRequest[0] = 0;
	}
	int localCount = 0;
	int block = 0;
	localAabbs[localId] = (i + block) < numObjects ? aabbs[i + block] : aabbs[0];
	localAabbs[localId + 64] = (i + block + 64) < numObjects ? aabbs[i + block + 64] : aabbs[0];

	barrier(CLK_LOCAL_MEM_FENCE);
	atomic_inc(numActiveWgItems);
	barrier(CLK_LOCAL_MEM_FENCE);
	int localBreak = 0;

	int j = i + 1;
	do
	{
		barrier(CLK_LOCAL_MEM_FENCE);

		if (j < numObjects)
		{
			if (testValue < (localAabbs[localCount + localId + 1].m_minElems[axis]))
			{
				if (!localBreak)
				{
					atomic_inc(breakRequest);
					localBreak = 1;
				}
			}
		}

		barrier(CLK_LOCAL_MEM_FENCE);

		if (j >= numObjects && !localBreak)
		{
			atomic_inc(breakRequest);
			localBreak = 1;
		}
		barrier(CLK_LOCAL_MEM_FENCE);

		if (!localBreak)
		{
			if (TestAabbAgainstAabb2(&myAabb, &localAabbs[localCount + localId + 1]) &&
				filter.allows(myAabb.m_minIndices[3], localAabbs[localCount + localId + 1].m_minIndices[3]))
			{
				b4_cuInt4 myPair;
				myPair.x = myAabb.m_minIndices[3];
				myPair.y = localAabbs[localCount + localId + 1].m_minIndices[3];
				myPair.z = NEW_PAIR_MARKER;
				myPair.w = NEW_PAIR_MARKER;

				int curPair = atomic_inc((int*)pairCount);
				if (curPair < maxPairs)
				{
					pairsOut[curPair] = myPair;  //flush to main memory
				}
			}
		}

		barrier(CLK_LOCAL_MEM_FENCE);

		localCount++;
		if (localCount == 64)
		{
			localCount = 0;
			block += 64;
			localAabbs[localId] = ((i + block) < numObjects) ? aabbs[i + block] : aabbs[0];
			localAabbs[localId + 64] = ((i + 64 + block) < numObjects) ? aabbs[i + block + 64] : aabbs[0];
		}
		j++;

	} while (breakRequest[0] < numActiveWgItems[0]);
}

//http://stereopsis.com/radix.html
__device__ unsigned int FloatFlip(float fl)
{
	unsigned int f = as_uint(fl);
	unsigned int mask = -(int)(f >> 31) | 0x80000000;
	return f ^ mask;
}

__device__ float IFloatFlip(unsigned int f)
{
	unsigned int mask = ((f >> 31) - 1) | 0x80000000;
	unsigned int fl = f ^ mask;
	return as_float((int)fl);
}

__global__ void copyAabbsKernelImpl(const btAabbCL* allAabbs, btAabbCL* destAabbs, int numObjects)
{
	int i = get_global_id(0);
	if (i >= numObjects)
		return;
	int src = destAabbs[i].m_maxIndices[3];
	destAabbs[i] = allAabbs[src];
	destAabbs[i].m_maxIndices[3] = src;
}

__global__ void flipFloatKernelImpl(const btAabbCL* allAabbs, const int* smallAabbMapping, b4_cuInt2* sortData,
									int numObjects, int axis, const int* gAxis)
{
	//	The sweep axis is picked from a variance computed on the GPU. Reading it
	//	back to pass it by value cost a full pipeline drain every step, so it is
	//	left in device memory and fetched here instead.
	if (gAxis)
		axis = *gAxis;

	int i = get_global_id(0);
	if (i >= numObjects)
		return;

	sortData[i].x = FloatFlip(allAabbs[smallAabbMapping[i]].m_minElems[axis]);
	sortData[i].y = i;
}

__global__ void scatterKernelImpl(const btAabbCL* allAabbs, const int* smallAabbMapping,
								  volatile const b4_cuInt2* sortData, btAabbCL* sortedAabbs, int numObjects)
{
	int i = get_global_id(0);
	if (i >= numObjects)
		return;

	sortedAabbs[i] = allAabbs[smallAabbMapping[sortData[i].y]];
}

__global__ void prepareSumVarianceKernelImpl(const btAabbCL* allAabbs, const int* smallAabbMapping, b4_cuFloat4* sum,
											 b4_cuFloat4* sum2, int numAabbs)
{
	int i = get_global_id(0);
	if (i >= numAabbs)
		return;

	btAabbCL smallAabb = allAabbs[smallAabbMapping[i]];

	b4_cuFloat4 s;
	s = (smallAabb.m_max + smallAabb.m_min) * 0.5f;
	sum[i] = s;
	sum2[i] = s * s;
}



///	Sum of a float4 array, in two stages, with no ceiling on the element count.
///
///	This replaces a pair of prefix scans. The sweep axis only ever needed the two
///	*totals*, but b4_PrefixScanFloat4CUDA was being run to get them, and its
///	top-level pass scans the per-block sums inside a single fixed
///	`__shared__ float4 ldsData[2048]`. That caps the whole scan at
///	2048 * 2 * BLOCK_SIZE = 524 288 elements, and past it the kernel writes off the
///	end of shared memory: at 82^3 = 551 368 boxes a step died with an illegal
///	memory access while only using 2 GB of a 32 GB card. A reduction has no such
///	limit and is less work besides.
__global__ void reduceVarianceSumsStage1Kernel(const b4_cuFloat4* sum, const b4_cuFloat4* sum2, int n,
											   b4_cuFloat4* partials, b4_cuFloat4* partials2)
{
	__shared__ b4_cuFloat4 lds[B4_SAP_WG_SIZE];
	__shared__ b4_cuFloat4 lds2[B4_SAP_WG_SIZE];

	b4_cuFloat4 a = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	b4_cuFloat4 b = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
	{
		a += sum[i];
		b += sum2[i];
	}
	lds[threadIdx.x] = a;
	lds2[threadIdx.x] = b;
	__syncthreads();

	for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
	{
		if (threadIdx.x < stride)
		{
			lds[threadIdx.x] += lds[threadIdx.x + stride];
			lds2[threadIdx.x] += lds2[threadIdx.x + stride];
		}
		__syncthreads();
	}

	if (threadIdx.x == 0)
	{
		partials[blockIdx.x] = lds[0];
		partials2[blockIdx.x] = lds2[0];
	}
}

///	Picks the sweep axis from the two variance sums, on the device.
///
///	The host used to do this, which meant synchronising and reading both scan
///	results back every step - a full pipeline drain, and the single largest item of
///	host time in a step. The arithmetic is the same, element for element, as the
///	host code it replaces:
///
///	    v = s2 - (s * s) / numAabbs
///	    axis = 0; if (v[1] > v[0]) axis = 1; if (v[2] > v[axis]) axis = 2;
__global__ void selectBestVarianceAxisKernelImpl(const b4_cuFloat4* sumTotal, const b4_cuFloat4* sum2Total, int numAabbs,
												 int* axisOut)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;

	//	Stage 2 of the reduction leaves the grand total in element 0. numAabbs is
	//	only the divisor here - it is *not* an index into these buffers, which hold
	//	one entry per stage-1 block.
	const b4_cuFloat4 s = sumTotal[0];
	const b4_cuFloat4 s2 = sum2Total[0];
	const float inv = 1.0f / (float)numAabbs;

	const float vx = s2.x - (s.x * s.x) * inv;
	const float vy = s2.y - (s.y * s.y) * inv;
	const float vz = s2.z - (s.z * s.z) * inv;

	int axis = 0;
	float best = vx;
	if (vy > vx)
	{
		axis = 1;
		best = vy;
	}
	if (vz > best)
		axis = 2;

	axisOut[0] = axis;
}

}  // namespace

void computePairsFromCandidates(const btAabbCL* allAabbs, const b4_cuInt2* candidates, int numCandidates,
								int numSmallPairs, const int* smallIndexOf, const int* gAxis, b4_cuInt4* pairsOut,
								int* pairCount, int maxPairs, cudaStream_t stream, SapPairFilter filter)
{
	if (numCandidates <= 0)
		return;
	const int threads = 256;
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH(computePairsFromCandidatesImpl, (numCandidates + threads - 1) / threads, threads, 0, stream)(
			allAabbs, candidates, numCandidates, numSmallPairs, smallIndexOf, gAxis, pairsOut, pairCount, maxPairs, test);
	});
}

void computePairsKernelTwoArrays(dim3 blocks, dim3 blockSize, const btAabbCL* unsortedAabbs,
								 const int* unsortedAabbMapping, const int* unsortedAabbMapping2, b4_cuInt4* pairsOut,
								 int* pairCount, int numUnsortedAabbs, int numUnSortedAabbs2, int axis, int maxPairs,
								 cudaStream_t stream, const int* gAxis, SapPairFilter filter)
{
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH(computePairsKernelTwoArraysImpl, blocks, blockSize, 0, stream)(
			unsortedAabbs, unsortedAabbMapping, unsortedAabbMapping2, pairsOut, pairCount, numUnsortedAabbs,
			numUnSortedAabbs2, axis, maxPairs, gAxis, test);
	});
}

void computePairsLargeSorted(const btAabbCL* allAabbs, const int* largeMapping, int numLarge,
	const btAabbCL* sortedSmall, int numSmall, unsigned int* maxExtent,
	b4_cuInt4* pairsOut, int* pairCount, int axis, int maxPairs, cudaStream_t stream, const int* gAxis, SapPairFilter filter)
{
	if (!numLarge || !numSmall) return;
#ifdef B4_CPU
	//	The CPU engine: the kernels' queries one after another. As kernels they are a warp per large AABB whose
	//	binary search, shuffles and ballots switch 32 fibers at every collective: about 1 ms a control step for one
	//	robot on a course of 80 large static boxes, where the queries themselves take microseconds. Same results:
	//	the widest small AABB (rounded up, as maxSmallExtentKernel, into maxExtent as its atomicMax), then per large
	//	AABB the small ones from its lower bound on, as computePairsLargeSortedImpl.
	{
		const int ax = gAxis ? *gAxis : axis;
		unsigned int widest = *maxExtent;
		for (int i = 0; i < numSmall; i++)
			widest = std::max(widest, __float_as_uint(__fsub_ru(sortedSmall[i].m_maxElems[ax], sortedSmall[i].m_minElems[ax])));
		*maxExtent = widest;
		const btAabbCL* end = sortedSmall + numSmall;
		for (int q = 0; q < numLarge; q++)
		{
			const btAabbCL large = allAabbs[largeMapping[q]];
			const float lower = __fsub_rd(large.m_minElems[ax], __uint_as_float(widest));
			const btAabbCL* c = std::partition_point(sortedSmall, end,
				[&](const btAabbCL& s) { return s.m_minElems[ax] < lower; });
			for (; c < end && c->m_minElems[ax] <= large.m_maxElems[ax]; ++c)
				if (TestAabbAgainstAabb2(&large, c) && filter.allows(large.m_minIndices[3], c->m_minIndices[3]))
				{
					const int slot = (*pairCount)++;
					if (slot < maxPairs)
					{
						const int a = large.m_minIndices[3], b = c->m_minIndices[3];
						pairsOut[slot] = {std::min(a, b), std::max(a, b), NEW_PAIR_MARKER, NEW_PAIR_MARKER};
					}
				}
		}
		return;
	}
#endif
	B4_LAUNCH_COOP(maxSmallExtentKernel, (numSmall + 255) / 256, 256, 0, stream)(
		sortedSmall, numSmall, axis, gAxis, maxExtent);
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH_COOP(computePairsLargeSortedImpl, (numLarge + 7) / 8, 256, 0, stream)(
			allAabbs, largeMapping, numLarge, sortedSmall, numSmall, maxExtent,
			pairsOut, pairCount, axis, maxPairs, gAxis, test);
	});
}

void computePairsKernelBruteForce(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut, int* pairCount,
								  int numObjects, int axis, int maxPairs, cudaStream_t stream, const int* gAxis, SapPairFilter filter)
{
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH(computePairsKernelBruteForceImpl, blocks, blockSize, 0, stream)(
			aabbs, pairsOut, pairCount, numObjects, axis, maxPairs, gAxis, test);
	});
}

void computePairsKernelOriginal(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut, int* pairCount,
								int numObjects, int axis, int maxPairs, cudaStream_t stream, const int* gAxis, SapPairFilter filter)
{
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH(computePairsKernelOriginalImpl, blocks, blockSize, 0, stream)(
			aabbs, pairsOut, pairCount, numObjects, axis, maxPairs, gAxis, test);
	});
}

void computePairsKernelBarrier(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut, int* pairCount,
							   int numObjects, int axis, int maxPairs, cudaStream_t stream, const int* gAxis, SapPairFilter filter)
{
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH_COOP(computePairsKernelBarrierImpl, blocks, blockSize, 0, stream)(
			aabbs, pairsOut, pairCount, numObjects, axis, maxPairs, gAxis, test);
	});
}

void computePairsKernelLocalSharedMemory(int blocks, int blockSize, const btAabbCL* aabbs, b4_cuInt4* pairsOut,
										 int* pairCount, int numObjects, int axis, int maxPairs, cudaStream_t stream, const int* gAxis, SapPairFilter filter)
{
	withPairFilter(filter, [&](auto test) {
		B4_LAUNCH_COOP(computePairsKernelLocalSharedMemoryImpl, blocks, blockSize, 0, stream)(
			aabbs, pairsOut, pairCount, numObjects, axis, maxPairs, gAxis, test);
	});
}

void copyAabbsKernel(int blocks, int blockSize, const btAabbCL* allAabbs, btAabbCL* destAabbs, int numObjects,
					 cudaStream_t stream)
{
	B4_LAUNCH(copyAabbsKernelImpl, blocks, blockSize, 0, stream)(allAabbs, destAabbs, numObjects);
}

void flipFloatKernel(int blocks, int blockSize, const btAabbCL* allAabbs, const int* smallAabbMapping,
					 b4_cuInt2* sortData, int numObjects, int axis, cudaStream_t stream, const int* gAxis)
{
	B4_LAUNCH(flipFloatKernelImpl, blocks, blockSize, 0, stream)(allAabbs, smallAabbMapping, sortData, numObjects, axis, gAxis);
}

void scatterKernel(int blocks, int blockSize, const btAabbCL* allAabbs, const int* smallAabbMapping,
				   const b4_cuInt2* sortData, btAabbCL* sortedAabbs, int numObjects, cudaStream_t stream)
{
	B4_LAUNCH(scatterKernelImpl, blocks, blockSize, 0, stream)(allAabbs, smallAabbMapping, sortData, sortedAabbs, numObjects);
}

void prepareSumVarianceKernel(int blocks, int blockSize, const btAabbCL* allAabbs, const int* smallAabbMapping,
							  b4_cuFloat4* sum, b4_cuFloat4* sum2, int numAabbs, cudaStream_t stream)
{
	B4_LAUNCH(prepareSumVarianceKernelImpl, blocks, blockSize, 0, stream)(allAabbs, smallAabbMapping, sum, sum2, numAabbs);
}



void reduceVarianceSumsKernel(int blocks, int blockSize, const b4_cuFloat4* sum, const b4_cuFloat4* sum2, int n,
							  b4_cuFloat4* partials, b4_cuFloat4* partials2, cudaStream_t stream)
{
	B4_LAUNCH_COOP(reduceVarianceSumsStage1Kernel, blocks, blockSize, 0, stream)(sum, sum2, n, partials, partials2);
}

void selectBestVarianceAxisKernel(const b4_cuFloat4* sumTotal, const b4_cuFloat4* sum2Total, int numAabbs, int* axisOut,
								  cudaStream_t stream)
{
	B4_LAUNCH(selectBestVarianceAxisKernelImpl, 1, 1, 0, stream)(sumTotal, sum2Total, numAabbs, axisOut);
}

}  // namespace b4_cuda
