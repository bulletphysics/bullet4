// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/RadixSort32Kernels.cl
Author Takahiro Harada (AMD).

See b4_RadixSort32KernelsCUDA.h for the note on how the original's implicit
wavefront synchronisation is replaced with explicit block barriers.
*/
#include <cassert>

#include <cub/block/block_radix_sort.cuh>

#include "radix_sort32_kernels_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
typedef unsigned int u32;

#define GET_GROUP_IDX (int)blockIdx.x
#define GET_LOCAL_IDX (int)threadIdx.x
#define GET_GLOBAL_IDX (int)(blockIdx.x * blockDim.x + threadIdx.x)
#define GET_GROUP_SIZE (int)blockDim.x
#define GROUP_LDS_BARRIER __syncthreads()

#define WG_SIZE B4_RADIX_WG_SIZE
#define ELEMENTS_PER_WORK_ITEM B4_RADIX_ELEMENTS_PER_WORK_ITEM
#define BITS_PER_PASS B4_RADIX_BITS_PER_PASS
#define NUM_BUCKET B4_RADIX_NUM_BUCKET

//	Cypress
#define nPerWI 16
#define nPerLane (nPerWI / 4)

//	OpenCL's select(b, a, condition) == condition ? a : b, component-wise.
__device__ __forceinline__ uint4 selectUint4(const uint4& b, const uint4& a, const uint4& condition)
{
	return make_uint4(condition.x ? a.x : b.x, condition.y ? a.y : b.y,
					  condition.z ? a.z : b.z, condition.w ? a.w : b.w);
}

__device__ __forceinline__ u32 prefixScanVectorEx(uint4* data)
{
	u32 sum = 0;
	u32 tmp = data[0].x;
	data[0].x = sum;
	sum += tmp;
	tmp = data[0].y;
	data[0].y = sum;
	sum += tmp;
	tmp = data[0].z;
	data[0].z = sum;
	sum += tmp;
	tmp = data[0].w;
	data[0].w = sum;
	sum += tmp;
	return sum;
}

//	Exclusive prefix sum of `pData` across the work group.
//
//	Deviation from the .cl source: the original runs the USE_2LEVEL_REDUCE
//	reduction inside `if (lIdx < 64)` separated only by mem_fence, which is
//	only correct on 64-wide wavefronts. Here each step reads its three
//	neighbours into registers, the whole block synchronises, and only then does
//	the owning lane update its (unique) slot - same result, no data race.
__device__ u32 localPrefixSum(u32 pData, u32 lIdx, u32* totalSum, u32* sorterSharedMemory, int wgSize /*64 or 128*/)
{
	{  //	Set data
		sorterSharedMemory[lIdx] = 0;
		sorterSharedMemory[lIdx + wgSize] = pData;
	}

	GROUP_LDS_BARRIER;

	{  //	Prefix sum
		int idx = 2 * lIdx + (wgSize + 1);
		const bool active = (lIdx < 64);

		u32 contribution = 0;
		if (active)
			contribution = sorterSharedMemory[idx - 3] + sorterSharedMemory[idx - 2] + sorterSharedMemory[idx - 1];
		GROUP_LDS_BARRIER;
		if (active) sorterSharedMemory[idx] += contribution;
		GROUP_LDS_BARRIER;

		if (active)
			contribution = sorterSharedMemory[idx - 12] + sorterSharedMemory[idx - 8] + sorterSharedMemory[idx - 4];
		GROUP_LDS_BARRIER;
		if (active) sorterSharedMemory[idx] += contribution;
		GROUP_LDS_BARRIER;

		if (active)
			contribution = sorterSharedMemory[idx - 48] + sorterSharedMemory[idx - 32] + sorterSharedMemory[idx - 16];
		GROUP_LDS_BARRIER;
		if (active) sorterSharedMemory[idx] += contribution;
		GROUP_LDS_BARRIER;

		if (wgSize > 64)
		{
			if (active) contribution = sorterSharedMemory[idx - 64];
			GROUP_LDS_BARRIER;
			if (active) sorterSharedMemory[idx] += contribution;
			GROUP_LDS_BARRIER;
		}

		//	The odd slots pick up their even neighbour; idx-1 and idx-2 belong to
		//	this lane's pair, so no other lane touches them.
		if (active) contribution = sorterSharedMemory[idx - 2];
		GROUP_LDS_BARRIER;
		if (active) sorterSharedMemory[idx - 1] += contribution;
	}

	GROUP_LDS_BARRIER;

	*totalSum = sorterSharedMemory[wgSize * 2 - 1];
	u32 addValue = sorterSharedMemory[lIdx + wgSize - 1];
	return addValue;
}

__device__ __forceinline__ uint4 localPrefixSum128V(uint4 pData, u32 lIdx, u32* totalSum, u32* sorterSharedMemory)
{
	u32 s4 = prefixScanVectorEx(&pData);
	u32 rank = localPrefixSum(s4, lIdx, totalSum, sorterSharedMemory, 128);
	return make_uint4(pData.x + rank, pData.y + rank, pData.z + rank, pData.w + rank);
}

__device__ __forceinline__ uint4 localPrefixSum64V(uint4 pData, u32 lIdx, u32* totalSum, u32* sorterSharedMemory)
{
	u32 s4 = prefixScanVectorEx(&pData);
	u32 rank = localPrefixSum(s4, lIdx, totalSum, sorterSharedMemory, 64);
	return make_uint4(pData.x + rank, pData.y + rank, pData.z + rank, pData.w + rank);
}

__device__ __forceinline__ u32 unpack4Key(u32 key, int keyIdx) { return (key >> (keyIdx * 8)) & 0xff; }

__device__ __forceinline__ u32 bit8Scan(u32 v) { return (v << 8) + (v << 16) + (v << 24); }

//===

#define MY_HISTOGRAM(idx) localHistogramMat[(idx)*WG_SIZE + lIdx]

__global__ void streamCountKernel(const u32* gSrc, u32* histogramOut, int4 cb)
{
	__shared__ u32 localHistogramMat[NUM_BUCKET * WG_SIZE];

	u32 lIdx = GET_LOCAL_IDX;
	u32 wgIdx = GET_GROUP_IDX;
	const int startBit = cb.z;
	const int n = cb.x;
	const int nWGs = cb.y;
	const int nBlocksPerWG = cb.w;

	for (int i = 0; i < NUM_BUCKET; i++)
	{
		MY_HISTOGRAM(i) = 0;
	}

	GROUP_LDS_BARRIER;

	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;
	u32 localKey;

	int nBlocks = (n) / blockSize - nBlocksPerWG * wgIdx;

	int addr = blockSize * nBlocksPerWG * wgIdx + ELEMENTS_PER_WORK_ITEM * lIdx;

	for (int iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++, addr += blockSize)
	{
		for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
		{
			localKey = (gSrc[addr + i] >> startBit) & 0xf;
			atomicAdd(&MY_HISTOGRAM(localKey), 1u);
		}
	}

	GROUP_LDS_BARRIER;

	if (lIdx < NUM_BUCKET)
	{
		u32 sum = 0;
		for (int i = 0; i < GET_GROUP_SIZE; i++)
		{
			sum += localHistogramMat[lIdx * WG_SIZE + (i + lIdx) % GET_GROUP_SIZE];
		}
		histogramOut[lIdx * nWGs + wgIdx] = sum;
	}
}

//	With a count on the device: the count rounded up to whole blocks, and the blocks
//	per group, for cb.y groups (see the header).
__device__ __forceinline__ int4 deviceCount(int4 cb, const int* gN)
{
	if (gN)
	{
		const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;
		const int nBlocks = (min(*gN, cb.x) + blockSize - 1) / blockSize;
		cb.x = nBlocks * blockSize;
		cb.w = max(1, (nBlocks + cb.y - 1) / cb.y);
	}
	return cb;
}

__global__ void padSortDataKernel(SortDataCL* data, const int* gN, int capacity)
{
	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;
	const int n = min(*gN, capacity);
	const int i = n + (int)threadIdx.x;
	if (i < min((n + blockSize - 1) / blockSize * blockSize, capacity))
	{
		data[i].m_key = 0xffffffffu;
		data[i].m_value = 0xffffffffu;
	}
}

__global__ void streamCountSortDataKernel(const SortDataCL* gSrc, u32* histogramOut, int4 cb, const int* gN,
										  int skipAtMost)
{
	if (gN && *gN <= skipAtMost)
		return;  // (sorted in one block: BlockSortDataKernel)
	cb = deviceCount(cb, gN);
	__shared__ u32 localHistogramMat[NUM_BUCKET * WG_SIZE];

	u32 lIdx = GET_LOCAL_IDX;
	u32 wgIdx = GET_GROUP_IDX;
	const int startBit = cb.z;
	const int n = cb.x;
	const int nWGs = cb.y;
	const int nBlocksPerWG = cb.w;

	for (int i = 0; i < NUM_BUCKET; i++)
	{
		MY_HISTOGRAM(i) = 0;
	}

	GROUP_LDS_BARRIER;

	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;
	u32 localKey;

	int nBlocks = (n) / blockSize - nBlocksPerWG * wgIdx;

	int addr = blockSize * nBlocksPerWG * wgIdx + ELEMENTS_PER_WORK_ITEM * lIdx;

	for (int iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++, addr += blockSize)
	{
		for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
		{
			localKey = (gSrc[addr + i].m_key >> startBit) & 0xf;
			atomicAdd(&MY_HISTOGRAM(localKey), 1u);
		}
	}

	GROUP_LDS_BARRIER;

	if (lIdx < NUM_BUCKET)
	{
		u32 sum = 0;
		for (int i = 0; i < GET_GROUP_SIZE; i++)
		{
			sum += localHistogramMat[lIdx * WG_SIZE + (i + lIdx) % GET_GROUP_SIZE];
		}
		histogramOut[lIdx * nWGs + wgIdx] = sum;
	}
}

//	NUM_BUCKET*nWGs < 128*nPerWI; runs as a single 128-wide work group.
__global__ void prefixScanKernel(u32* wHistogram1, int4 cb, const int* gN, int skipAtMost)
{
	if (gN && *gN <= skipAtMost)
		return;
	__shared__ u32 ldsTopScanData[128 * 2];

	u32 lIdx = GET_LOCAL_IDX;
	const int nWGs = cb.y;

	u32 data[nPerWI];
	for (int i = 0; i < nPerWI; i++)
	{
		data[i] = 0;
		if ((nPerWI * lIdx + i) < NUM_BUCKET * nWGs)
			data[i] = wHistogram1[nPerWI * lIdx + i];
	}

	uint4 myData = make_uint4(0, 0, 0, 0);

	for (int i = 0; i < nPerLane; i++)
	{
		myData.x += data[nPerLane * 0 + i];
		myData.y += data[nPerLane * 1 + i];
		myData.z += data[nPerLane * 2 + i];
		myData.w += data[nPerLane * 3 + i];
	}

	u32 totalSum;
	uint4 scanned = localPrefixSum128V(myData, lIdx, &totalSum, ldsTopScanData);

	for (int j = 0; j < 4; j++)
	{
		u32 sum = 0;
		for (int i = 0; i < nPerLane; i++)
		{
			u32 tmp = data[nPerLane * j + i];
			data[nPerLane * j + i] = sum;
			sum += tmp;
		}
	}

	for (int i = 0; i < nPerLane; i++)
	{
		data[nPerLane * 0 + i] += scanned.x;
		data[nPerLane * 1 + i] += scanned.y;
		data[nPerLane * 2 + i] += scanned.z;
		data[nPerLane * 3 + i] += scanned.w;
	}

	for (int i = 0; i < nPerWI; i++)
	{
		int index = nPerWI * lIdx + i;
		if (index < NUM_BUCKET * nWGs)
			wHistogram1[nPerWI * lIdx + i] = data[i];
	}
}

//	4 scan, 4 exchange
__device__ void sort4Bits(u32 sortData[4], int startBit, int lIdx, u32* ldsSortData)
{
	for (int bitIdx = 0; bitIdx < BITS_PER_PASS; bitIdx++)
	{
		u32 mask = (1 << bitIdx);
		uint4 cmpResult = make_uint4((sortData[0] >> startBit) & mask, (sortData[1] >> startBit) & mask,
									 (sortData[2] >> startBit) & mask, (sortData[3] >> startBit) & mask);
		uint4 prefixSum = selectUint4(make_uint4(1, 1, 1, 1), make_uint4(0, 0, 0, 0), cmpResult);
		u32 total;
		prefixSum = localPrefixSum64V(prefixSum, lIdx, &total, ldsSortData);
		{
			uint4 localAddr = make_uint4(lIdx * 4 + 0, lIdx * 4 + 1, lIdx * 4 + 2, lIdx * 4 + 3);
			uint4 dstAddr = make_uint4(localAddr.x - prefixSum.x + total, localAddr.y - prefixSum.y + total,
									   localAddr.z - prefixSum.z + total, localAddr.w - prefixSum.w + total);
			dstAddr = selectUint4(prefixSum, dstAddr, cmpResult);

			GROUP_LDS_BARRIER;

			ldsSortData[dstAddr.x] = sortData[0];
			ldsSortData[dstAddr.y] = sortData[1];
			ldsSortData[dstAddr.z] = sortData[2];
			ldsSortData[dstAddr.w] = sortData[3];

			GROUP_LDS_BARRIER;

			sortData[0] = ldsSortData[localAddr.x];
			sortData[1] = ldsSortData[localAddr.y];
			sortData[2] = ldsSortData[localAddr.z];
			sortData[3] = ldsSortData[localAddr.w];

			GROUP_LDS_BARRIER;
		}
	}
}

#define SET_HISTOGRAM(setIdx, key) ldsSortData[(setIdx)*NUM_BUCKET + key]

//	The tail of the per-bucket histogram scan, shared by both scatter kernels.
//	Original runs this under `if (lIdx < NUM_BUCKET)` with mem_fence only.
__device__ __forceinline__ void scanLocalHistogram(u32* localHistogram, u32 lIdx)
{
	const u32 hIdx = NUM_BUCKET + lIdx;
	const bool active = (lIdx < NUM_BUCKET);

	u32 contribution = 0;
	if (active) contribution = localHistogram[hIdx - 1];
	GROUP_LDS_BARRIER;
	if (active) localHistogram[hIdx] = contribution;
	GROUP_LDS_BARRIER;

	if (active)
		contribution = localHistogram[hIdx - 3] + localHistogram[hIdx - 2] + localHistogram[hIdx - 1];
	GROUP_LDS_BARRIER;
	if (active) localHistogram[hIdx] += contribution;
	GROUP_LDS_BARRIER;

	if (active)
		contribution = localHistogram[hIdx - 12] + localHistogram[hIdx - 8] + localHistogram[hIdx - 4];
	GROUP_LDS_BARRIER;
	if (active) localHistogram[hIdx] += contribution;
	GROUP_LDS_BARRIER;
}

__global__ void sortAndScatterKernel(const u32* __restrict__ gSrc, const u32* rHistogram,
									 u32* __restrict__ gDst, int4 cb)
{
	__shared__ u32 ldsSortData[WG_SIZE * ELEMENTS_PER_WORK_ITEM + 16];
	__shared__ u32 localHistogramToCarry[NUM_BUCKET];
	__shared__ u32 localHistogram[NUM_BUCKET * 2];

	u32 lIdx = GET_LOCAL_IDX;
	u32 wgIdx = GET_GROUP_IDX;

	const int n = cb.x;
	const int nWGs = cb.y;
	const int startBit = cb.z;
	const int nBlocksPerWG = cb.w;

	if (lIdx < (NUM_BUCKET))
	{
		localHistogramToCarry[lIdx] = rHistogram[lIdx * nWGs + wgIdx];
	}

	GROUP_LDS_BARRIER;

	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;

	int nBlocks = n / blockSize - nBlocksPerWG * wgIdx;

	int addr = blockSize * nBlocksPerWG * wgIdx + ELEMENTS_PER_WORK_ITEM * lIdx;

	for (int iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++, addr += blockSize)
	{
		u32 myHistogram = 0;

		u32 sortData[ELEMENTS_PER_WORK_ITEM];
		for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
			sortData[i] = gSrc[addr + i];

		sort4Bits(sortData, startBit, lIdx, ldsSortData);

		u32 keys[ELEMENTS_PER_WORK_ITEM];
		for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
			keys[i] = (sortData[i] >> startBit) & 0xf;

		{  //	create histogram
			u32 setIdx = lIdx / 16;
			if (lIdx < NUM_BUCKET)
			{
				localHistogram[lIdx] = 0;
			}
			ldsSortData[lIdx] = 0;
			GROUP_LDS_BARRIER;

			for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
				atomicAdd(&SET_HISTOGRAM(setIdx, keys[i]), 1u);

			GROUP_LDS_BARRIER;

			if (lIdx < NUM_BUCKET)
			{
				u32 sum = 0;
				for (int i = 0; i < WG_SIZE / 16; i++)
				{
					sum += SET_HISTOGRAM(i, lIdx);
				}
				myHistogram = sum;
				localHistogram[NUM_BUCKET + lIdx] = sum;
			}
			GROUP_LDS_BARRIER;

			scanLocalHistogram(localHistogram, lIdx);
			GROUP_LDS_BARRIER;
		}

		{
			for (int ie = 0; ie < ELEMENTS_PER_WORK_ITEM; ie++)
			{
				int dataIdx = ELEMENTS_PER_WORK_ITEM * lIdx + ie;
				int binIdx = keys[ie];
				int groupOffset = localHistogramToCarry[binIdx];
				int myIdx = dataIdx - localHistogram[NUM_BUCKET + binIdx];
				gDst[groupOffset + myIdx] = sortData[ie];
			}
		}

		GROUP_LDS_BARRIER;

		if (lIdx < NUM_BUCKET)
		{
			localHistogramToCarry[lIdx] += myHistogram;
		}
		GROUP_LDS_BARRIER;
	}
}

//	2 scan, 2 exchange
__device__ void sort4Bits1KeyValue(u32 sortData[4], int sortVal[4], int startBit, int lIdx,
								   u32* ldsSortData, int* ldsSortVal)
{
	for (u32 ibit = 0; ibit < BITS_PER_PASS; ibit += 2)
	{
		uint4 b = make_uint4((sortData[0] >> (startBit + ibit)) & 0x3, (sortData[1] >> (startBit + ibit)) & 0x3,
							 (sortData[2] >> (startBit + ibit)) & 0x3, (sortData[3] >> (startBit + ibit)) & 0x3);

		u32 key4;
		u32 sKeyPacked[4] = {0, 0, 0, 0};
		{
			sKeyPacked[0] |= 1 << (8 * b.x);
			sKeyPacked[1] |= 1 << (8 * b.y);
			sKeyPacked[2] |= 1 << (8 * b.z);
			sKeyPacked[3] |= 1 << (8 * b.w);

			key4 = sKeyPacked[0] + sKeyPacked[1] + sKeyPacked[2] + sKeyPacked[3];
		}

		u32 rankPacked;
		u32 sumPacked;
		{
			rankPacked = localPrefixSum(key4, lIdx, &sumPacked, ldsSortData, WG_SIZE);
		}

		GROUP_LDS_BARRIER;

		u32 newOffset[4] = {0, 0, 0, 0};
		{
			u32 sumScanned = bit8Scan(sumPacked);

			u32 scannedKeys[4];
			scannedKeys[0] = 1 << (8 * b.x);
			scannedKeys[1] = 1 << (8 * b.y);
			scannedKeys[2] = 1 << (8 * b.z);
			scannedKeys[3] = 1 << (8 * b.w);
			{  //	4 scans at once
				u32 sum4 = 0;
				for (int ie = 0; ie < 4; ie++)
				{
					u32 tmp = scannedKeys[ie];
					scannedKeys[ie] = sum4;
					sum4 += tmp;
				}
			}

			{
				u32 sumPlusRank = sumScanned + rankPacked;
				{
					u32 ie = b.x;
					scannedKeys[0] += sumPlusRank;
					newOffset[0] = unpack4Key(scannedKeys[0], ie);
				}
				{
					u32 ie = b.y;
					scannedKeys[1] += sumPlusRank;
					newOffset[1] = unpack4Key(scannedKeys[1], ie);
				}
				{
					u32 ie = b.z;
					scannedKeys[2] += sumPlusRank;
					newOffset[2] = unpack4Key(scannedKeys[2], ie);
				}
				{
					u32 ie = b.w;
					scannedKeys[3] += sumPlusRank;
					newOffset[3] = unpack4Key(scannedKeys[3], ie);
				}
			}
		}

		GROUP_LDS_BARRIER;

		{
			ldsSortData[newOffset[0]] = sortData[0];
			ldsSortData[newOffset[1]] = sortData[1];
			ldsSortData[newOffset[2]] = sortData[2];
			ldsSortData[newOffset[3]] = sortData[3];

			ldsSortVal[newOffset[0]] = sortVal[0];
			ldsSortVal[newOffset[1]] = sortVal[1];
			ldsSortVal[newOffset[2]] = sortVal[2];
			ldsSortVal[newOffset[3]] = sortVal[3];

			GROUP_LDS_BARRIER;

			u32 dstAddr = 4 * lIdx;
			sortData[0] = ldsSortData[dstAddr + 0];
			sortData[1] = ldsSortData[dstAddr + 1];
			sortData[2] = ldsSortData[dstAddr + 2];
			sortData[3] = ldsSortData[dstAddr + 3];

			sortVal[0] = ldsSortVal[dstAddr + 0];
			sortVal[1] = ldsSortVal[dstAddr + 1];
			sortVal[2] = ldsSortVal[dstAddr + 2];
			sortVal[3] = ldsSortVal[dstAddr + 3];

			GROUP_LDS_BARRIER;
		}
	}
}

__global__ void sortAndScatterSortDataKernel(const SortDataCL* __restrict__ gSrc, const u32* rHistogram,
											 SortDataCL* __restrict__ gDst, int4 cb, const int* gN, int skipAtMost)
{
	if (gN && *gN <= skipAtMost)
		return;
	cb = deviceCount(cb, gN);
	//	The original declares ldsSortData as `int` here and `u32` in the
	//	key-only kernel; the port keeps it unsigned and casts at the boundary,
	//	which is bit-identical for the shifts and comparisons involved.
	__shared__ u32 ldsSortData[WG_SIZE * ELEMENTS_PER_WORK_ITEM + 16];
	__shared__ int ldsSortVal[WG_SIZE * ELEMENTS_PER_WORK_ITEM + 16];
	__shared__ u32 localHistogramToCarry[NUM_BUCKET];
	__shared__ u32 localHistogram[NUM_BUCKET * 2];

	u32 lIdx = GET_LOCAL_IDX;
	u32 wgIdx = GET_GROUP_IDX;

	const int n = cb.x;
	const int nWGs = cb.y;
	const int startBit = cb.z;
	const int nBlocksPerWG = cb.w;

	if (lIdx < (NUM_BUCKET))
	{
		localHistogramToCarry[lIdx] = rHistogram[lIdx * nWGs + wgIdx];
	}

	GROUP_LDS_BARRIER;

	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;

	int nBlocks = n / blockSize - nBlocksPerWG * wgIdx;

	int addr = blockSize * nBlocksPerWG * wgIdx + ELEMENTS_PER_WORK_ITEM * lIdx;

	for (int iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++, addr += blockSize)
	{
		u32 myHistogram = 0;

		u32 sortData[ELEMENTS_PER_WORK_ITEM];
		int sortVal[ELEMENTS_PER_WORK_ITEM];

		for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
		{
			sortData[i] = gSrc[addr + i].m_key;
			sortVal[i] = (int)gSrc[addr + i].m_value;
		}

		sort4Bits1KeyValue(sortData, sortVal, startBit, lIdx, ldsSortData, ldsSortVal);

		u32 keys[ELEMENTS_PER_WORK_ITEM];
		for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
			keys[i] = (sortData[i] >> startBit) & 0xf;

		{  //	create histogram
			u32 setIdx = lIdx / 16;
			if (lIdx < NUM_BUCKET)
			{
				localHistogram[lIdx] = 0;
			}
			ldsSortData[lIdx] = 0;
			GROUP_LDS_BARRIER;

			for (int i = 0; i < ELEMENTS_PER_WORK_ITEM; i++)
				atomicAdd(&SET_HISTOGRAM(setIdx, keys[i]), 1u);

			GROUP_LDS_BARRIER;

			if (lIdx < NUM_BUCKET)
			{
				u32 sum = 0;
				for (int i = 0; i < WG_SIZE / 16; i++)
				{
					sum += SET_HISTOGRAM(i, lIdx);
				}
				myHistogram = sum;
				localHistogram[NUM_BUCKET + lIdx] = sum;
			}
			GROUP_LDS_BARRIER;

			scanLocalHistogram(localHistogram, lIdx);
			GROUP_LDS_BARRIER;
		}

		{
			for (int ie = 0; ie < ELEMENTS_PER_WORK_ITEM; ie++)
			{
				int dataIdx = ELEMENTS_PER_WORK_ITEM * lIdx + ie;
				int binIdx = keys[ie];
				int groupOffset = localHistogramToCarry[binIdx];
				int myIdx = dataIdx - localHistogram[NUM_BUCKET + binIdx];
				if ((groupOffset + myIdx) < n)
				{
					gDst[groupOffset + myIdx].m_key = sortData[ie];
					gDst[groupOffset + myIdx].m_value = (u32)sortVal[ie];
				}
			}
		}

		GROUP_LDS_BARRIER;

		if (lIdx < NUM_BUCKET)
		{
			localHistogramToCarry[lIdx] += myHistogram;
		}
		GROUP_LDS_BARRIER;
	}
}

//	Reference implementations: work item 0 of each group does everything.
__global__ void sortAndScatterSortDataKernelSerial(const SortDataCL* __restrict__ gSrc, const u32* rHistogram,
												   SortDataCL* __restrict__ gDst, int4 cb)
{
	u32 realLocalIdx = GET_LOCAL_IDX;
	u32 wgIdx = GET_GROUP_IDX;
	const int startBit = cb.z;
	const int n = cb.x;
	const int nWGs = cb.y;
	const int nBlocksPerWG = cb.w;

	int counter[NUM_BUCKET];

	if (realLocalIdx > 0)
		return;

	for (int c = 0; c < NUM_BUCKET; c++)
		counter[c] = 0;

	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;

	int nBlocks = (n) / blockSize - nBlocksPerWG * wgIdx;

	for (int iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++)
	{
		for (int lIdx = 0; lIdx < WG_SIZE; lIdx++)
		{
			int addr2 = iblock * blockSize + blockSize * nBlocksPerWG * wgIdx + ELEMENTS_PER_WORK_ITEM * lIdx;

			for (int j = 0; j < ELEMENTS_PER_WORK_ITEM; j++)
			{
				int i = addr2 + j;
				if (i < n)
				{
					int tableIdx;
					tableIdx = (gSrc[i].m_key >> startBit) & 0xf;  //0xf = NUM_TABLES-1
					gDst[rHistogram[tableIdx * nWGs + wgIdx] + counter[tableIdx]] = gSrc[i];
					counter[tableIdx]++;
				}
			}
		}
	}
}

__global__ void sortAndScatterKernelSerial(const u32* __restrict__ gSrc, const u32* rHistogram,
										   u32* __restrict__ gDst, int4 cb)
{
	u32 realLocalIdx = GET_LOCAL_IDX;
	u32 wgIdx = GET_GROUP_IDX;
	const int startBit = cb.z;
	const int n = cb.x;
	const int nWGs = cb.y;
	const int nBlocksPerWG = cb.w;

	int counter[NUM_BUCKET];

	if (realLocalIdx > 0)
		return;

	for (int c = 0; c < NUM_BUCKET; c++)
		counter[c] = 0;

	const int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;

	int nBlocks = (n) / blockSize - nBlocksPerWG * wgIdx;

	for (int iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++)
	{
		for (int lIdx = 0; lIdx < WG_SIZE; lIdx++)
		{
			int addr2 = iblock * blockSize + blockSize * nBlocksPerWG * wgIdx + ELEMENTS_PER_WORK_ITEM * lIdx;

			for (int j = 0; j < ELEMENTS_PER_WORK_ITEM; j++)
			{
				int i = addr2 + j;
				if (i < n)
				{
					int tableIdx;
					tableIdx = (gSrc[i] >> startBit) & 0xf;  //0xf = NUM_TABLES-1
					gDst[rHistogram[tableIdx * nWGs + wgIdx] + counter[tableIdx]] = gSrc[i];
					counter[tableIdx]++;
				}
			}
		}
	}
}

}  // namespace

void StreamCountKernel(int blocks, int blockSize, const unsigned int* gSrc, unsigned int* histogramOut,
					   int4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_RADIX_WG_SIZE);
	B4_LAUNCH_COOP(streamCountKernel, blocks, blockSize, 0, stream)(gSrc, histogramOut, cb);
}

void StreamCountSortDataKernel(int blocks, int blockSize, const SortDataCL* gSrc, unsigned int* histogramOut,
							   int4 cb, cudaStream_t stream, const int* gN, int skipAtMost)
{
	assert(blockSize == B4_RADIX_WG_SIZE);
	B4_LAUNCH_COOP(streamCountSortDataKernel, blocks, blockSize, 0, stream)(gSrc, histogramOut, cb, gN, skipAtMost);
}

void PrefixScanKernel(int blocks, int blockSize, unsigned int* wHistogram1, int4 cb, cudaStream_t stream,
					  const int* gN, int skipAtMost)
{
	assert(blockSize == B4_RADIX_PREFIX_SCAN_WG_SIZE);
	B4_LAUNCH_COOP(prefixScanKernel, blocks, blockSize, 0, stream)(wHistogram1, cb, gN, skipAtMost);
}

void SortAndScatterKernel(int blocks, int blockSize, const unsigned int* gSrc, const unsigned int* rHistogram,
						  unsigned int* gDst, int4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_RADIX_WG_SIZE);
	B4_LAUNCH_COOP(sortAndScatterKernel, blocks, blockSize, 0, stream)(gSrc, rHistogram, gDst, cb);
}

void SortAndScatterSortDataKernel(int blocks, int blockSize, const SortDataCL* gSrc, const unsigned int* rHistogram,
								  SortDataCL* gDst, int4 cb, cudaStream_t stream, const int* gN, int skipAtMost)
{
	assert(blockSize == B4_RADIX_WG_SIZE);
	B4_LAUNCH_COOP(sortAndScatterSortDataKernel, blocks, blockSize, 0, stream)(gSrc, rHistogram, gDst, cb, gN, skipAtMost);
}

namespace
{
//	A block sort of up to THREADS * ITEMS entries, by the first THREADS threads.
template <int THREADS, int ITEMS>
struct BlockSort
{
	typedef cub::BlockRadixSort<u32, THREADS, ITEMS, u32> Sort;
	typedef typename Sort::TempStorage TempStorage;

	static __device__ void run(TempStorage& temp, SortDataCL* data, int n, int sortBits)
	{
		u32 keys[ITEMS];
		u32 values[ITEMS];
		for (int i = 0; i < ITEMS; ++i)
		{
			const int j = threadIdx.x * ITEMS + i;
			keys[i] = j < n ? data[j].m_key : 0xffffffffu;  // (after the real ones, which the sort keeps)
			values[i] = j < n ? data[j].m_value : 0xffffffffu;
		}
		Sort(temp).Sort(keys, values, 0, sortBits);
		for (int i = 0; i < ITEMS; ++i)
		{
			const int j = threadIdx.x * ITEMS + i;
			if (j < n)
			{
				data[j].m_key = keys[i];
				data[j].m_value = values[i];
			}
		}
	}
};

//	The smallest block for the count: the other threads leave (and so leave the
//	barriers).
__global__ void __launch_bounds__(512) blockSortDataKernel(SortDataCL* data, int n, const int* gN, int sortBits,
														   int skipAbove)
{
	__shared__ union
	{
		BlockSort<128, 8>::TempStorage smallStorage;
		BlockSort<256, 16>::TempStorage medium;
		BlockSort<512, 16>::TempStorage large;
	} temp;
	if (gN)
	{
		if (*gN > skipAbove)
			return;  // (sorted by the passes: b4_RadixSort32CUDA::executeMostlySmall)
		n = min(*gN, n);
	}
	if (n <= 1)
		return;
	if (n <= 128 * 8)
	{
		if (threadIdx.x < 128)
			BlockSort<128, 8>::run(temp.smallStorage, data, n, sortBits);
	}
	else if (n <= 256 * 16)
	{
		if (threadIdx.x < 256)
			BlockSort<256, 16>::run(temp.medium, data, n, sortBits);
	}
	else
		BlockSort<512, 16>::run(temp.large, data, min(n, B4_RADIX_BLOCK_SORT_MAX), sortBits);
}
}  // namespace

void BlockSortDataKernel(SortDataCL* data, int n, const int* gN, int sortBits, cudaStream_t stream, int skipAbove)
{
#ifdef __EMSCRIPTEN__
	(void)stream;
	if (gN)
	{
		if (*gN > skipAbove)
			return;
		if (*gN < n)
			n = *gN;
	}
	if (n <= 1)
		return;
	if (n > B4_RADIX_BLOCK_SORT_MAX)
		n = B4_RADIX_BLOCK_SORT_MAX;
	static SortDataCL scratch[B4_RADIX_BLOCK_SORT_MAX];
	SortDataCL* src = data;
	SortDataCL* dst = scratch;
	int passes = 0;
	for (int bit = 0; bit < sortBits; bit += 8)
	{
		int count[256] = {};
		for (int i = 0; i < n; ++i)
			count[(src[i].m_key >> bit) & 255u]++;
		int sum = 0;
		for (int b = 0; b < 256; ++b)
		{
			const int c = count[b];
			count[b] = sum;
			sum += c;
		}
		for (int i = 0; i < n; ++i)
			dst[count[(src[i].m_key >> bit) & 255u]++] = src[i];
		SortDataCL* tmp = src;
		src = dst;
		dst = tmp;
		++passes;
	}
	if (passes & 1)
		for (int i = 0; i < n; ++i)
			data[i] = src[i];
	return;
#else
	B4_LAUNCH_COOP(blockSortDataKernel, 1, 512, 0, stream)(data, n, gN, sortBits, skipAbove);
#endif
}

void PadSortDataKernel(SortDataCL* data, const int* gN, int capacity, cudaStream_t stream)
{
	B4_LAUNCH(padSortDataKernel, 1, ELEMENTS_PER_WORK_ITEM * WG_SIZE, 0, stream)(data, gN, capacity);
}

void SortAndScatterKernelSerial(int blocks, int blockSize, const unsigned int* gSrc, const unsigned int* rHistogram,
								unsigned int* gDst, int4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_RADIX_WG_SIZE);
	B4_LAUNCH(sortAndScatterKernelSerial, blocks, blockSize, 0, stream)(gSrc, rHistogram, gDst, cb);
}

void SortAndScatterSortDataKernelSerial(int blocks, int blockSize, const SortDataCL* gSrc, const unsigned int* rHistogram,
										SortDataCL* gDst, int4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_RADIX_WG_SIZE);
	B4_LAUNCH(sortAndScatterSortDataKernelSerial, blocks, blockSize, 0, stream)(gSrc, rHistogram, gDst, cb);
}

}  // namespace b4_cuda
