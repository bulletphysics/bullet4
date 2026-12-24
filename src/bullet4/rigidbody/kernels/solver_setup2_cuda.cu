// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solverSetup2.cl
Originally written by Takahiro Harada (AMD) / Erwin Coumans.
*/
// cub comes before any MMP header: b4_CudaMath.h defines `#define __constant const`, which breaks the
// alias template named __constant in CCCL (CUDA 13.x).
#ifdef B4_CPU
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif
#include <cub/device/device_radix_sort.cuh>

#include "solver_setup2_cuda.h"

#include <algorithm>
#include "bullet4/shared/solver_grid.h"
#include "independent_groups_cuda.cuh"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
#define GET_GLOBAL_IDX get_global_id(0)
#define WG_SIZE B4_SOLVER_WG_SIZE

//	Unused while USE_SPATIAL_BATCHING is on, kept as the .cl declares them.
__constant__ const int gridTable4x4[] = {
	0, 1, 17, 16,
	1, 2, 18, 19,
	17, 18, 32, 3,
	16, 19, 3, 34};

__constant__ const int gridTable8x8[] = {
	0, 2, 3, 16, 17, 18, 19, 1,
	66, 64, 80, 67, 82, 81, 65, 83,
	131, 144, 128, 130, 147, 129, 145, 146,
	208, 195, 194, 192, 193, 211, 210, 209,
	21, 22, 23, 5, 4, 6, 7, 20,
	86, 85, 69, 87, 70, 68, 84, 71,
	151, 133, 149, 150, 135, 148, 132, 134,
	197, 27, 214, 213, 212, 199, 198, 196};

#define USE_SPATIAL_BATCHING 1
#define USE_4x4_GRID 1

//	others
__global__ __launch_bounds__(WG_SIZE) void reorderContactKernelImpl(struct b4_cuContact4Data* in,
																	struct b4_cuContact4Data* out, b4_cuInt2* sortData,
																	b4_cuInt4 cb, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		cb.x = *gCount;

	int nContacts = cb.x;
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		int srcIdx = sortData[gIdx].y;
		out[gIdx] = in[srcIdx];
	}
}

__global__ __launch_bounds__(WG_SIZE) void setDeterminismSortDataChildShapeBImpl(struct b4_cuContact4Data* contactsIn,
																				 b4_cuInt2* sortDataOut, int nContacts, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nContacts = *gCount;

	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		b4_cuInt2 sd;
		sd.x = contactsIn[gIdx].m_childIndexB;
		sd.y = gIdx;
		sortDataOut[gIdx] = sd;
	}
}

__global__ __launch_bounds__(WG_SIZE) void setDeterminismSortDataChildShapeAImpl(struct b4_cuContact4Data* contactsIn,
																				 b4_cuInt2* sortDataInOut, int nContacts, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nContacts = *gCount;

	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		b4_cuInt2 sdIn;
		sdIn = sortDataInOut[gIdx];
		b4_cuInt2 sdOut;
		sdOut.x = contactsIn[sdIn.y].m_childIndexA;
		sdOut.y = sdIn.y;
		sortDataInOut[gIdx] = sdOut;
	}
}

__global__ __launch_bounds__(WG_SIZE) void setDeterminismSortDataBodyAImpl(struct b4_cuContact4Data* contactsIn,
																		   b4_cuInt2* sortDataInOut, int nContacts, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nContacts = *gCount;

	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		b4_cuInt2 sdIn;
		sdIn = sortDataInOut[gIdx];
		b4_cuInt2 sdOut;
		sdOut.x = contactsIn[sdIn.y].m_bodyAPtrAndSignBit;
		sdOut.y = sdIn.y;
		sortDataInOut[gIdx] = sdOut;
	}
}

//	A body field's key, mapped from its unsigned order into [0, 2 numBodies): a
//	dynamic body's index i to i, a static body's -i (above every index as unsigned,
//	larger for smaller i) to 2 numBodies - i.
__device__ __forceinline__ unsigned determinismBodyKey(int field, int numBodies)
{
	return field >= 0 ? (unsigned)field : (unsigned)(2 * numBodies + field);
}

__global__ __launch_bounds__(WG_SIZE) void setDeterminismSortDataBodiesImpl(struct b4_cuContact4Data* contactsIn,
																			b4_cuInt2* sortDataInOut, int nContacts,
																			int numBodies, int bodyB, int bodyA,
																			int shiftA, int seed, const int* gCount)
{
	if (gCount)
		nContacts = *gCount;
	const int gIdx = GET_GLOBAL_IDX;
	if (gIdx < nContacts)
	{
		const int index = seed ? gIdx : sortDataInOut[gIdx].y;
		const b4_cuContact4Data& c = contactsIn[index];
		unsigned key = 0;
		if (bodyB)
			key |= determinismBodyKey(c.m_bodyBPtrAndSignBit, numBodies);
		if (bodyA)
			key |= determinismBodyKey(c.m_bodyAPtrAndSignBit, numBodies) << shiftA;
		b4_cuInt2 sdOut;
		sdOut.x = (int)key;
		sdOut.y = index;
		sortDataInOut[gIdx] = sdOut;
	}
}

//	DeterminismSortCub's keys: (childA, childB) as unsigned, or the bodies' keys; values, the contacts' indices
//	(in the order of an earlier sort, order, if given).
__global__ void determinismKeysKernel(const struct b4_cuContact4Data* contacts, unsigned long long* keys, int* values,
									  const int* order, int n, int numBodies, int bodyBits, int children,
									  const int* gCount)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	if (i >= (gCount ? *gCount : n))
	{
		keys[i] = ~0ull;
		values[i] = i;
		return;
	}
	const int index = order ? order[i] : i;
	const b4_cuContact4Data& c = contacts[index];
	keys[i] = children ? ((unsigned long long)(unsigned)c.m_childIndexA << 32) | (unsigned)c.m_childIndexB
					   : ((unsigned long long)determinismBodyKey(c.m_bodyAPtrAndSignBit, numBodies) << bodyBits) |
							 determinismBodyKey(c.m_bodyBPtrAndSignBit, numBodies);
	values[i] = index;
}

__global__ void reorderContactsKernel(const struct b4_cuContact4Data* in, struct b4_cuContact4Data* out,
									  const int* order, int n, const int* gCount)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < (gCount ? *gCount : n))
		out[i] = in[order[i]];
}

__global__ __launch_bounds__(WG_SIZE) void setDeterminismSortDataBodyBImpl(struct b4_cuContact4Data* contactsIn,
																		   b4_cuInt2* sortDataInOut, int nContacts, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nContacts = *gCount;

	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		b4_cuInt2 sdIn;
		sdIn = sortDataInOut[gIdx];
		b4_cuInt2 sdOut;
		sdOut.x = contactsIn[sdIn.y].m_bodyBPtrAndSignBit;
		sdOut.y = sdIn.y;
		sortDataInOut[gIdx] = sdOut;
	}
}

__global__ __launch_bounds__(WG_SIZE) void setSortDataKernelImpl(struct b4_cuContact4Data* gContact, Body* gBodies,
																 b4_cuInt2* gSortDataOut, int nContacts, float scale,
																 b4_cuInt4 nSplit, int staticIdx, const int* gCount, const int* bodyGroups, int numGroups)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nContacts = *gCount;

	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nContacts)
	{
		int aPtrAndSignBit = gContact[gIdx].m_bodyAPtrAndSignBit;
		int bPtrAndSignBit = gContact[gIdx].m_bodyBPtrAndSignBit;

		int aIdx = abs(aPtrAndSignBit);
		int bIdx = abs(bPtrAndSignBit);

		bool aStatic = (aPtrAndSignBit < 0) || (aPtrAndSignBit == staticIdx);
		bool bStatic = (bPtrAndSignBit < 0) || (bPtrAndSignBit == staticIdx);
			if (bodyGroups)
			{
				gSortDataOut[gIdx] = b4_cuMakeInt2(b4_independentConstraintGroup(aIdx, bIdx, aStatic, bStatic, bodyGroups, numGroups), gIdx);
				return;
			}

#if USE_SPATIAL_BATCHING
		int idx = (aStatic) ? bIdx : aIdx;
		b4_cuFloat4 p = gBodies[idx].m_pos;
		int newIndex = b4_cuSolverGridCell(p, scale, nSplit).w;

#else  //USE_SPATIAL_BATCHING
#if USE_4x4_GRID
		int aa = aIdx & 3;
		int bb = bIdx & 3;
		if (aStatic)
			aa = bb;
		if (bStatic)
			bb = aa;

		int gridIndex = aa + bb * 4;
		int newIndex = gridTable4x4[gridIndex];
#else   //USE_4x4_GRID
		int aa = aIdx & 7;
		int bb = bIdx & 7;
		if (aStatic)
			aa = bb;
		if (bStatic)
			bb = aa;

		int gridIndex = aa + bb * 8;
		int newIndex = gridTable8x8[gridIndex];
#endif  //USE_4x4_GRID
#endif  //USE_SPATIAL_BATCHING

		gSortDataOut[gIdx].x = newIndex;
		gSortDataOut[gIdx].y = gIdx;
	}
	else
	{
		gSortDataOut[gIdx].x = 0xffffffff;
	}
}

__global__ __launch_bounds__(WG_SIZE) void copyConstraintKernelImpl(struct b4_cuContact4Data* gIn,
																	struct b4_cuContact4Data* gOut, b4_cuInt4 cb, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		cb.x = *gCount;

	int gIdx = GET_GLOBAL_IDX;
	if (gIdx < cb.x)
	{
		gOut[gIdx] = gIn[gIdx];
	}
}

}  // namespace

void ReorderContactKernel(int blocks, int blockSize, struct b4_cuContact4Data* in, struct b4_cuContact4Data* out,
						  b4_cuInt2* sortData, b4_cuInt4 cb, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(reorderContactKernelImpl, blocks, blockSize, 0, stream)(in, out, sortData, cb, gCount);
}

void SetDeterminismSortDataChildShapeB(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
									   b4_cuInt2* sortDataOut, int nContacts, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(setDeterminismSortDataChildShapeBImpl, blocks, blockSize, 0, stream)(contactsIn, sortDataOut, nContacts, gCount);
}

void SetDeterminismSortDataChildShapeA(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
									   b4_cuInt2* sortDataInOut, int nContacts, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(setDeterminismSortDataChildShapeAImpl, blocks, blockSize, 0, stream)(contactsIn, sortDataInOut, nContacts, gCount);
}

void SetDeterminismSortDataBodyA(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
								 b4_cuInt2* sortDataInOut, int nContacts, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(setDeterminismSortDataBodyAImpl, blocks, blockSize, 0, stream)(contactsIn, sortDataInOut, nContacts, gCount);
}

void SetDeterminismSortDataBodies(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
								  b4_cuInt2* sortDataInOut, int nContacts, int numBodies, bool bodyB, bool bodyA,
								  int shiftA, bool seed, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(setDeterminismSortDataBodiesImpl, blocks, blockSize, 0, stream)(contactsIn, sortDataInOut, nContacts, numBodies,
																	   bodyB ? 1 : 0, bodyA ? 1 : 0, shiftA,
																	   seed ? 1 : 0, gCount);
}

size_t DeterminismSortCub(const struct b4_cuContact4Data* contacts, unsigned long long* const keys[2],
						  int* const values[2], int n, int numBodies, int bodyBits, bool children, void* temp,
						  size_t tempBytes, cudaStream_t stream, const int* gCount)
{
	size_t needed = 0;
	cub::DeviceRadixSort::SortPairs(nullptr, needed, keys[0], keys[1], values[0], values[1], n, 0, 64, stream);
	if (!temp || n <= 0)
		return needed;
#ifdef B4_CPU
	//	Only the contacts there are, not the capacity the launches are sized by on a GPU (the rest is padding that
	//	sorts last): the count on the device is host memory here.
	if (gCount)
		n = std::min(n, *gCount);
	B4_CPU_THREAD_LIMIT(n);
#endif
	const int blocks = (n + 255) / 256;
	const int* order = nullptr;
	if (children)
	{
		B4_LAUNCH(determinismKeysKernel, blocks, 256, 0, stream)(contacts, keys[0], values[0], nullptr, n, numBodies, bodyBits,
														  1, gCount);
		cub::DeviceRadixSort::SortPairs(temp, tempBytes, keys[0], keys[1], values[0], values[1], n, 0, 64, stream);
		order = values[1];
	}
	B4_LAUNCH(determinismKeysKernel, blocks, 256, 0, stream)(contacts, keys[0], values[0], order, n, numBodies, bodyBits, 0,
													  gCount);
	cub::DeviceRadixSort::SortPairs(temp, tempBytes, keys[0], keys[1], values[0], values[1], n, 0, 2 * bodyBits,
									stream);
	return needed;
}

void ReorderContacts(const struct b4_cuContact4Data* in, struct b4_cuContact4Data* out, const int* order, int n,
					 cudaStream_t stream, const int* gCount)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gCount ? std::min(n, *gCount) : n);
#endif
	if (n > 0)
		B4_LAUNCH(reorderContactsKernel, (n + 255) / 256, 256, 0, stream)(in, out, order, n, gCount);
}

void SetDeterminismSortDataBodyB(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
								 b4_cuInt2* sortDataInOut, int nContacts, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(setDeterminismSortDataBodyBImpl, blocks, blockSize, 0, stream)(contactsIn, sortDataInOut, nContacts, gCount);
}

void SetSortDataKernel(int blocks, int blockSize, struct b4_cuContact4Data* gContact, Body* gBodies,
					   b4_cuInt2* gSortDataOut, int nContacts, float scale, b4_cuInt4 nSplit, int staticIdx,
					   cudaStream_t stream, const int* gCount, const int* bodyGroups, int numGroups)
{
	B4_LAUNCH(setSortDataKernelImpl, blocks, blockSize, 0, stream)(gContact, gBodies, gSortDataOut, nContacts, scale,
															nSplit, staticIdx, gCount, bodyGroups, numGroups);
}

void CopyConstraintKernel(int blocks, int blockSize, struct b4_cuContact4Data* gIn, struct b4_cuContact4Data* gOut,
						  b4_cuInt4 cb, cudaStream_t stream, const int* gCount)
{
#ifdef B4_CPU
	blocks = mmpCpuBlocksFor(blocks, blockSize, gCount, gCount ? *gCount : cb.x);  // (cpu/b4_CpuLaunchClamp.h)
	if (blocks <= 0)
		return;
	B4_CPU_THREAD_LIMIT(gCount ? *gCount : cb.x);
#endif
	B4_LAUNCH(copyConstraintKernelImpl, blocks, blockSize, 0, stream)(gIn, gOut, cb, gCount);
}

}  // namespace b4_cuda
