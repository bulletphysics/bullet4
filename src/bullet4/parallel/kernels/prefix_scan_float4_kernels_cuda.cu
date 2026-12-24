// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/PrefixScanFloat4Kernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#include <cassert>

#include "prefix_scan_float4_kernels_cuda.h"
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

#define WG_SIZE B4_PREFIX_SCAN_FLOAT4_WG_SIZE

//	CUDA has no arithmetic on float4; OpenCL does. This gives the .cl source
//	the same component-wise meaning.
__device__ __forceinline__ float4& operator+=(float4& a, const float4& b)
{
	a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
	return a;
}

__device__ float4 scanExclusiveFloat4(float4* data, u32 n, int lIdx, int lSize)
{
	float4 blocksum = make_float4(0.f, 0.f, 0.f, 0.f);
	int offset = 1;
	for (int nActive = n >> 1; nActive > 0; nActive >>= 1, offset <<= 1)
	{
		GROUP_LDS_BARRIER;
		for (int iIdx = lIdx; iIdx < nActive; iIdx += lSize)
		{
			int ai = offset * (2 * iIdx + 1) - 1;
			int bi = offset * (2 * iIdx + 2) - 1;
			data[bi] += data[ai];
		}
	}

	GROUP_LDS_BARRIER;

	if (lIdx == 0)
	{
		blocksum = data[n - 1];
		data[n - 1] = make_float4(0.f, 0.f, 0.f, 0.f);
	}

	GROUP_LDS_BARRIER;

	offset >>= 1;
	for (int nActive = 1; nActive < n; nActive <<= 1, offset >>= 1)
	{
		GROUP_LDS_BARRIER;
		for (int iIdx = lIdx; iIdx < nActive; iIdx += lSize)
		{
			int ai = offset * (2 * iIdx + 1) - 1;
			int bi = offset * (2 * iIdx + 2) - 1;
			float4 temp = data[ai];
			data[ai] = data[bi];
			data[bi] += temp;
		}
	}
	GROUP_LDS_BARRIER;

	return blocksum;
}

__global__ void localScanKernel(float4* dst, const float4* src, float4* sumBuffer, uint4 cb)
{
	__shared__ float4 ldsData[WG_SIZE * 2];

	int gIdx = GET_GLOBAL_IDX;
	int lIdx = GET_LOCAL_IDX;

	const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
	ldsData[2 * lIdx] = (2 * gIdx < cb.x) ? src[2 * gIdx] : zero;
	ldsData[2 * lIdx + 1] = (2 * gIdx + 1 < cb.x) ? src[2 * gIdx + 1] : zero;

	float4 sum = scanExclusiveFloat4(ldsData, WG_SIZE * 2, GET_LOCAL_IDX, GET_GROUP_SIZE);

	if (lIdx == 0)
		sumBuffer[GET_GROUP_IDX] = sum;

	if ((2 * gIdx) < cb.x)
	{
		dst[2 * gIdx] = ldsData[2 * lIdx];
	}
	if ((2 * gIdx + 1) < cb.x)
	{
		dst[2 * gIdx + 1] = ldsData[2 * lIdx + 1];
	}
}

__global__ void addOffsetKernel(float4* dst, const float4* blockSum, uint4 cb)
{
	const u32 blockSize = WG_SIZE * 2;

	int myIdx = GET_GROUP_IDX + 1;
	int lIdx = GET_LOCAL_IDX;

	float4 iBlockSum = blockSum[myIdx];

	int endValue = min((u32)((myIdx + 1) * blockSize), cb.x);
	for (int i = myIdx * blockSize + lIdx; i < endValue; i += GET_GROUP_SIZE)
	{
		dst[i] += iBlockSum;
	}
}

__global__ void topLevelScanKernel(float4* dst, uint4 cb)
{
	__shared__ float4 ldsData[B4_PREFIX_SCAN_FLOAT4_MAX_SCAN_BLOCKS];
	int gIdx = GET_GLOBAL_IDX;
	int lIdx = GET_LOCAL_IDX;
	int lSize = GET_GROUP_SIZE;

	const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
	for (int i = lIdx; i < cb.z; i += lSize)
	{
		ldsData[i] = (i < cb.y) ? dst[i] : zero;
	}

	GROUP_LDS_BARRIER;

	float4 sum = scanExclusiveFloat4(ldsData, cb.z, GET_LOCAL_IDX, GET_GROUP_SIZE);

	for (int i = lIdx; i < cb.y; i += lSize)
	{
		dst[i] = ldsData[i];
	}

	if (gIdx == 0)
	{
		dst[cb.y] = sum;
	}
}

#undef WG_SIZE
#undef GROUP_LDS_BARRIER
#undef GET_GROUP_SIZE
#undef GET_GLOBAL_IDX
#undef GET_LOCAL_IDX
#undef GET_GROUP_IDX

}  // namespace

void LocalScanKernelFloat4(int blocks, int blockSize, float4* dst, const float4* src,
						   float4* sumBuffer, uint4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_PREFIX_SCAN_FLOAT4_WG_SIZE);
	B4_LAUNCH_COOP(localScanKernel, blocks, blockSize, 0, stream)(dst, src, sumBuffer, cb);
}

void AddOffsetKernelFloat4(int blocks, int blockSize, float4* dst, const float4* blockSum,
						   uint4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_PREFIX_SCAN_FLOAT4_WG_SIZE);
	B4_LAUNCH(addOffsetKernel, blocks, blockSize, 0, stream)(dst, blockSum, cb);
}

void TopLevelScanKernelFloat4(int blocks, int blockSize, float4* dst, uint4 cb, cudaStream_t stream)
{
	assert(blockSize == B4_PREFIX_SCAN_FLOAT4_WG_SIZE);
	B4_LAUNCH_COOP(topLevelScanKernel, blocks, blockSize, 0, stream)(dst, cb);
}

}  // namespace b4_cuda
