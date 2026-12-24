// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/BoundSearchKernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#include "bound_search_kernels_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
typedef unsigned int u32;
#define GET_GLOBAL_IDX (int)(blockIdx.x * blockDim.x + threadIdx.x)

__global__ void searchSortDataLowerKernel(const SortData* src, u32* dst, unsigned int nSrc, unsigned int nDst, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nSrc = (unsigned int)*gCount;

	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nSrc)
	{
		SortData first; first.m_key = (u32)(-1); first.m_value = (u32)(-1);
		SortData end; end.m_key = nDst; end.m_value = nDst;

		SortData iData = (gIdx == 0) ? first : src[gIdx - 1];
		SortData jData = (gIdx == nSrc) ? end : src[gIdx];

		if (iData.m_key != jData.m_key)
		{
			u32 k = jData.m_key;
			{
				dst[k] = gIdx;
			}
		}
	}
}

__global__ void searchSortDataUpperKernel(const SortData* src, u32* dst, unsigned int nSrc, unsigned int nDst, const int* gCount)
{
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps - a CUDA graph bakes them in - and the real count is read from
	//	device memory here. See b4_CudaGraphRegionCUDA.
	if (gCount)
		nSrc = (unsigned int)*gCount;

	int gIdx = GET_GLOBAL_IDX + 1;

	if (gIdx < nSrc + 1)
	{
		//	The original .cl also declares an unused `first` here; dropped.
		SortData end; end.m_key = nDst; end.m_value = nDst;

		SortData iData = src[gIdx - 1];
		SortData jData = (gIdx == nSrc) ? end : src[gIdx];

		if (iData.m_key != jData.m_key)
		{
			u32 k = iData.m_key;
			{
				dst[k] = gIdx;
			}
		}
	}
}

__global__ void subtractKernel(const u32* A, const u32* B, u32* C, unsigned int nSrc, unsigned int nDst)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < nDst)
	{
		C[gIdx] = A[gIdx] - B[gIdx];
	}
}

#undef GET_GLOBAL_IDX

}  // namespace

void SearchSortDataLowerKernel(int blocks, int blockSize, const SortData* src, unsigned int* dst,
							   unsigned int nSrc, unsigned int nDst, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(searchSortDataLowerKernel, blocks, blockSize, 0, stream)(src, dst, nSrc, nDst, gCount);
}

void SearchSortDataUpperKernel(int blocks, int blockSize, const SortData* src, unsigned int* dst,
							   unsigned int nSrc, unsigned int nDst, cudaStream_t stream, const int* gCount)
{
	B4_LAUNCH(searchSortDataUpperKernel, blocks, blockSize, 0, stream)(src, dst, nSrc, nDst, gCount);
}

void SubtractKernel(int blocks, int blockSize, const unsigned int* A, const unsigned int* B, unsigned int* C,
					unsigned int nSrc, unsigned int nDst, cudaStream_t stream)
{
	B4_LAUNCH(subtractKernel, blocks, blockSize, 0, stream)(A, B, C, nSrc, nDst);
}

}  // namespace b4_cuda
