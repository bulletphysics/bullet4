// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/BoundSearchKernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#ifndef B4_BOUND_SEARCH_KERNELS_CUDA_H
#define B4_BOUND_SEARCH_KERNELS_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
//	Matches `SortData` in BoundSearchKernels.cl and b4_SortData on the host side.
struct SortData
{
	unsigned int m_key;
	unsigned int m_value;
};

void SearchSortDataLowerKernel(int blocks, int blockSize, const SortData* src, unsigned int* dst,
							   unsigned int nSrc, unsigned int nDst, cudaStream_t stream = 0, const int* gCount = 0);
void SearchSortDataUpperKernel(int blocks, int blockSize, const SortData* src, unsigned int* dst,
							   unsigned int nSrc, unsigned int nDst, cudaStream_t stream = 0, const int* gCount = 0);
void SubtractKernel(int blocks, int blockSize, const unsigned int* A, const unsigned int* B, unsigned int* C,
					unsigned int nSrc, unsigned int nDst, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_BOUND_SEARCH_KERNELS_CUDA_H
