// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/PrefixScanKernels.cl
Originally written by Takahiro Harada (AMD), 2012.

The kernels require a work-group size of WG_SIZE (128); the launchers assert on
anything else rather than silently producing different results.
*/
#ifndef B4_PREFIX_SCAN_KERNELS_CUDA_H
#define B4_PREFIX_SCAN_KERNELS_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
//	PrefixScanKernels.cl: #define WG_SIZE 128
const int B4_PREFIX_SCAN_WG_SIZE = 128;
//	TopLevelScanKernel's shared scratch is a fixed 2048 entries.
const int B4_PREFIX_SCAN_MAX_SCAN_BLOCKS = 2048;

//	`cb` is the uint4 constant the .cl kernels read as
//	(m_numElems, m_numBlocks, m_numScanBlocks, unused).
void LocalScanKernel(int blocks, int blockSize, unsigned int* dst, const unsigned int* src,
					 unsigned int* sumBuffer, uint4 cb, cudaStream_t stream = 0);
void AddOffsetKernel(int blocks, int blockSize, unsigned int* dst, const unsigned int* blockSum,
					 uint4 cb, cudaStream_t stream = 0);
void TopLevelScanKernel(int blocks, int blockSize, unsigned int* dst, uint4 cb, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_PREFIX_SCAN_KERNELS_CUDA_H
