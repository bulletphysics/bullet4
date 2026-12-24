// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/PrefixScanFloat4Kernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#ifndef B4_PREFIX_SCAN_FLOAT4_KERNELS_CUDA_H
#define B4_PREFIX_SCAN_FLOAT4_KERNELS_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
//	PrefixScanFloat4Kernels.cl: #define WG_SIZE 128
const int B4_PREFIX_SCAN_FLOAT4_WG_SIZE = 128;
//	TopLevelScanKernel's shared scratch is a fixed 2048 float4 entries (32 KB).
const int B4_PREFIX_SCAN_FLOAT4_MAX_SCAN_BLOCKS = 2048;

//	`cb` is the uint4 constant the .cl kernels read as
//	(m_numElems, m_numBlocks, m_numScanBlocks, unused).
void LocalScanKernelFloat4(int blocks, int blockSize, float4* dst, const float4* src,
						   float4* sumBuffer, uint4 cb, cudaStream_t stream = 0);
void AddOffsetKernelFloat4(int blocks, int blockSize, float4* dst, const float4* blockSum,
						   uint4 cb, cudaStream_t stream = 0);
void TopLevelScanKernelFloat4(int blocks, int blockSize, float4* dst, uint4 cb, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_PREFIX_SCAN_FLOAT4_KERNELS_CUDA_H
