// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/batchingKernelsNew.cl
Originally written by Takahiro Harada (AMD) / Erwin Coumans.
*/
#ifndef B4_BATCHING_KERNELS_NEW_CUDA_H
#define B4_BATCHING_KERNELS_NEW_CUDA_H

#include "bullet4/shared/contact4_data.h"

namespace b4_cuda
{
//	batchingKernelsNew.cl: #define WG_SIZE 64
const int B4_BATCHING_NEW_WG_SIZE = 64;

void CreateBatchesBruteForce(int blocks, int blockSize, b4_cuContact4Data* gConstraints, const unsigned int* gN,
							 const unsigned int* gStart, int staticIdx, cudaStream_t stream = 0);

void CreateBatchesNew(int blocks, int blockSize, b4_cuContact4Data* gConstraints, const unsigned int* gN,
					  const unsigned int* gStart, int* batchSizes, int staticIdx, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_BATCHING_KERNELS_NEW_CUDA_H
