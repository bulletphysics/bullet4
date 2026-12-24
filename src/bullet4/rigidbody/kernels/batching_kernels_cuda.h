// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/batchingKernels.cl
Originally written by Takahiro Harada (AMD) / Erwin Coumans.

PORTING NOTE
------------
CreateBatches distributes work across the group using LDS atomics with no
ordering between them, so which constraint lands in which batch depends on the
order work items happen to run. The port is faithful to the original, but that
means its output is not reproducible between (or within) back-ends; the tests
check the batching invariants rather than diffing the buffers.
*/
#ifndef B4_BATCHING_KERNELS_CUDA_H
#define B4_BATCHING_KERNELS_CUDA_H

#include "bullet4/shared/contact4_data.h"

namespace b4_cuda
{
//	batchingKernels.cl: #define WG_SIZE 64
const int B4_BATCHING_WG_SIZE = 64;

void CreateBatches(int blocks, int blockSize, const b4_cuContact4Data* gConstraints, b4_cuContact4Data* gConstraintsOut,
				   const unsigned int* gN, const unsigned int* gStart, int* batchSizes, int staticIdx,
				   cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_BATCHING_KERNELS_CUDA_H
