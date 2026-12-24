// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/FillKernels.cl
Originally written by Takahiro Harada (AMD), 2012.

Each launcher mirrors the OpenCL kernel's signature one-for-one; `blocks` and
`blockSize` correspond to globalWorkSize/localWorkSize and localWorkSize.
*/
#ifndef B4_FILL_KERNELS_CUDA_H
#define B4_FILL_KERNELS_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
void FillIntKernel(int blocks, int blockSize, int* dstInt, int num_elements, int value, int offset,
				   cudaStream_t stream = 0);
void FillFloatKernel(int blocks, int blockSize, float* dstFloat, int num_elements, float value, int offset,
					 cudaStream_t stream = 0);
void FillUnsignedIntKernel(int blocks, int blockSize, unsigned int* dstInt, int num, unsigned int value, int offset,
						   cudaStream_t stream = 0);
void FillInt2Kernel(int blocks, int blockSize, int2* dstInt2, int num, int2 value, int offset,
					cudaStream_t stream = 0);
void FillInt4Kernel(int blocks, int blockSize, int4* dstInt4, int num, int4 value, int offset,
					cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_FILL_KERNELS_CUDA_H
