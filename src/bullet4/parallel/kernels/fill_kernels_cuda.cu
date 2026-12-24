// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/FillKernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#include "fill_kernels_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
#define GET_GLOBAL_IDX (int)(blockIdx.x * blockDim.x + threadIdx.x)

__global__ void fillIntKernel(int* dstInt, int num_elements, int value, const int offset)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < num_elements)
	{
		dstInt[offset + gIdx] = value;
	}
}

__global__ void fillFloatKernel(float* dstFloat, int num_elements, float value, const int offset)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < num_elements)
	{
		dstFloat[offset + gIdx] = value;
	}
}

__global__ void fillUnsignedIntKernel(unsigned int* dstInt, const int num, const unsigned int value, const int offset)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < num)
	{
		dstInt[offset + gIdx] = value;
	}
}

__global__ void fillInt2Kernel(int2* dstInt2, const int num, const int2 value, const int offset)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < num)
	{
		dstInt2[gIdx + offset] = make_int2(value.x, value.y);
	}
}

__global__ void fillInt4Kernel(int4* dstInt4, const int num, const int4 value, const int offset)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < num)
	{
		dstInt4[offset + gIdx] = value;
	}
}

#undef GET_GLOBAL_IDX

}  // namespace

void FillIntKernel(int blocks, int blockSize, int* dstInt, int num_elements, int value, int offset, cudaStream_t stream)
{
	B4_LAUNCH(fillIntKernel, blocks, blockSize, 0, stream)(dstInt, num_elements, value, offset);
}

void FillFloatKernel(int blocks, int blockSize, float* dstFloat, int num_elements, float value, int offset, cudaStream_t stream)
{
	B4_LAUNCH(fillFloatKernel, blocks, blockSize, 0, stream)(dstFloat, num_elements, value, offset);
}

void FillUnsignedIntKernel(int blocks, int blockSize, unsigned int* dstInt, int num, unsigned int value, int offset, cudaStream_t stream)
{
	B4_LAUNCH(fillUnsignedIntKernel, blocks, blockSize, 0, stream)(dstInt, num, value, offset);
}

void FillInt2Kernel(int blocks, int blockSize, int2* dstInt2, int num, int2 value, int offset, cudaStream_t stream)
{
	B4_LAUNCH(fillInt2Kernel, blocks, blockSize, 0, stream)(dstInt2, num, value, offset);
}

void FillInt4Kernel(int blocks, int blockSize, int4* dstInt4, int num, int4 value, int offset, cudaStream_t stream)
{
	B4_LAUNCH(fillInt4Kernel, blocks, blockSize, 0, stream)(dstInt4, num, value, offset);
}

}  // namespace b4_cuda
