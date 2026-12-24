// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_FillCL.cpp
*/
#include "bullet4/parallel/fill_cuda.h"

#include "bullet4/parallel/kernels/fill_kernels_cuda.h"

//	FillKernels.cl declares reqd_work_group_size(64,1,1).
#define B4_FILL_WG_SIZE 64

static int b4_FillNumBlocks(int n) { return (n + B4_FILL_WG_SIZE - 1) / B4_FILL_WG_SIZE; }

b4_FillCUDA::b4_FillCUDA(cudaStream_t stream) : m_stream(stream) {}

void b4_FillCUDA::execute(b4_CudaArray<int>& src, const int value, int n, int offset)
{
	b4_Assert(n > 0);
	if (n <= 0) return;
	b4_cuda::FillIntKernel(b4_FillNumBlocks(n), B4_FILL_WG_SIZE, src.getDeviceBuffer(), n, value, offset, m_stream);
}

void b4_FillCUDA::execute(b4_CudaArray<b4_cuInt2>& src, const b4_cuInt2& value, int n, int offset)
{
	b4_Assert(n > 0);
	if (n <= 0) return;
	int2 v;
	v.x = value.x;
	v.y = value.y;
	b4_cuda::FillInt2Kernel(b4_FillNumBlocks(n), B4_FILL_WG_SIZE, (int2*)src.getDeviceBuffer(), n, v, offset,
						   m_stream);
}

void b4_FillCUDA::execute(b4_CudaArray<float>& src, const float value, int n, int offset)
{
	b4_Assert(n > 0);
	if (n <= 0) return;
	b4_cuda::FillFloatKernel(b4_FillNumBlocks(n), B4_FILL_WG_SIZE, src.getDeviceBuffer(), n, value, offset, m_stream);
}

void b4_FillCUDA::execute(b4_CudaArray<unsigned int>& src, const unsigned int value, int n, int offset)
{
	b4_Assert(n > 0);
	if (n <= 0) return;
	b4_cuda::FillUnsignedIntKernel(b4_FillNumBlocks(n), B4_FILL_WG_SIZE, src.getDeviceBuffer(), n, value, offset,
								  m_stream);
}

void b4_FillCUDA::executeHost(b4_AlignedObjectArray<b4_cuInt2>& src, const b4_cuInt2& value, int n, int offset)
{
	for (int i = 0; i < n; i++)
	{
		src[i + offset] = value;
	}
}

void b4_FillCUDA::executeHost(b4_AlignedObjectArray<int>& src, const int value, int n, int offset)
{
	for (int i = 0; i < n; i++)
	{
		src[i + offset] = value;
	}
}
