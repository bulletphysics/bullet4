// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_PrefixScanFloat4CL.cpp
*/
#include "bullet4/parallel/prefix_scan_float4_cuda.h"

#include "bullet4/parallel/kernels/prefix_scan_float4_kernels_cuda.h"

b4_PrefixScanFloat4CUDA::b4_PrefixScanFloat4CUDA(cudaStream_t stream, int size) : m_stream(stream)
{
	m_workBuffer = new b4_CudaArray<b4_Vector3>(stream, size);
}

b4_PrefixScanFloat4CUDA::~b4_PrefixScanFloat4CUDA() { delete m_workBuffer; }

template <class T>
static T b4_NextPowerOf2(T n)
{
	n -= 1;
	for (int i = 0; i < (int)(sizeof(T) * 8); i++)
		n = n | (n >> i);
	return n + 1;
}

void b4_PrefixScanFloat4CUDA::execute(b4_CudaArray<b4_Vector3>& src, b4_CudaArray<b4_Vector3>& dst, int n, b4_Vector3* sum)
{
	const unsigned int numBlocks = (const unsigned int)((n + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2));

	dst.resize(src.size());
	m_workBuffer->resize(src.size());

	uint4 constBuffer;
	constBuffer.x = n;
	constBuffer.y = numBlocks;
	constBuffer.z = (unsigned int)b4_NextPowerOf2(numBlocks);
	constBuffer.w = 0;

	//	b4_Vector3 and CUDA's float4 are the same sixteen bytes; this kernel file
	//	predates the b4_cuFloat4 shim and uses the native type.
	float4* dstPtr = (float4*)dst.getDeviceBuffer();
	float4* srcPtr = (float4*)src.getDeviceBuffer();
	float4* workPtr = (float4*)m_workBuffer->getDeviceBuffer();

	b4_cuda::LocalScanKernelFloat4(numBlocks, BLOCK_SIZE, dstPtr, srcPtr, workPtr, constBuffer, m_stream);

	b4_cuda::TopLevelScanKernelFloat4(1, BLOCK_SIZE, workPtr, constBuffer, m_stream);

	if (numBlocks > 1)
	{
		b4_cuda::AddOffsetKernelFloat4(numBlocks - 1, BLOCK_SIZE, dstPtr, workPtr, constBuffer, m_stream);
	}

	if (sum)
	{
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		dst.copyToHostPointer(sum, 1, n - 1, true);
	}
}

void b4_PrefixScanFloat4CUDA::executeHost(b4_AlignedObjectArray<b4_Vector3>& src, b4_AlignedObjectArray<b4_Vector3>& dst,
										 int n, b4_Vector3* sum)
{
	b4_Vector3 s = b4_MakeVector3(0, 0, 0);
	//if( data->m_option == EXCLUSIVE )
	{
		for (int i = 0; i < n; i++)
		{
			dst[i] = s;
			s += src[i];
		}
	}

	if (sum)
	{
		*sum = dst[n - 1];
	}
}
