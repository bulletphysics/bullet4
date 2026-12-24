// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_PrefixScanCL.cpp
*/
#include "bullet4/parallel/prefix_scan_cuda.h"

#include "bullet4/parallel/kernels/prefix_scan_kernels_cuda.h"

b4_PrefixScanCUDA::b4_PrefixScanCUDA(cudaStream_t stream, int size) : m_stream(stream)
{
	m_workBuffer = new b4_CudaArray<unsigned int>(stream, size);
}

b4_PrefixScanCUDA::~b4_PrefixScanCUDA() { delete m_workBuffer; }

template <class T>
static T b4_NextPowerOf2(T n)
{
	n -= 1;
	for (int i = 0; i < (int)(sizeof(T) * 8); i++)
		n = n | (n >> i);
	return n + 1;
}

void b4_PrefixScanCUDA::execute(b4_CudaArray<unsigned int>& src, b4_CudaArray<unsigned int>& dst, int n,
							   unsigned int* sum)
{
	const unsigned int numBlocks = (const unsigned int)((n + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2));

	dst.resize(src.size());
#ifdef B4_CPU
	//	The CPU backend: in one pass, the same sums (of unsigned ints, in any order); the kernels' blocks of threads
	//	would run as fibers, switching at every barrier of the scan's tree.
	{
		const unsigned int* in = src.getDeviceBuffer();
		unsigned int* out = dst.getDeviceBuffer();
		unsigned int s = 0;
		for (int i = 0; i < n; i++)
		{
			const unsigned int v = in[i];  //	(src may be dst)
			out[i] = s;
			s += v;
		}
		if (sum)
			*sum = n > 0 ? out[n - 1] : 0;
		return;
	}
#endif
	// TopLevelScanKernel stores the total at [numBlocks], after the block
	// offsets. A one-element source still needs two scratch entries.
	m_workBuffer->resize(numBlocks + 1);

	uint4 constBuffer;
	constBuffer.x = n;
	constBuffer.y = numBlocks;
	constBuffer.z = (unsigned int)b4_NextPowerOf2(numBlocks);
	constBuffer.w = 0;

	b4_CudaArray<unsigned int>* srcNative = &src;
	b4_CudaArray<unsigned int>* dstNative = &dst;

	b4_cuda::LocalScanKernel(numBlocks, BLOCK_SIZE, dstNative->getDeviceBuffer(), srcNative->getDeviceBuffer(),
							m_workBuffer->getDeviceBuffer(), constBuffer, m_stream);

	b4_cuda::TopLevelScanKernel(1, BLOCK_SIZE, m_workBuffer->getDeviceBuffer(), constBuffer, m_stream);

	if (numBlocks > 1)
	{
		b4_cuda::AddOffsetKernel(numBlocks - 1, BLOCK_SIZE, dstNative->getDeviceBuffer(),
								m_workBuffer->getDeviceBuffer(), constBuffer, m_stream);
	}

	if (sum)
	{
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		dstNative->copyToHostPointer(sum, 1, n - 1, true);
	}
}

void b4_PrefixScanCUDA::executeHost(b4_AlignedObjectArray<unsigned int>& src, b4_AlignedObjectArray<unsigned int>& dst,
								   int n, unsigned int* sum)
{
	unsigned int s = 0;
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
