// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_BoundSearchCL.cpp
Originally written by Takahiro Harada.
*/
#include "bullet4/parallel/bound_search_cuda.h"

#include "bullet4/parallel/kernels/bound_search_kernels_cuda.h"

#define B4_BOUNDSEARCH_WG_SIZE 64

static int b4_BoundSearchBlocks(int n) { return (n + B4_BOUNDSEARCH_WG_SIZE - 1) / B4_BOUNDSEARCH_WG_SIZE; }

b4_BoundSearchCUDA::b4_BoundSearchCUDA(cudaStream_t stream, int maxSize) : m_stream(stream)
{
	m_lower = new b4_CudaArray<unsigned int>(stream, maxSize);
	m_upper = new b4_CudaArray<unsigned int>(stream, maxSize);
	m_filler = new b4_FillCUDA(stream);
}

b4_BoundSearchCUDA::~b4_BoundSearchCUDA()
{
	delete m_lower;
	delete m_upper;
	delete m_filler;
}

void b4_BoundSearchCUDA::execute(b4_CudaArray<b4_SortData>& src, int nSrc, b4_CudaArray<unsigned int>& dst, int nDst,
								Option option, const int* gNumSrc)
{
	//	b4_SortData and the kernel's SortData are the same two unsigned ints.
	b4_cuda::SortData* srcPtr = (b4_cuda::SortData*)src.getDeviceBuffer();

	if (option == BOUND_LOWER)
	{
		b4_cuda::SearchSortDataLowerKernel(b4_BoundSearchBlocks(nSrc), B4_BOUNDSEARCH_WG_SIZE, srcPtr,
										  dst.getDeviceBuffer(), nSrc, nDst, m_stream, gNumSrc);
	}
	else if (option == BOUND_UPPER)
	{
		b4_cuda::SearchSortDataUpperKernel(b4_BoundSearchBlocks(nSrc), B4_BOUNDSEARCH_WG_SIZE, srcPtr,
										  dst.getDeviceBuffer(), nSrc, nDst, m_stream, gNumSrc);
	}
	else if (option == COUNT)
	{
		b4_Assert(m_lower);
		b4_Assert(m_upper);
		b4_Assert((int)m_lower->capacity() >= nDst);
		b4_Assert((int)m_upper->capacity() >= nDst);

		int zero = 0;
		m_filler->execute(*m_lower, (unsigned int)zero, nDst);
		m_filler->execute(*m_upper, (unsigned int)zero, nDst);

		execute(src, nSrc, *m_lower, nDst, BOUND_LOWER, gNumSrc);
		execute(src, nSrc, *m_upper, nDst, BOUND_UPPER, gNumSrc);

		b4_cuda::SubtractKernel(b4_BoundSearchBlocks(nDst), B4_BOUNDSEARCH_WG_SIZE, m_upper->getDeviceBuffer(),
							   m_lower->getDeviceBuffer(), dst.getDeviceBuffer(), nSrc, nDst, m_stream);
	}
	else
	{
		b4_Assert(0);
	}
}

void b4_BoundSearchCUDA::executeHost(b4_AlignedObjectArray<b4_SortData>& src, int nSrc,
									b4_AlignedObjectArray<unsigned int>& dst, int nDst, Option option)
{
	for (int i = 0; i < nSrc - 1; i++)
		b4_Assert(src[i].m_key <= src[i + 1].m_key);

	b4_SortData minData, zeroData, maxData;
	minData.m_key = (unsigned int)-1;
	minData.m_value = (unsigned int)-1;
	zeroData.m_key = 0;
	zeroData.m_value = 0;
	maxData.m_key = nDst;
	maxData.m_value = nDst;

	if (option == BOUND_LOWER)
	{
		for (int i = 0; i < nSrc; i++)
		{
			b4_SortData& iData = (i == 0) ? minData : src[i - 1];
			b4_SortData& jData = (i == nSrc) ? maxData : src[i];

			if (iData.m_key != jData.m_key)
			{
				unsigned int k = jData.m_key;
				{
					dst[k] = i;
				}
			}
		}
	}
	else if (option == BOUND_UPPER)
	{
		for (int i = 1; i < nSrc + 1; i++)
		{
			b4_SortData& iData = src[i - 1];
			b4_SortData& jData = (i == nSrc) ? maxData : src[i];

			if (iData.m_key != jData.m_key)
			{
				unsigned int k = iData.m_key;
				{
					dst[k] = i;
				}
			}
		}
	}
	else if (option == COUNT)
	{
		b4_AlignedObjectArray<unsigned int> lower;
		lower.resize(nDst);
		b4_AlignedObjectArray<unsigned int> upper;
		upper.resize(nDst);

		for (int i = 0; i < nDst; i++)
		{
			lower[i] = upper[i] = 0;
		}

		executeHost(src, nSrc, lower, nDst, BOUND_LOWER);
		executeHost(src, nSrc, upper, nDst, BOUND_UPPER);

		for (int i = 0; i < nDst; i++)
		{
			dst[i] = upper[i] - lower[i];
		}
	}
	else
	{
		b4_Assert(0);
	}
}
