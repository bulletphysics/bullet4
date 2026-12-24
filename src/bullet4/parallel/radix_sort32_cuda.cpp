// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_RadixSort32CL.cpp
Originally written by Takahiro Harada.

The OpenCL version has a `fastScan` path that runs the in-kernel PrefixScanKernel
and a fallback that runs b4_PrefixScanCL; the fast path is taken on every GPU
(it is only disabled on CPU devices and on Apple). CUDA always has a GPU here,
so the fast path is used, and the scan class is kept for the host-side helpers.
*/
#include "bullet4/parallel/radix_sort32_cuda.h"

#include <algorithm>

#include "bullet4/parallel/fill_cuda.h"
#include "bullet4/parallel/prefix_scan_cuda.h"
#include "bullet4/parallel/kernels/radix_sort32_kernels_cuda.h"
#include "bullet4/common/min_max.h"

b4_RadixSort32CUDA::b4_RadixSort32CUDA(cudaStream_t stream, int initialCapacity) : m_stream(stream)
{
	m_workBuffer1 = new b4_CudaArray<unsigned int>(stream);
	m_workBuffer2 = new b4_CudaArray<unsigned int>(stream);
	m_workBuffer3 = new b4_CudaArray<b4_SortData>(stream);
	m_workBuffer3a = new b4_CudaArray<unsigned int>(stream);
	m_workBuffer4 = new b4_CudaArray<b4_SortData>(stream);
	m_workBuffer4a = new b4_CudaArray<unsigned int>(stream);

	if (initialCapacity > 0)
	{
		m_workBuffer1->resize(initialCapacity);
		m_workBuffer3->resize(initialCapacity);
		m_workBuffer3a->resize(initialCapacity);
		m_workBuffer4->resize(initialCapacity);
		m_workBuffer4a->resize(initialCapacity);
	}

	m_scan = new b4_PrefixScanCUDA(stream);
	m_fill = new b4_FillCUDA(stream);
}

b4_RadixSort32CUDA::~b4_RadixSort32CUDA()
{
	delete m_workBuffer1;
	delete m_workBuffer2;
	delete m_workBuffer3;
	delete m_workBuffer3a;
	delete m_workBuffer4;
	delete m_workBuffer4a;
	delete m_scan;
	delete m_fill;
}

void b4_RadixSort32CUDA::executeHost(b4_AlignedObjectArray<b4_SortData>& inout, int sortBits)
{
	int n = inout.size();
	const int BITS_PER_PASS_HOST = 8;
	const int NUM_TABLES = (1 << BITS_PER_PASS_HOST);
	int tables[NUM_TABLES];
	int counter[NUM_TABLES];

	b4_SortData* src = &inout[0];
	b4_AlignedObjectArray<b4_SortData> workbuffer;
	workbuffer.resize(inout.size());
	b4_SortData* dst = &workbuffer[0];

	int count = 0;
	for (int startBit = 0; startBit < sortBits; startBit += BITS_PER_PASS_HOST)
	{
		for (int i = 0; i < NUM_TABLES; i++)
		{
			tables[i] = 0;
		}

		for (int i = 0; i < n; i++)
		{
			int tableIdx = (src[i].m_key >> startBit) & (NUM_TABLES - 1);
			tables[tableIdx]++;
		}

		//	prefix scan
		int sum = 0;
		for (int i = 0; i < NUM_TABLES; i++)
		{
			int iData = tables[i];
			tables[i] = sum;
			sum += iData;
			counter[i] = 0;
		}

		//	distribute
		for (int i = 0; i < n; i++)
		{
			int tableIdx = (src[i].m_key >> startBit) & (NUM_TABLES - 1);

			dst[tables[tableIdx] + counter[tableIdx]] = src[i];
			counter[tableIdx]++;
		}

		b4_Swap(src, dst);
		count++;
	}

	if (count & 1)
	{
		b4_Assert(0);  //need to copy
		for (int i = 0; i < n; i++)
		{
			dst[i] = src[i];
		}
	}
}

void b4_RadixSort32CUDA::executeHost(b4_CudaArray<b4_SortData>& keyValuesInOut, int sortBits)
{
	b4_AlignedObjectArray<b4_SortData> inout;
	keyValuesInOut.copyToHost(inout);

	executeHost(inout, sortBits);

	keyValuesInOut.copyFromHost(inout);
}

///	Reserve without changing the logical sizes: resize up to grow the allocation,
///	then back down, which b4_CudaArray keeps the capacity through.
static void b4_ReserveKeepingSize(b4_CudaArray<unsigned int>& buf, int n)
{
	const size_t old = buf.size();
	if ((size_t)n > buf.capacity())
	{
		buf.resize(n);
		buf.resize(old);
	}
}

static void b4_ReserveKeepingSize(b4_CudaArray<b4_SortData>& buf, int n)
{
	const size_t old = buf.size();
	if ((size_t)n > buf.capacity())
	{
		buf.resize(n);
		buf.resize(old);
	}
}

void b4_RadixSort32CUDA::reserveForSize(int maxElements)
{
	if (maxElements <= 0)
		return;

	int workingSize = maxElements;
	if (workingSize % DATA_ALIGNMENT)
		workingSize += DATA_ALIGNMENT - (workingSize % DATA_ALIGNMENT);

	b4_ReserveKeepingSize(*m_workBuffer1, NUM_BUCKET * NUM_WGS);
	b4_ReserveKeepingSize(*m_workBuffer3, workingSize);
	b4_ReserveKeepingSize(*m_workBuffer3a, workingSize);
	b4_ReserveKeepingSize(*m_workBuffer4, workingSize);
	b4_ReserveKeepingSize(*m_workBuffer4a, workingSize);
}

unsigned long long b4_RadixSort32CUDA::workBuffersKey() const
{
	unsigned long long key = 1469598103934665603ULL;
	for (const void* p : {(const void*)m_workBuffer1->getDeviceBuffer(), (const void*)m_workBuffer2->getDeviceBuffer(),
						  (const void*)m_workBuffer3->getDeviceBuffer(), (const void*)m_workBuffer4->getDeviceBuffer(),
						  (const void*)m_workBuffer3a->getDeviceBuffer(), (const void*)m_workBuffer4a->getDeviceBuffer()})
		key = (key ^ (unsigned long long)(uintptr_t)p) * 1099511628211ULL;
	return key;
}

void b4_RadixSort32CUDA::execute(b4_CudaArray<b4_SortData>& keyValuesInOut, int sortBits)
{
	int originalSize = keyValuesInOut.size();
#ifdef __EMSCRIPTEN__
	if (originalSize > 1)
		executeHost(keyValuesInOut, sortBits);
	return;
#endif
	if (originalSize <= b4_cuda::B4_RADIX_BLOCK_SORT_MAX)
	{
		//	(in one block, one launch)
		if (originalSize > 1)
			b4_cuda::BlockSortDataKernel((b4_cuda::SortDataCL*)keyValuesInOut.getDeviceBuffer(), originalSize, nullptr,
										  sortBits, m_stream);
		return;
	}
	int workingSize = originalSize;

	int dataAlignment = DATA_ALIGNMENT;

	b4_CudaArray<b4_SortData>* src = 0;

	if (workingSize % dataAlignment)
	{
		workingSize += dataAlignment - (workingSize % dataAlignment);
		m_workBuffer4->copyFromCudaArray(keyValuesInOut);
		m_workBuffer4->resize(workingSize);
		b4_SortData fillValue;
		fillValue.m_key = 0xffffffff;
		fillValue.m_value = 0xffffffff;

		m_fill->execute((b4_CudaArray<b4_cuInt2>&)*m_workBuffer4, (b4_cuInt2&)fillValue, workingSize - originalSize,
						originalSize);

		src = m_workBuffer4;
	}
	else
	{
		src = &keyValuesInOut;
		m_workBuffer4->resize(0);
	}

	b4_Assert(workingSize % DATA_ALIGNMENT == 0);
	int minCap = NUM_BUCKET * NUM_WGS;

	int n = workingSize;

	m_workBuffer1->resize(minCap);
	m_workBuffer3->resize(workingSize);

	b4_Assert(BITS_PER_PASS == 4);
	b4_Assert(WG_SIZE == 64);
	b4_Assert((sortBits & 0x3) == 0);

	b4_CudaArray<b4_SortData>* dst = m_workBuffer3;

	b4_CudaArray<unsigned int>* srcHisto = m_workBuffer1;
	b4_CudaArray<unsigned int>* destHisto = m_workBuffer2;

	int nWGs = NUM_WGS;
	b4_ConstData cdata;

	{
		int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;  //set at 256
		int nBlocks = (n + blockSize - 1) / (blockSize);
		cdata.m_n = n;
		cdata.m_nWGs = NUM_WGS;
		cdata.m_startBit = 0;
		cdata.m_nBlocksPerWG = (nBlocks + cdata.m_nWGs - 1) / cdata.m_nWGs;
		if (nBlocks < NUM_WGS)
		{
			cdata.m_nBlocksPerWG = 1;
			nWGs = nBlocks;
		}
	}

	int count = 0;
	for (int ib = 0; ib < sortBits; ib += 4)
	{
		cdata.m_startBit = ib;

		int4 cb;
		cb.x = cdata.m_n;
		cb.y = cdata.m_nWGs;
		cb.z = cdata.m_startBit;
		cb.w = cdata.m_nBlocksPerWG;

		if (src->size())
		{
			b4_cuda::StreamCountSortDataKernel(NUM_WGS, WG_SIZE, (const b4_cuda::SortDataCL*)src->getDeviceBuffer(),
											  srcHisto->getDeviceBuffer(), cb, m_stream);
		}

		//	prefix scan the group histogram in one work group
		b4_cuda::PrefixScanKernel(1, b4_cuda::B4_RADIX_PREFIX_SCAN_WG_SIZE, srcHisto->getDeviceBuffer(), cb, m_stream);
		destHisto = srcHisto;

		if (src->size())
		{  //	local sort and distribute
			b4_cuda::SortAndScatterSortDataKernel(nWGs, WG_SIZE, (const b4_cuda::SortDataCL*)src->getDeviceBuffer(),
												 destHisto->getDeviceBuffer(),
												 (b4_cuda::SortDataCL*)dst->getDeviceBuffer(), cb, m_stream);
		}

		b4_Swap(src, dst);
		b4_Swap(srcHisto, destHisto);

		count++;
	}

	if (count & 1)
	{
		b4_Assert(0);  //need to copy from workbuffer to keyValuesInOut
	}

	if (m_workBuffer4->size())
	{
		m_workBuffer4->resize(originalSize);
		keyValuesInOut.copyFromCudaArray(*m_workBuffer4);
	}
}

void b4_RadixSort32CUDA::executeMostlySmall(b4_CudaArray<b4_SortData>& keyValuesInOut, const int* gN, int sortBits)
{
	const int capacity = keyValuesInOut.size();
	b4_Assert(capacity % DATA_ALIGNMENT == 0);
	b4_Assert((sortBits & 0x7) == 0);  // an even number of passes leaves the result in keyValuesInOut
#ifdef __EMSCRIPTEN__
	execute(keyValuesInOut, gN, sortBits);
	return;
#endif
	if (capacity <= b4_cuda::B4_RADIX_BLOCK_SORT_MAX)
	{
		execute(keyValuesInOut, gN, sortBits);
		return;
	}
	const int small = b4_cuda::B4_RADIX_BLOCK_SORT_MAX;
	b4_cuda::SortDataCL* data = (b4_cuda::SortDataCL*)keyValuesInOut.getDeviceBuffer();
	b4_cuda::BlockSortDataKernel(data, small, gN, sortBits, m_stream, small);
	m_workBuffer1->resize(NUM_BUCKET * NUM_WGS);
	m_workBuffer3->resize(capacity);
	b4_cuda::PadSortDataKernel(data, gN, capacity, m_stream);
	//	(as execute(), each launch leaving at once when the block sort did it; the result is in
	//	keyValuesInOut then too, the passes being an even number)
	b4_CudaArray<b4_SortData>* src = &keyValuesInOut;
	b4_CudaArray<b4_SortData>* dst = m_workBuffer3;
	for (int startBit = 0; startBit < sortBits; startBit += BITS_PER_PASS)
	{
		int4 cb;
		cb.x = capacity;
		cb.y = NUM_WGS;
		cb.z = startBit;
		cb.w = 0;
		b4_cuda::StreamCountSortDataKernel(NUM_WGS, WG_SIZE, (const b4_cuda::SortDataCL*)src->getDeviceBuffer(),
											m_workBuffer1->getDeviceBuffer(), cb, m_stream, gN, small);
		b4_cuda::PrefixScanKernel(1, b4_cuda::B4_RADIX_PREFIX_SCAN_WG_SIZE, m_workBuffer1->getDeviceBuffer(), cb,
								   m_stream, gN, small);
		b4_cuda::SortAndScatterSortDataKernel(NUM_WGS, WG_SIZE, (const b4_cuda::SortDataCL*)src->getDeviceBuffer(),
											   m_workBuffer1->getDeviceBuffer(),
											   (b4_cuda::SortDataCL*)dst->getDeviceBuffer(), cb, m_stream, gN, small);
		b4_Swap(src, dst);
	}
}

void b4_RadixSort32CUDA::execute(b4_CudaArray<b4_SortData>& keyValuesInOut, const int* gN, int sortBits)
{
	const int capacity = keyValuesInOut.size();
	b4_Assert(capacity % DATA_ALIGNMENT == 0);
	b4_Assert((sortBits & 0x7) == 0);  // an even number of passes leaves the result in keyValuesInOut
	if (!capacity)
		return;
#ifdef __EMSCRIPTEN__
	{
		int n = gN ? *gN : capacity;
		if (n > capacity) n = capacity;
		if (n <= 1) return;
		m_workBuffer3->resize(n);
		b4_SortData* srcPtr = keyValuesInOut.getDeviceBuffer();
		b4_SortData* dstPtr = m_workBuffer3->getDeviceBuffer();
		int passes = 0;
		for (int bit = 0; bit < sortBits; bit += 8)
		{
			int count[256] = {};
			for (int i = 0; i < n; ++i)
				count[(srcPtr[i].m_key >> bit) & 255u]++;
			int sum = 0;
			for (int b = 0; b < 256; ++b)
			{
				const int c = count[b];
				count[b] = sum;
				sum += c;
			}
			for (int i = 0; i < n; ++i)
				dstPtr[count[(srcPtr[i].m_key >> bit) & 255u]++] = srcPtr[i];
			b4_Swap(srcPtr, dstPtr);
			++passes;
		}
		if (passes & 1)
		{
			b4_SortData* out = keyValuesInOut.getDeviceBuffer();
			for (int i = 0; i < n; ++i) out[i] = srcPtr[i];
		}
		return;
	}
#endif
	if (capacity <= b4_cuda::B4_RADIX_BLOCK_SORT_MAX)
	{
		//	(in one block, one launch)
		b4_cuda::BlockSortDataKernel((b4_cuda::SortDataCL*)keyValuesInOut.getDeviceBuffer(), capacity, gN, sortBits,
									  m_stream);
		return;
	}

	m_workBuffer1->resize(NUM_BUCKET * NUM_WGS);
	m_workBuffer3->resize(capacity);
	b4_cuda::SortDataCL* data = (b4_cuda::SortDataCL*)keyValuesInOut.getDeviceBuffer();
	b4_cuda::PadSortDataKernel(data, gN, capacity, m_stream);

	b4_CudaArray<b4_SortData>* src = &keyValuesInOut;
	b4_CudaArray<b4_SortData>* dst = m_workBuffer3;
	for (int startBit = 0; startBit < sortBits; startBit += BITS_PER_PASS)
	{
		//	all NUM_WGS groups; the kernels take the count and the blocks per group from gN
		int4 cb;
		cb.x = capacity;
		cb.y = NUM_WGS;
		cb.z = startBit;
		cb.w = 0;
		b4_cuda::StreamCountSortDataKernel(NUM_WGS, WG_SIZE, (const b4_cuda::SortDataCL*)src->getDeviceBuffer(),
											m_workBuffer1->getDeviceBuffer(), cb, m_stream, gN);
		b4_cuda::PrefixScanKernel(1, b4_cuda::B4_RADIX_PREFIX_SCAN_WG_SIZE, m_workBuffer1->getDeviceBuffer(), cb,
								   m_stream);
		b4_cuda::SortAndScatterSortDataKernel(NUM_WGS, WG_SIZE, (const b4_cuda::SortDataCL*)src->getDeviceBuffer(),
											   m_workBuffer1->getDeviceBuffer(),
											   (b4_cuda::SortDataCL*)dst->getDeviceBuffer(), cb, m_stream, gN);
		b4_Swap(src, dst);
	}
}

void b4_RadixSort32CUDA::execute(b4_CudaArray<unsigned int>& keysInOut, int sortBits)
{
	int originalSize = keysInOut.size();
	int workingSize = originalSize;

	int dataAlignment = DATA_ALIGNMENT;

	b4_CudaArray<unsigned int>* src = 0;

	if (workingSize % dataAlignment)
	{
		workingSize += dataAlignment - (workingSize % dataAlignment);
		m_workBuffer4a->copyFromCudaArray(keysInOut);
		m_workBuffer4a->resize(workingSize);
		unsigned int fillValue = 0xffffffff;

		m_fill->execute(*m_workBuffer4a, fillValue, workingSize - originalSize, originalSize);

		src = m_workBuffer4a;
	}
	else
	{
		src = &keysInOut;
		m_workBuffer4a->resize(0);
	}

	b4_Assert(workingSize % DATA_ALIGNMENT == 0);
	int minCap = NUM_BUCKET * NUM_WGS;

	int n = workingSize;

	m_workBuffer1->resize(minCap);
	m_workBuffer3a->resize(workingSize);

	b4_Assert(BITS_PER_PASS == 4);
	b4_Assert(WG_SIZE == 64);
	b4_Assert((sortBits & 0x3) == 0);

	b4_CudaArray<unsigned int>* dst = m_workBuffer3a;

	b4_CudaArray<unsigned int>* srcHisto = m_workBuffer1;
	b4_CudaArray<unsigned int>* destHisto = m_workBuffer2;

	int nWGs = NUM_WGS;
	b4_ConstData cdata;

	{
		int blockSize = ELEMENTS_PER_WORK_ITEM * WG_SIZE;  //set at 256
		int nBlocks = (n + blockSize - 1) / (blockSize);
		cdata.m_n = n;
		cdata.m_nWGs = NUM_WGS;
		cdata.m_startBit = 0;
		cdata.m_nBlocksPerWG = (nBlocks + cdata.m_nWGs - 1) / cdata.m_nWGs;
		if (nBlocks < NUM_WGS)
		{
			cdata.m_nBlocksPerWG = 1;
			nWGs = nBlocks;
		}
	}

	int count = 0;
	for (int ib = 0; ib < sortBits; ib += 4)
	{
		cdata.m_startBit = ib;

		int4 cb;
		cb.x = cdata.m_n;
		cb.y = cdata.m_nWGs;
		cb.z = cdata.m_startBit;
		cb.w = cdata.m_nBlocksPerWG;

		if (src->size())
		{
			b4_cuda::StreamCountKernel(NUM_WGS, WG_SIZE, src->getDeviceBuffer(), srcHisto->getDeviceBuffer(), cb,
									  m_stream);
		}

		b4_cuda::PrefixScanKernel(1, b4_cuda::B4_RADIX_PREFIX_SCAN_WG_SIZE, srcHisto->getDeviceBuffer(), cb, m_stream);
		destHisto = srcHisto;

		if (src->size())
		{  //	local sort and distribute
			b4_cuda::SortAndScatterKernel(nWGs, WG_SIZE, src->getDeviceBuffer(), destHisto->getDeviceBuffer(),
										 dst->getDeviceBuffer(), cb, m_stream);
		}

		b4_Swap(src, dst);
		b4_Swap(srcHisto, destHisto);

		count++;
	}

	if (count & 1)
	{
		b4_Assert(0);  //need to copy from workbuffer to keysInOut
	}

	if (m_workBuffer4a->size())
	{
		m_workBuffer4a->resize(originalSize);
		keysInOut.copyFromCudaArray(*m_workBuffer4a);
	}
}
