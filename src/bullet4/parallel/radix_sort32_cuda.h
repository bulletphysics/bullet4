// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_RadixSort32CL.h
Originally written by Takahiro Harada.
*/
#ifndef B4_RADIXSORT32_CUDA_H
#define B4_RADIXSORT32_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/sort_data.h"

class b4_RadixSort32CUDA
{
	b4_CudaArray<unsigned int>* m_workBuffer1;
	b4_CudaArray<unsigned int>* m_workBuffer2;

	b4_CudaArray<b4_SortData>* m_workBuffer3;
	b4_CudaArray<b4_SortData>* m_workBuffer4;

	b4_CudaArray<unsigned int>* m_workBuffer3a;
	b4_CudaArray<unsigned int>* m_workBuffer4a;

	cudaStream_t m_stream;

	class b4_PrefixScanCUDA* m_scan;
	class b4_FillCUDA* m_fill;

public:
	struct b4_ConstData
	{
		int m_n;
		int m_nWGs;
		int m_startBit;
		int m_nBlocksPerWG;
	};

	enum
	{
		DATA_ALIGNMENT = 256,
		WG_SIZE = 64,
		BLOCK_SIZE = 256,
		ELEMENTS_PER_WORK_ITEM = (BLOCK_SIZE / WG_SIZE),
		BITS_PER_PASS = 4,
		NUM_BUCKET = (1 << BITS_PER_PASS),
		NUM_WGS = 20 * 6,  //	cypress
	};

	explicit b4_RadixSort32CUDA(cudaStream_t stream = 0, int initialCapacity = 0);

	virtual ~b4_RadixSort32CUDA();

	void execute(b4_CudaArray<unsigned int>& keysInOut, int sortBits = 32);

	///keys only using 32 bits (unsigned int)
	void execute(b4_CudaArray<b4_SortData>& keyValuesInOut, int sortBits = 32);

	///	Sorts the first *gN entries (a count on the device, at most the array's
	///	size) without the count on the host, so the launches stay the same from
	///	call to call (as a CUDA graph needs): the result is that of sorting exactly
	///	*gN entries. The entries after them, up to the next multiple of
	///	DATA_ALIGNMENT, are overwritten with key 0xffffffff (they sort last, the sort
	///	being stable; up to B4_RADIX_BLOCK_SORT_MAX entries, sorted in one block,
	///	they are left as they are); the array's size must be a multiple of
	///	DATA_ALIGNMENT.
	void execute(b4_CudaArray<b4_SortData>& keyValuesInOut, const int* gN, int sortBits = 32);

	///	execute(keyValuesInOut, gN, sortBits) for a count that is mostly small (the bodies that can
	///	move, say): up to B4_RADIX_BLOCK_SORT_MAX entries are sorted in one block, and the passes
	///	over the capacity, launched all the same, then leave at once. The same result.
	void executeMostlySmall(b4_CudaArray<b4_SortData>& keyValuesInOut, const int* gN, int sortBits = 32);

	///	Grows the internal work buffers so a later execute() of up to
	///	`maxElements` does not allocate. Allocating inside a CUDA graph capture is
	///	illegal, so anything captured has to be pre-sized; see
	///	b4_CudaGraphRegionCUDA.
	void reserveForSize(int maxElements);
	///	The work buffers' addresses, for a key of a CUDA graph that sorts (b4_CudaGraphRegionCUDA).
	unsigned long long workBuffersKey() const;

	void executeHost(b4_AlignedObjectArray<b4_SortData>& keyValuesInOut, int sortBits = 32);
	void executeHost(b4_CudaArray<b4_SortData>& keyValuesInOut, int sortBits = 32);
};

#endif  //B4_RADIXSORT32_CUDA_H
