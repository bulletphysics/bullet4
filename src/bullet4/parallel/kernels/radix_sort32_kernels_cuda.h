// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/RadixSort32Kernels.cl
Author Takahiro Harada (AMD).

PORTING NOTE - implicit wavefront synchronisation
-------------------------------------------------
The original kernels scan shared memory using mem_fence(CLK_LOCAL_MEM_FENCE)
(GROUP_MEM_FENCE) inside `if (lIdx < 64)` / `if (lIdx < NUM_BUCKET)` blocks,
relying on AMD's 64-wide wavefronts executing in lockstep. That guarantee does
not exist on NVIDIA hardware (32-wide warps, and independent thread scheduling
since Volta), so the port hoists the barriers out of the divergent branches:
every lane reads its neighbours into registers, the whole block synchronises,
and only then are the shared-memory slots updated. Each lane writes a distinct
slot, so this produces the values the algorithm intends while being well
defined under the CUDA memory model.

The same caveat applies to the OpenCL side on NVIDIA GPUs: the original .cl
code is racy there, which is worth remembering when a differential test that
exercises localPrefixSum() disagrees.
*/
#ifndef B4_RADIX_SORT32_KERNELS_CUDA_H
#define B4_RADIX_SORT32_KERNELS_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
//	RadixSort32Kernels.cl constants, mirrored so hosts and tests agree.
const int B4_RADIX_WG_SIZE = 64;
const int B4_RADIX_ELEMENTS_PER_WORK_ITEM = 256 / B4_RADIX_WG_SIZE;
const int B4_RADIX_BITS_PER_PASS = 4;
const int B4_RADIX_NUM_BUCKET = 1 << B4_RADIX_BITS_PER_PASS;
//	PrefixScanKernel is the one kernel with a 128-wide work group.
const int B4_RADIX_PREFIX_SCAN_WG_SIZE = 128;

//	Matches `SortDataCL` in RadixSort32Kernels.cl / b4_SortData on the host.
struct SortDataCL
{
	unsigned int m_key;
	unsigned int m_value;
};

//	`cb` is the int4 constant the .cl kernels read as
//	(m_n, m_nWGs, m_startBit, m_nBlocksPerWG). With gN, a count on the device (at
//	most m_n, the capacity), the kernels sort its first *gN entries rounded up to
//	256 (the padding is PadSortDataKernel's): they take m_n and m_nBlocksPerWG
//	from it, and run on m_nWGs groups however many are needed, so that the
//	launches do not depend on the count.
void StreamCountKernel(int blocks, int blockSize, const unsigned int* gSrc, unsigned int* histogramOut,
					   int4 cb, cudaStream_t stream = 0);
//	With skipAtMost, the kernels with a count leave at once when *gN is at most it (the
//	entries then sorted by BlockSortDataKernel instead).
void StreamCountSortDataKernel(int blocks, int blockSize, const SortDataCL* gSrc, unsigned int* histogramOut,
							   int4 cb, cudaStream_t stream = 0, const int* gN = nullptr, int skipAtMost = -1);
void PrefixScanKernel(int blocks, int blockSize, unsigned int* wHistogram1, int4 cb, cudaStream_t stream = 0,
					  const int* gN = nullptr, int skipAtMost = -1);
void SortAndScatterKernel(int blocks, int blockSize, const unsigned int* gSrc, const unsigned int* rHistogram,
						  unsigned int* gDst, int4 cb, cudaStream_t stream = 0);
void SortAndScatterSortDataKernel(int blocks, int blockSize, const SortDataCL* gSrc, const unsigned int* rHistogram,
								  SortDataCL* gDst, int4 cb, cudaStream_t stream = 0, const int* gN = nullptr,
								  int skipAtMost = -1);
//	Entries *gN up to the next multiple of 256 (and capacity) get key and value 0xffffffff.
void PadSortDataKernel(SortDataCL* data, const int* gN, int capacity, cudaStream_t stream = 0);

//	Sorts the first n (with gN, min(*gN, n)) entries, at most B4_RADIX_BLOCK_SORT_MAX,
//	by the low sortBits of their keys, stably, in one block: one launch, rather
//	than three per four bits. With gN, nothing when *gN is above skipAbove.
const int B4_RADIX_BLOCK_SORT_MAX = 8192;
void BlockSortDataKernel(SortDataCL* data, int n, const int* gN, int sortBits, cudaStream_t stream = 0,
						 int skipAbove = 0x7fffffff);
void SortAndScatterKernelSerial(int blocks, int blockSize, const unsigned int* gSrc, const unsigned int* rHistogram,
								unsigned int* gDst, int4 cb, cudaStream_t stream = 0);
void SortAndScatterSortDataKernelSerial(int blocks, int blockSize, const SortDataCL* gSrc, const unsigned int* rHistogram,
										SortDataCL* gDst, int4 cb, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_RADIX_SORT32_KERNELS_CUDA_H
