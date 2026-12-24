// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/CopyKernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#ifndef B4_COPY_KERNELS_CUDA_H
#define B4_COPY_KERNELS_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
//	Matches the `ConstBuffer` struct CopyKernels.cl takes by value.
struct CopyConstBuffer
{
	int m_n;
	int m_padding[3];
};

void Copy1F4Kernel(int blocks, int blockSize, float4* dst, const float4* src, CopyConstBuffer cb, cudaStream_t stream = 0);
void Copy2F4Kernel(int blocks, int blockSize, float4* dst, const float4* src, CopyConstBuffer cb, cudaStream_t stream = 0);
void Copy4F4Kernel(int blocks, int blockSize, float4* dst, const float4* src, CopyConstBuffer cb, cudaStream_t stream = 0);
void CopyF1Kernel(int blocks, int blockSize, float* dstF1, const float* srcF1, CopyConstBuffer cb, cudaStream_t stream = 0);
void CopyF2Kernel(int blocks, int blockSize, float2* dstF2, const float2* srcF2, CopyConstBuffer cb, cudaStream_t stream = 0);

//	*out = min(*count, capacity), on the device.
// Strict mode raises a device assertion on overflow instead of silently dropping entries.
void ClampCount(const int* count, int capacity, int* out, cudaStream_t stream = 0, bool failOnOverflow = false);

//	A field of a record of counts (b4_AsyncCountsCUDA): bytes (4 or 8) at offset,
//	from src on the device, or value without.
struct CountField
{
	const void* src;
	long long value;
	int offset;
	int bytes;
};
struct CountFields
{
	enum { kMaxFields = 6 };
	CountField field[kMaxFields];
	int numFields;
	long long seq;
};
//	Writes the fields into record (host memory mapped for the device), then seq
//	into its first 8 bytes, after them.
void WriteCounts(void* record, const CountFields& fields, cudaStream_t stream = 0);
//	The same into the next of numSlots records of slotBytes at slots, numbered on the device: the record of
//	++*counter (host memory mapped for the device too; fields.seq unused), that number written last. Its
//	parameters are the same from one call to the next, so a step captured into a CUDA graph does not change.
void WriteCountsRing(void* slots, int slotBytes, int numSlots, long long* counter, const CountFields& fields,
					 cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_COPY_KERNELS_CUDA_H
