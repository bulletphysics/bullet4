// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/kernels/CopyKernels.cl
Originally written by Takahiro Harada (AMD), 2012.
*/
#include "copy_kernels_cuda.h"

// Capacity overflow is a runtime failure, including in release builds.
#undef NDEBUG
#include <cassert>
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
#define GET_GLOBAL_IDX (int)(blockIdx.x * blockDim.x + threadIdx.x)

__global__ void copy1F4Kernel(float4* dst, const float4* src, CopyConstBuffer cb)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < cb.m_n)
	{
		float4 a0 = src[gIdx];

		dst[gIdx] = a0;
	}
}

//	Note: the `<=` here is faithful to the original .cl, which lets the last
//	work-item write one float4 past m_n. Callers must size dst accordingly.
__global__ void copy2F4Kernel(float4* dst, const float4* src, CopyConstBuffer cb)
{
	int gIdx = GET_GLOBAL_IDX;

	if (2 * gIdx <= cb.m_n)
	{
		float4 a0 = src[gIdx * 2 + 0];
		float4 a1 = src[gIdx * 2 + 1];

		dst[gIdx * 2 + 0] = a0;
		dst[gIdx * 2 + 1] = a1;
	}
}

__global__ void copy4F4Kernel(float4* dst, const float4* src, CopyConstBuffer cb)
{
	int gIdx = GET_GLOBAL_IDX;

	if (4 * gIdx <= cb.m_n)
	{
		int idx0 = gIdx * 4 + 0;
		int idx1 = gIdx * 4 + 1;
		int idx2 = gIdx * 4 + 2;
		int idx3 = gIdx * 4 + 3;

		float4 a0 = src[idx0];
		float4 a1 = src[idx1];
		float4 a2 = src[idx2];
		float4 a3 = src[idx3];

		dst[idx0] = a0;
		dst[idx1] = a1;
		dst[idx2] = a2;
		dst[idx3] = a3;
	}
}

__global__ void copyF1Kernel(float* dstF1, const float* srcF1, CopyConstBuffer cb)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < cb.m_n)
	{
		float a0 = srcF1[gIdx];

		dstF1[gIdx] = a0;
	}
}

__global__ void copyF2Kernel(float2* dstF2, const float2* srcF2, CopyConstBuffer cb)
{
	int gIdx = GET_GLOBAL_IDX;

	if (gIdx < cb.m_n)
	{
		float2 a0 = srcF2[gIdx];

		dstF2[gIdx] = a0;
	}
}

#undef GET_GLOBAL_IDX

}  // namespace

void Copy1F4Kernel(int blocks, int blockSize, float4* dst, const float4* src, CopyConstBuffer cb, cudaStream_t stream)
{
	B4_LAUNCH(copy1F4Kernel, blocks, blockSize, 0, stream)(dst, src, cb);
}
void Copy2F4Kernel(int blocks, int blockSize, float4* dst, const float4* src, CopyConstBuffer cb, cudaStream_t stream)
{
	B4_LAUNCH(copy2F4Kernel, blocks, blockSize, 0, stream)(dst, src, cb);
}
void Copy4F4Kernel(int blocks, int blockSize, float4* dst, const float4* src, CopyConstBuffer cb, cudaStream_t stream)
{
	B4_LAUNCH(copy4F4Kernel, blocks, blockSize, 0, stream)(dst, src, cb);
}
void CopyF1Kernel(int blocks, int blockSize, float* dstF1, const float* srcF1, CopyConstBuffer cb, cudaStream_t stream)
{
	B4_LAUNCH(copyF1Kernel, blocks, blockSize, 0, stream)(dstF1, srcF1, cb);
}
void CopyF2Kernel(int blocks, int blockSize, float2* dstF2, const float2* srcF2, CopyConstBuffer cb, cudaStream_t stream)
{
	B4_LAUNCH(copyF2Kernel, blocks, blockSize, 0, stream)(dstF2, srcF2, cb);
}

__global__ void clampCountKernel(const int* count, int capacity, int* out, bool failOnOverflow)
{
	if (failOnOverflow)
		assert((*count >= 0 && *count <= capacity) && "GPU pair capacity exceeded; increase max_pairs/max_pairs_per_body");
	*out = min(*count, capacity);
}

void ClampCount(const int* count, int capacity, int* out, cudaStream_t stream, bool failOnOverflow)
{
	B4_LAUNCH(clampCountKernel, 1, 1, 0, stream)(count, capacity, out, failOnOverflow);
}

__device__ void writeCountsRecord(char* record, const CountFields& f, long long seq)
{
	for (int i = 0; i < f.numFields; ++i)
	{
		const CountField& c = f.field[i];
		const long long v = !c.src ? c.value
						   : c.bytes == 8 ? *(const long long*)c.src
										  : (long long)*(const int*)c.src;
		if (c.bytes == 8)
			*(volatile long long*)(record + c.offset) = v;
		else
			*(volatile int*)(record + c.offset) = (int)v;
	}
	__threadfence_system();
	*(volatile long long*)record = seq;
}

__global__ void writeCountsKernel(char* record, CountFields f) { writeCountsRecord(record, f, f.seq); }

//	(one thread: the issues of one b4_AsyncCountsCUDA run in their stream's order)
__global__ void writeCountsRingKernel(char* slots, int slotBytes, int numSlots, long long* counter, CountFields f)
{
	const long long seq = *(volatile long long*)counter + 1;
	*(volatile long long*)counter = seq;
	writeCountsRecord(slots + ((seq - 1) % numSlots) * (long long)slotBytes, f, seq);
}

void WriteCounts(void* record, const CountFields& fields, cudaStream_t stream)
{
	B4_LAUNCH(writeCountsKernel, 1, 1, 0, stream)((char*)record, fields);
}

void WriteCountsRing(void* slots, int slotBytes, int numSlots, long long* counter, const CountFields& fields,
					 cudaStream_t stream)
{
	B4_LAUNCH(writeCountsRingKernel, 1, 1, 0, stream)((char*)slots, slotBytes, numSlots, counter, fields);
}

}  // namespace b4_cuda
