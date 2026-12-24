// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Launches over a count kept on the device (one a kernel wrote: the bodies that can move, the
leaves of a BVH of them), at most a capacity the host knows. The grid is the capacity's, but
not more blocks than the device runs at once, and each thread strides over the count: a small
count costs a small launch, a large one fills the device, and the launch depends on the
capacity only, so a step captured into a CUDA graph keeps it whatever the count.
*/
#ifndef B4_GRID_STRIDE_CUDA_H
#define B4_GRID_STRIDE_CUDA_H

#include <cuda_runtime.h>

#include <algorithm>

///	Blocks of blockSize threads for a grid-stride launch over at most capacity items.
inline int b4_GridStrideBlocks(int capacity, int blockSize)
{
	if (capacity <= 0)
		return 0;
	//	(threads the device runs at once, per device; the same value whoever writes it first)
	static int s_resident[64] = {};
	int device = 0;
	cudaGetDevice(&device);
	int& resident = s_resident[device & 63];
	if (!resident)
	{
		int sms = 0, threadsPerSm = 0;
		cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
		cudaDeviceGetAttribute(&threadsPerSm, cudaDevAttrMaxThreadsPerMultiProcessor, device);
		resident = std::max(1, sms) * std::max(256, threadsPerSm);
	}
	const int blocks = (capacity + blockSize - 1) / blockSize;
	return std::min(blocks, std::max(1, resident / blockSize));
}

#if defined(__CUDACC__) || defined(B4_CPU_CU_SOURCE)
///	for (int i = B4_GRID_STRIDE_FIRST; i < count; i += B4_GRID_STRIDE_STEP)
#define B4_GRID_STRIDE_FIRST ((int)(blockIdx.x * blockDim.x + threadIdx.x))
#define B4_GRID_STRIDE_STEP ((int)(gridDim.x * blockDim.x))
#endif

#endif  // B4_GRID_STRIDE_CUDA_H
