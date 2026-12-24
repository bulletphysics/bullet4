// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
/*
The CPU engine (B4_CPU) only: a launch visits every thread of its grid, and the collision pipeline's grids are sized
by capacities (on a GPU the counts stay in device memory, and threads past them return at once). On the CPU that
memory is the host's and every launch runs as it is launched, so a launch site can size its grid by the count itself:
for one robot on a course, grids of 64 to 128 blocks for a handful of pairs cost about 2 ms a control step.
*/
#ifdef B4_CPU
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

//	Whether a stage the CPU engine can run serially (by the launching thread, no barriers, no pool) or as the kernels
//	runs serially: as set_cpu_options sets the stage (mmp_cpu::setPath), or for auto, serially for at most serialUpTo
//	items or on one thread, as the kernels on all the threads for more. Serial is the fastest for one robot or a small
//	scene; the kernels for thousands of bodies.
inline bool mmpCpuSerial(mmp_cpu::CpuStage stage, long long items, long long serialUpTo)
{
	const int path = mmp_cpu::path(stage);
	return path == mmp_cpu::kCpuPathSerial ||
		   (path == mmp_cpu::kCpuPathAuto && (items <= serialUpTo || mmp_cpu::hardwareThreads() <= 1));
}

//	The blocks a launch needs for min(*count, capacity) items (count null: capacity), threadsPerItem threads each, at
//	most the blocks it was given; 0 when there is nothing to do.
inline int mmpCpuBlocksFor(int blocks, int blockSize, const int* count, long long capacity, int threadsPerItem = 1)
{
	const long long n = count ? std::min<long long>(*count, capacity) : capacity;
	if (n <= 0 || blockSize <= 0)
		return 0;
	return (int)std::min<long long>(blocks, (n * threadsPerItem + blockSize - 1) / blockSize);
}
#endif

#ifdef B4_CPU
//	The launches after it in its scope run at most n threads (mmp_cpu::ThreadLimit): for a kernel whose threads past
//	a count return at once, the count (read on the host: the CPU's device memory is the host's).
#define B4_CPU_THREAD_LIMIT(n) mmp_cpu::ThreadLimit mmpThreadLimit_((long long)(n))
//	The items of a launch with a count on the device (or none) and a capacity: min(*count, capacity).
inline long long mmpCpuItems(const int* count, long long capacity)
{
	return count ? std::min<long long>(*count, capacity) : capacity;
}
#endif
