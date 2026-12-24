// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Kernel launches that build for CUDA and for the CPU backend (B4_CPU, src/Metamorphysics/cpu) from one source:

	B4_LAUNCH(kernel, grid, block[, sharedBytes[, stream]])(args...);
	B4_LAUNCH_COOP(kernel, grid, block[, sharedBytes[, stream]])(args...);

In CUDA builds both are kernel<<<grid, block, sharedBytes, stream>>>(args...), behind one test of whether the per-kernel
CPU/GPU switch is on (cpu/KERNEL_SWITCH.md, b4_KernelSwitch.h): when it is, the kernel may run on the CPU instead, the
CPU engine's build of it. On the CPU backend a block's threads run one after another; B4_LAUNCH_COOP is for a kernel
whose threads wait for each other - __syncthreads(), __shared__ data that one thread writes and another reads, warp
collectives (__syncwarp, __shfl_*_sync, ...), CUB's block-wide algorithms - which then run as fibers that switch where
CUDA would synchronize. A kernel launched with B4_LAUNCH that reaches a barrier stops the CPU backend with a message
saying so.

A templated kernel goes in parentheses for the commas: B4_LAUNCH((solveKernel<64, Body>), blocks, 64)(...).

For the switch a launch site is its file, line and kernel as written, its arguments' types and the function it is in:
keep launches in .cu files (not in headers that several of them include), and name the kernel rather than a variable
holding it - such launches stay on the GPU.

Dynamic shared memory (the launch's sharedBytes) is declared with B4_DYNAMIC_SHARED(type, name) instead of
`extern __shared__ type name[];` (B4_DYNAMIC_SHARED_ALIGNED(16, type, name) for an __align__(16) one).
*/
#ifndef B4_LAUNCH_H
#define B4_LAUNCH_H

#include <cuda_runtime.h>

#include "kernel_switch.h"

#ifdef B4_CPU
#define B4_LAUNCH_SITE_(cooperative, kernel, ...)                                                                    \
	::mmp_switch::cpuLaunch<cooperative>([]() { return ::mmp_switch::SiteInfo{#kernel, __FILE__, __LINE__}; },     \
										 [&](auto&&... mmpArgs) { kernel(mmpArgs...); }, __VA_ARGS__)
#define B4_DYNAMIC_SHARED(type, name) type* name = static_cast<type*>(::mmp_cpu::dynamicShared())
#define B4_DYNAMIC_SHARED_ALIGNED(alignment, type, name) B4_DYNAMIC_SHARED(type, name)  //	(128-byte aligned)
#else
#define B4_LAUNCH_SITE_(cooperative, kernel, ...)                                                                    \
	::mmp_switch::launch<cooperative>(                                                                               \
		#kernel, __FILE__, __LINE__,                                                                                 \
		[&](const ::mmp_switch::Config& mmpConfig, auto&&... mmpArgs) {                                              \
			kernel<<<mmpConfig.grid, mmpConfig.block, mmpConfig.shared, mmpConfig.stream>>>(mmpArgs...);             \
		},                                                                                                           \
		__VA_ARGS__)
#define B4_DYNAMIC_SHARED(type, name) extern __shared__ type name[]
#define B4_DYNAMIC_SHARED_ALIGNED(alignment, type, name) extern __shared__ __align__(alignment) type name[]
#endif
#define B4_LAUNCH(kernel, ...) B4_LAUNCH_SITE_(false, kernel, __VA_ARGS__)
#define B4_LAUNCH_COOP(kernel, ...) B4_LAUNCH_SITE_(true, kernel, __VA_ARGS__)

#endif  //B4_LAUNCH_H
