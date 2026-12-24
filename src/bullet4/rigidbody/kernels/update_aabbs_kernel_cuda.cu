// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/updateAabbsKernel.cl
Originally written by Erwin Coumans.
*/
#ifdef B4_CPU
#include <algorithm>
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif
#include "update_aabbs_kernel_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
__global__ void initializeGpuAabbsFullKernel(const int numNodes, b4_cuRigidBodyData_t* gBodies,
											 b4_cuCollidable_t* collidables, b4_cuAabb_t* plocalShapeAABB, b4_cuAabb_t* pAABB,
											 b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int nodeID = get_global_id(0);
	if (nodeID < numNodes)
	{
		b4_cuComputeWorldAabb(nodeID, gBodies, collidables, plocalShapeAABB, pAABB, spec);
	}
}

__global__ void clearOverlappingPairsKernelImpl(b4_cuInt4* pairs, int numPairs, const int* gNumPairs)
{
	if (gNumPairs)
		numPairs = min(numPairs, *gNumPairs);
	int pairId = get_global_id(0);
	if (pairId < numPairs)
	{
		pairs[pairId].z = 0xffffffff;
	}
}

}  // namespace

void initializeGpuAabbsFull(int blocks, int blockSize, int numNodes, b4_cuRigidBodyData_t* gBodies,
							b4_cuCollidable_t* collidables, b4_cuAabb_t* plocalShapeAABB, b4_cuAabb_t* pAABB,
							cudaStream_t stream, b4_cuSpeculative spec)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(numNodes);
	//	(on the pool from a few hundred bodies: the bodies were just written by the solver's threads, each its own, so
	//	one thread reading them all waits for every other core's cache - at 16 threads twice as long as on one thread)
	mmp_cpu::PoolFrom aabbsOnPool(512);
#endif
	B4_LAUNCH(initializeGpuAabbsFullKernel, blocks, blockSize, 0, stream)(numNodes, gBodies, collidables, plocalShapeAABB, pAABB,
																	spec);
}

void clearOverlappingPairsKernel(int blocks, int blockSize, b4_cuInt4* pairs, int numPairs, cudaStream_t stream,
								 const int* gNumPairs)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gNumPairs ? std::min(numPairs, *gNumPairs) : numPairs);
#endif
	B4_LAUNCH(clearOverlappingPairsKernelImpl, blocks, blockSize, 0, stream)(pairs, numPairs, gNumPairs);
}

}  // namespace b4_cuda
