// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/updateAabbsKernel.cl
Originally written by Erwin Coumans.
*/
#ifndef B4_UPDATE_AABBS_KERNEL_CUDA_H
#define B4_UPDATE_AABBS_KERNEL_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/update_aabbs.h"

namespace b4_cuda
{
void initializeGpuAabbsFull(int blocks, int blockSize, int numNodes, b4_cuRigidBodyData_t* gBodies,
							b4_cuCollidable_t* collidables, b4_cuAabb_t* plocalShapeAABB, b4_cuAabb_t* pAABB,
							cudaStream_t stream = 0, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});
//	gNumPairs: the count on the device (at most numPairs, then a capacity), or 0.
void clearOverlappingPairsKernel(int blocks, int blockSize, b4_cuInt4* pairs, int numPairs, cudaStream_t stream = 0,
								 const int* gNumPairs = 0);

}  // namespace b4_cuda

#endif  //B4_UPDATE_AABBS_KERNEL_CUDA_H
