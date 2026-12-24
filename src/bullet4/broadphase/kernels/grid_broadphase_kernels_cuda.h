// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/kernels/gridBroadphase.cl
*/
#ifndef B4_GRID_BROADPHASE_KERNELS_CUDA_H
#define B4_GRID_BROADPHASE_KERNELS_CUDA_H

#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
//	kFindCellStart's shared scratch is a fixed 513 ints, so the work-group size
//	may not exceed 512.
const int B4_GRID_BROADPHASE_MAX_WG_SIZE = 512;

void kCalcHashAABB(int blocks, int blockSize, int numObjects, b4_cuFloat4* allpAABB, const int* smallAabbMapping,
				   b4_cuInt2* pHash, b4_cuFloat4* pParams, cudaStream_t stream = 0);

void kClearCellStart(int blocks, int blockSize, int numCells, int* pCellStart, cudaStream_t stream = 0);

void kFindCellStart(int blocks, int blockSize, int numObjects, b4_cuInt2* pHash, int* cellStart,
					cudaStream_t stream = 0);

void kFindOverlappingPairs(int blocks, int blockSize, int numObjects, b4_cuFloat4* allpAABB,
						   const int* smallAabbMapping, b4_cuInt2* pHash, int* pCellStart, b4_cuFloat4* pParams,
						   int* pairCount, b4_cuInt4* pPairBuff2, int maxPairs, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_GRID_BROADPHASE_KERNELS_CUDA_H
