// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/kernels/gridBroadphase.cl
*/
#include "grid_broadphase_kernels_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
__device__ int getPosHash(b4_cuInt4 gridPos, b4_cuFloat4* pParams)
{
	b4_cuInt4 gridDim_ = *((b4_cuInt4*)(pParams + 1));
	gridPos.x &= gridDim_.x - 1;
	gridPos.y &= gridDim_.y - 1;
	gridPos.z &= gridDim_.z - 1;
	int hash = gridPos.z * gridDim_.y * gridDim_.x + gridPos.y * gridDim_.x + gridPos.x;
	return hash;
}

__device__ b4_cuInt4 getGridPos(b4_cuFloat4 worldPos, b4_cuFloat4* pParams)
{
	b4_cuInt4 gridPos;
	b4_cuInt4 gridDim_ = *((b4_cuInt4*)(pParams + 1));
	gridPos.x = (int)floorf(worldPos.x * pParams[0].x) & (gridDim_.x - 1);
	gridPos.y = (int)floorf(worldPos.y * pParams[0].y) & (gridDim_.y - 1);
	gridPos.z = (int)floorf(worldPos.z * pParams[0].z) & (gridDim_.z - 1);
	return gridPos;
}

// calculate grid hash value for each body using its AABB
__global__ void kCalcHashAABBImpl(int numObjects, b4_cuFloat4* allpAABB, const int* smallAabbMapping, b4_cuInt2* pHash,
								  b4_cuFloat4* pParams)
{
	int index = get_global_id(0);
	if (index >= numObjects)
	{
		return;
	}
	b4_cuFloat4 bbMin = allpAABB[smallAabbMapping[index] * 2];
	b4_cuFloat4 bbMax = allpAABB[smallAabbMapping[index] * 2 + 1];
	b4_cuFloat4 pos;
	pos.x = (bbMin.x + bbMax.x) * 0.5f;
	pos.y = (bbMin.y + bbMax.y) * 0.5f;
	pos.z = (bbMin.z + bbMax.z) * 0.5f;
	pos.w = 0.f;
	// get address in grid
	b4_cuInt4 gridPos = getGridPos(pos, pParams);
	int gridHash = getPosHash(gridPos, pParams);
	// store grid hash and body index
	b4_cuInt2 hashVal;
	hashVal.x = gridHash;
	hashVal.y = index;
	pHash[index] = hashVal;
}

__global__ void kClearCellStartImpl(int numCells, int* pCellStart)
{
	int index = get_global_id(0);
	if (index >= numCells)
	{
		return;
	}
	pCellStart[index] = -1;
}

__global__ void kFindCellStartImpl(int numObjects, b4_cuInt2* pHash, int* cellStart)
{
	__shared__ int sharedHash[513];
	int index = get_global_id(0);
	b4_cuInt2 sortedData;

	if (index < numObjects)
	{
		sortedData = pHash[index];
		// Load hash data into shared memory so that we can look
		// at neighboring body's hash value without loading
		// two hash values per thread
		sharedHash[get_local_id(0) + 1] = sortedData.x;
		if ((index > 0) && (get_local_id(0) == 0))
		{
			// first thread in block must load neighbor body hash
			sharedHash[0] = pHash[index - 1].x;
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	if (index < numObjects)
	{
		if ((index == 0) || (sortedData.x != sharedHash[get_local_id(0)]))
		{
			cellStart[sortedData.x] = index;
		}
	}
}

__device__ int testAABBOverlap(b4_cuFloat4 min0, b4_cuFloat4 max0, b4_cuFloat4 min1, b4_cuFloat4 max1)
{
	return (min0.x <= max1.x) && (min1.x <= max0.x) &&
		   (min0.y <= max1.y) && (min1.y <= max0.y) &&
		   (min0.z <= max1.z) && (min1.z <= max0.z);
}

//search for AABB 'index' against other AABBs' in this cell
__device__ void findPairsInCell(int numObjects, b4_cuInt4 gridPos, int index, b4_cuInt2* pHash, int* pCellStart,
								b4_cuFloat4* allpAABB, const int* smallAabbMapping, b4_cuFloat4* pParams,
								volatile int* pairCount, b4_cuInt4* pPairBuff2, int maxPairs)
{
	b4_cuInt4 pGridDim = *((b4_cuInt4*)(pParams + 1));
	int maxBodiesPerCell = pGridDim.w;
	int gridHash = getPosHash(gridPos, pParams);
	// get start of bucket for this cell
	int bucketStart = pCellStart[gridHash];
	if (bucketStart == -1)
	{
		return;  // cell empty
	}
	// iterate over bodies in this cell
	b4_cuInt2 sortedData = pHash[index];
	int unsorted_indx = sortedData.y;
	b4_cuFloat4 min0 = allpAABB[smallAabbMapping[unsorted_indx] * 2 + 0];
	b4_cuFloat4 max0 = allpAABB[smallAabbMapping[unsorted_indx] * 2 + 1];
	int handleIndex = as_int(min0.w);

	int bucketEnd = bucketStart + maxBodiesPerCell;
	bucketEnd = (bucketEnd > numObjects) ? numObjects : bucketEnd;
	for (int index2 = bucketStart; index2 < bucketEnd; index2++)
	{
		b4_cuInt2 cellData = pHash[index2];
		if (cellData.x != gridHash)
		{
			break;  // no longer in same bucket
		}
		int unsorted_indx2 = cellData.y;
		if (unsorted_indx2 != unsorted_indx)  // check not colliding with self
		{
			b4_cuFloat4 min1 = allpAABB[smallAabbMapping[unsorted_indx2] * 2 + 0];
			b4_cuFloat4 max1 = allpAABB[smallAabbMapping[unsorted_indx2] * 2 + 1];
			if (testAABBOverlap(min0, max0, min1, max1))
			{
				if (pairCount)
				{
					int handleIndex2 = as_int(min1.w);
					if (handleIndex < handleIndex2)
					{
						int curPair = atomic_add((int*)pairCount, 1);
						if (curPair < maxPairs)
						{
							b4_cuInt4 newpair;
							newpair.x = handleIndex;
							newpair.y = handleIndex2;
							newpair.z = -1;
							newpair.w = -1;
							pPairBuff2[curPair] = newpair;
						}
					}
				}
			}
		}
	}
}

__global__ void kFindOverlappingPairsImpl(int numObjects, b4_cuFloat4* allpAABB, const int* smallAabbMapping,
										  b4_cuInt2* pHash, int* pCellStart, b4_cuFloat4* pParams,
										  volatile int* pairCount, b4_cuInt4* pPairBuff2, int maxPairs)
{
	int index = get_global_id(0);
	if (index >= numObjects)
	{
		return;
	}
	b4_cuInt2 sortedData = pHash[index];
	int unsorted_indx = sortedData.y;
	b4_cuFloat4 bbMin = allpAABB[smallAabbMapping[unsorted_indx] * 2 + 0];
	b4_cuFloat4 bbMax = allpAABB[smallAabbMapping[unsorted_indx] * 2 + 1];
	b4_cuFloat4 pos;
	pos.x = (bbMin.x + bbMax.x) * 0.5f;
	pos.y = (bbMin.y + bbMax.y) * 0.5f;
	pos.z = (bbMin.z + bbMax.z) * 0.5f;
	// get address in grid
	b4_cuInt4 gridPosA = getGridPos(pos, pParams);
	b4_cuInt4 gridPosB;
	// examine only neighbouring cells
	for (int z = -1; z <= 1; z++)
	{
		gridPosB.z = gridPosA.z + z;
		for (int y = -1; y <= 1; y++)
		{
			gridPosB.y = gridPosA.y + y;
			for (int x = -1; x <= 1; x++)
			{
				gridPosB.x = gridPosA.x + x;
				findPairsInCell(numObjects, gridPosB, index, pHash, pCellStart, allpAABB, smallAabbMapping, pParams,
								pairCount, pPairBuff2, maxPairs);
			}
		}
	}
}

}  // namespace

void kCalcHashAABB(int blocks, int blockSize, int numObjects, b4_cuFloat4* allpAABB, const int* smallAabbMapping,
				   b4_cuInt2* pHash, b4_cuFloat4* pParams, cudaStream_t stream)
{
	B4_LAUNCH(kCalcHashAABBImpl, blocks, blockSize, 0, stream)(numObjects, allpAABB, smallAabbMapping, pHash, pParams);
}

void kClearCellStart(int blocks, int blockSize, int numCells, int* pCellStart, cudaStream_t stream)
{
	B4_LAUNCH(kClearCellStartImpl, blocks, blockSize, 0, stream)(numCells, pCellStart);
}

void kFindCellStart(int blocks, int blockSize, int numObjects, b4_cuInt2* pHash, int* cellStart, cudaStream_t stream)
{
	B4_LAUNCH_COOP(kFindCellStartImpl, blocks, blockSize, 0, stream)(numObjects, pHash, cellStart);
}

void kFindOverlappingPairs(int blocks, int blockSize, int numObjects, b4_cuFloat4* allpAABB,
						   const int* smallAabbMapping, b4_cuInt2* pHash, int* pCellStart, b4_cuFloat4* pParams,
						   int* pairCount, b4_cuInt4* pPairBuff2, int maxPairs, cudaStream_t stream)
{
	B4_LAUNCH(kFindOverlappingPairsImpl, blocks, blockSize, 0, stream)(numObjects, allpAABB, smallAabbMapping, pHash,
																pCellStart, pParams, pairCount, pPairBuff2, maxPairs);
}

}  // namespace b4_cuda
