// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/kernels/parallelLinearBvh.cl
Initial Author Jackson Lee, 2014.
*/
#include "parallel_linear_bvh_cuda.h"
#include "bullet4/parallel/kernels/grid_stride_cuda.h"

#include <algorithm>
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
using namespace plbvh;

namespace
{
#define b4_Max max
#define b4_Min min
#define b4_Sqrt sqrtf
#define NEW_PAIR_MARKER -1

__device__ unsigned int interleaveBits(unsigned int x)
{
	//........ ........ ......12 3456789A	//x
	//....1..2 ..3..4.. 5..6..7. .8..9..A	//x after interleaving bits
	x &= 0x000003FF;  //Clear all bits above bit 10

	x = (x ^ (x << 16)) & 0xFF0000FF;
	x = (x ^ (x << 8)) & 0x0300F00F;
	x = (x ^ (x << 4)) & 0x030C30C3;
	x = (x ^ (x << 2)) & 0x09249249;

	return x;
}

__device__ unsigned int getMortonCode(unsigned int x, unsigned int y, unsigned int z)
{
	return interleaveBits(x) << 0 | interleaveBits(y) << 1 | interleaveBits(z) << 2;
}

__global__ void separateAabbsImpl(b4_AabbCL* unseparatedAabbs, int* aabbIndices, b4_AabbCL* out_aabbs,
								  int numAabbsToSeparate)
{
	int separatedAabbIndex = get_global_id(0);
	if (separatedAabbIndex >= numAabbsToSeparate) return;

	int unseparatedAabbIndex = aabbIndices[separatedAabbIndex];
	out_aabbs[separatedAabbIndex] = unseparatedAabbs[unseparatedAabbIndex];
}

//Should replace with an optimized parallel reduction
__global__ void findAllNodesMergedAabbImpl(b4_AabbCL* out_mergedAabb, int numAabbsNeedingMerge)
{
	int numRemainingAabbs = numAabbsNeedingMerge / 2 + numAabbsNeedingMerge % 2;
	int numMergedAabbs = numAabbsNeedingMerge - numRemainingAabbs;

	int aabbIndex = get_global_id(0);
	if (aabbIndex >= numMergedAabbs) return;

	int otherAabbIndex = aabbIndex + numRemainingAabbs;

	b4_AabbCL aabb = out_mergedAabb[aabbIndex];
	b4_AabbCL otherAabb = out_mergedAabb[otherAabbIndex];

	b4_AabbCL mergedAabb;
	mergedAabb.m_min = b4_Min(aabb.m_min, otherAabb.m_min);
	mergedAabb.m_max = b4_Max(aabb.m_max, otherAabb.m_max);
	out_mergedAabb[aabbIndex] = mergedAabb;
}

__device__ void assignMortonCodeAndAabbIndex(int leafNodeIndex, const b4_AabbCL* worldSpaceAabbs,
											 const b4_AabbCL* mergedAabbOfAllNodes,
											 SortDataCL* out_mortonCodesAndAabbIndices);

__global__ void assignMortonCodesAndAabbIndiciesImpl(b4_AabbCL* worldSpaceAabbs, b4_AabbCL* mergedAabbOfAllNodes,
													 SortDataCL* out_mortonCodesAndAabbIndices, int numAabbs)
{
	int leafNodeIndex = get_global_id(0);  //Leaf node index == AABB index
	if (leafNodeIndex >= numAabbs) return;
	assignMortonCodeAndAabbIndex(leafNodeIndex, worldSpaceAabbs, mergedAabbOfAllNodes, out_mortonCodesAndAabbIndices);
}

__device__ void assignMortonCodeAndAabbIndex(int leafNodeIndex, const b4_AabbCL* worldSpaceAabbs,
											 const b4_AabbCL* mergedAabbOfAllNodes,
											 SortDataCL* out_mortonCodesAndAabbIndices)
{
	b4_AabbCL mergedAabb = mergedAabbOfAllNodes[0];
	b4_Vector3 gridCenter = (mergedAabb.m_min + mergedAabb.m_max) * 0.5f;
	//	Cubic cells, sized by the largest extent: with a cell per axis (extent / 1024 on each, as the OpenCL original
	//	has it) a thin layer of bodies - robots on a terrain, a floor of boxes - gets as many z bits as x and y bits,
	//	so the tree splits it into thin slabs near the root and every vertical ray enters all of them.
	const b4_Vector3 extent = mergedAabb.m_max - mergedAabb.m_min;
	const float cell = fmaxf(fmaxf(extent.x, fmaxf(extent.y, extent.z)) / (float)1024, 1e-30f);
	b4_Vector3 gridCellSize = b4_cuMakeFloat4(cell, cell, cell, 1.f);

	b4_AabbCL aabb = worldSpaceAabbs[leafNodeIndex];
	b4_Vector3 aabbCenter = (aabb.m_min + aabb.m_max) * 0.5f;
	b4_Vector3 aabbCenterRelativeToGrid = aabbCenter - gridCenter;

	//Quantize into integer coordinates
	//floor() is needed to prevent the center cell, at (0,0,0) from being twice the size
	b4_Vector3 gridPosition = aabbCenterRelativeToGrid / gridCellSize;

	b4_cuInt4 discretePosition;
	discretePosition.x = (int)((gridPosition.x >= 0.0f) ? gridPosition.x : floorf(gridPosition.x));
	discretePosition.y = (int)((gridPosition.y >= 0.0f) ? gridPosition.y : floorf(gridPosition.y));
	discretePosition.z = (int)((gridPosition.z >= 0.0f) ? gridPosition.z : floorf(gridPosition.z));
	discretePosition.w = 0;

	//Clamp coordinates into [-512, 511], then convert range from [-512, 511] to [0, 1023]
	discretePosition = b4_Max(-512, b4_Min(discretePosition, 511));
	discretePosition += 512;

	//Interleave bits(assign a morton code, also known as a z-curve)
	unsigned int mortonCode = getMortonCode(discretePosition.x, discretePosition.y, discretePosition.z);

	//
	SortDataCL mortonCodeIndexPair;
	mortonCodeIndexPair.m_key = mortonCode;
	mortonCodeIndexPair.m_value = leafNodeIndex;

	out_mortonCodesAndAabbIndices[leafNodeIndex] = mortonCodeIndexPair;
}

//The most significant bit(0x80000000) of a int32 is used to distinguish between leaf and internal nodes.
__device__ int b4_cuIsLeafNode(int index) { return (index >> 31 == 0); }
__device__ int getIndexWithInternalNodeMarkerRemoved(int index) { return index & (~0x80000000); }
__device__ int getIndexWithInternalNodeMarkerSet(int isLeaf, int index)
{
	return (isLeaf) ? index : (index | 0x80000000);
}

//From sap.cl
__device__ bool TestAabbAgainstAabb2(const b4_AabbCL* aabb1, const b4_AabbCL* aabb2)
{
	bool overlap = true;
	overlap = (aabb1->m_min.x > aabb2->m_max.x || aabb1->m_max.x < aabb2->m_min.x) ? false : overlap;
	overlap = (aabb1->m_min.z > aabb2->m_max.z || aabb1->m_max.z < aabb2->m_min.z) ? false : overlap;
	overlap = (aabb1->m_min.y > aabb2->m_max.y || aabb1->m_max.y < aabb2->m_min.y) ? false : overlap;
	return overlap;
}

__device__ void plbvhQueryOverlappingPairs(int queryBvhNodeIndex, const b4_AabbCL* rigidAabbs,
										   const int* rootNodeIndex, const b4_cuInt2* internalNodeChildIndices,
										   const b4_AabbCL* internalNodeAabbs,
										   const b4_cuInt2* internalNodeLeafIndexRanges,
										   const SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
										   b4_cuInt4* out_overlappingPairs, int maxPairs, SapPairFilter filter);

__global__ void plbvhCalculateOverlappingPairsImpl(b4_AabbCL* rigidAabbs, int* rootNodeIndex,
												   b4_cuInt2* internalNodeChildIndices, b4_AabbCL* internalNodeAabbs,
												   b4_cuInt2* internalNodeLeafIndexRanges,
												   SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
												   b4_cuInt4* out_overlappingPairs, int maxPairs, int numQueryAabbs,
												   SapPairFilter filter)
{
	int queryBvhNodeIndex = get_group_id(0) * get_local_size(0) + get_local_id(0);
	if (queryBvhNodeIndex >= numQueryAabbs) return;
	plbvhQueryOverlappingPairs(queryBvhNodeIndex, rigidAabbs, rootNodeIndex, internalNodeChildIndices,
							   internalNodeAabbs, internalNodeLeafIndexRanges, mortonCodesAndAabbIndices, out_numPairs,
							   out_overlappingPairs, maxPairs, filter);
}

__device__ void plbvhQueryOverlappingPairs(int queryBvhNodeIndex, const b4_AabbCL* rigidAabbs,
										   const int* rootNodeIndex, const b4_cuInt2* internalNodeChildIndices,
										   const b4_AabbCL* internalNodeAabbs,
										   const b4_cuInt2* internalNodeLeafIndexRanges,
										   const SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
										   b4_cuInt4* out_overlappingPairs, int maxPairs, SapPairFilter filter)
{
	int queryRigidIndex = mortonCodesAndAabbIndices[queryBvhNodeIndex].m_value;
	b4_AabbCL queryAabb = rigidAabbs[queryRigidIndex];

	int stack[B4_PLVBH_TRAVERSE_MAX_STACK_SIZE];

	int stackSize = 1;
	stack[0] = *rootNodeIndex;

	while (stackSize)
	{
		int internalOrLeafNodeIndex = stack[stackSize - 1];
		--stackSize;

		int isLeaf = b4_cuIsLeafNode(internalOrLeafNodeIndex);  //Internal node if false
		int bvhNodeIndex = getIndexWithInternalNodeMarkerRemoved(internalOrLeafNodeIndex);

		{
			int highestLeafIndex = (isLeaf) ? bvhNodeIndex : internalNodeLeafIndexRanges[bvhNodeIndex].y;
			if (highestLeafIndex <= queryBvhNodeIndex) continue;
		}

		//bvhRigidIndex is not used if internal node
		int bvhRigidIndex = (isLeaf) ? mortonCodesAndAabbIndices[bvhNodeIndex].m_value : -1;

		b4_AabbCL bvhNodeAabb = (isLeaf) ? rigidAabbs[bvhRigidIndex] : internalNodeAabbs[bvhNodeIndex];
		if (TestAabbAgainstAabb2(&queryAabb, &bvhNodeAabb))
		{
			if (isLeaf)
			{
				b4_cuInt4 pair;
				pair.x = rigidAabbs[queryRigidIndex].m_minIndices[3];
				pair.y = rigidAabbs[bvhRigidIndex].m_minIndices[3];
				if (!filter.active() || filter.allows(pair.x, pair.y))
				{
					pair.z = NEW_PAIR_MARKER;
					pair.w = NEW_PAIR_MARKER;

					int pairIndex = atomic_inc(out_numPairs);
					if (pairIndex < maxPairs) out_overlappingPairs[pairIndex] = pair;
				}
			}

			if (!isLeaf)  //Internal node
			{
				if (stackSize + 2 > B4_PLVBH_TRAVERSE_MAX_STACK_SIZE)
				{
					//Error
				}
				else
				{
					stack[stackSize++] = internalNodeChildIndices[bvhNodeIndex].x;
					stack[stackSize++] = internalNodeChildIndices[bvhNodeIndex].y;
				}
			}
		}
	}
}

__device__ b4_Vector3 b4_Vector3_normalize(b4_Vector3 v)
{
	b4_Vector3 normal = b4_cuMakeFloat4(v.x, v.y, v.z, 0.f);
	return normalize(normal);  //OpenCL normalize == vector4 normalize
}
__device__ b4_Scalar b4_Vector3_length2(b4_Vector3 v) { return v.x * v.x + v.y * v.y + v.z * v.z; }
__device__ b4_Scalar b4_Vector3_dot(b4_Vector3 a, b4_Vector3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__device__ int rayIntersectsAabb(b4_Vector3 rayOrigin, b4_Scalar rayLength, b4_Vector3 rayNormalizedDirection,
								 b4_AabbCL aabb)
{
	b4_cuInt4 isNegative = isless(rayNormalizedDirection, b4_cuMakeFloat4(0.0f, 0.0f, 0.0f, 0.0f));

	//When using vector types, the select() function checks the most signficant bit,
	//but isless() sets the least significant bit.
	isNegative <<= 31;

	b4_Vector3 t_min = (select(aabb.m_min, aabb.m_max, isNegative) - rayOrigin) / rayNormalizedDirection;
	b4_Vector3 t_max = (select(aabb.m_max, aabb.m_min, isNegative) - rayOrigin) / rayNormalizedDirection;

	b4_Scalar t_min_final = 0.0f;
	b4_Scalar t_max_final = rayLength;

	t_min_final = fmaxf(t_min.z, fmaxf(t_min.y, fmaxf(t_min.x, t_min_final)));
	t_max_final = fminf(t_max.z, fminf(t_max.y, fminf(t_max.x, t_max_final)));

	return (t_min_final <= t_max_final);
}

__global__ void plbvhRayTraverseImpl(b4_AabbCL* rigidAabbs, int* rootNodeIndex, b4_cuInt2* internalNodeChildIndices,
									 b4_AabbCL* internalNodeAabbs, b4_cuInt2* internalNodeLeafIndexRanges,
									 SortDataCL* mortonCodesAndAabbIndices, b4_RayInfo* rays,
									 int* out_numRayRigidPairs, b4_cuInt2* out_rayRigidPairs, int maxRayRigidPairs,
									 int numRays)
{
	int rayIndex = get_global_id(0);
	if (rayIndex >= numRays) return;

	//
	b4_Vector3 rayFrom = rays[rayIndex].m_from;
	b4_Vector3 rayTo = rays[rayIndex].m_to;
	b4_Vector3 rayNormalizedDirection = b4_Vector3_normalize(rayTo - rayFrom);
	b4_Scalar rayLength = b4_Sqrt(b4_Vector3_length2(rayTo - rayFrom));

	//
	int stack[B4_PLVBH_TRAVERSE_MAX_STACK_SIZE];

	int stackSize = 1;
	stack[0] = *rootNodeIndex;

	while (stackSize)
	{
		int internalOrLeafNodeIndex = stack[stackSize - 1];
		--stackSize;

		int isLeaf = b4_cuIsLeafNode(internalOrLeafNodeIndex);  //Internal node if false
		int bvhNodeIndex = getIndexWithInternalNodeMarkerRemoved(internalOrLeafNodeIndex);

		//bvhRigidIndex is not used if internal node
		int bvhRigidIndex = (isLeaf) ? mortonCodesAndAabbIndices[bvhNodeIndex].m_value : -1;

		b4_AabbCL bvhNodeAabb = (isLeaf) ? rigidAabbs[bvhRigidIndex] : internalNodeAabbs[bvhNodeIndex];
		if (rayIntersectsAabb(rayFrom, rayLength, rayNormalizedDirection, bvhNodeAabb))
		{
			if (isLeaf)
			{
				b4_cuInt2 rayRigidPair;
				rayRigidPair.x = rayIndex;
				rayRigidPair.y = rigidAabbs[bvhRigidIndex].m_minIndices[3];

				int pairIndex = atomic_inc(out_numRayRigidPairs);
				if (pairIndex < maxRayRigidPairs) out_rayRigidPairs[pairIndex] = rayRigidPair;
			}

			if (!isLeaf)  //Internal node
			{
				if (stackSize + 2 > B4_PLVBH_TRAVERSE_MAX_STACK_SIZE)
				{
					//Error
				}
				else
				{
					stack[stackSize++] = internalNodeChildIndices[bvhNodeIndex].x;
					stack[stackSize++] = internalNodeChildIndices[bvhNodeIndex].y;
				}
			}
		}
	}
}

__device__ void plbvhTestLargeAabbs(const b4_AabbCL& smallAabb, const b4_AabbCL* largeAabbs, int numLargeAabbRigids,
									int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs,
									SapPairFilter filter);

__global__ void plbvhLargeAabbAabbTestImpl(b4_AabbCL* smallAabbs, b4_AabbCL* largeAabbs, int* out_numPairs,
										   b4_cuInt4* out_overlappingPairs, int maxPairs, int numLargeAabbRigids,
										   int numSmallAabbRigids, SapPairFilter filter)
{
	int smallAabbIndex = get_global_id(0);
	if (smallAabbIndex >= numSmallAabbRigids) return;
	plbvhTestLargeAabbs(smallAabbs[smallAabbIndex], largeAabbs, numLargeAabbRigids, out_numPairs, out_overlappingPairs,
						maxPairs, filter);
}

__global__ void plbvhQueryExternalBvhImpl(const b4_AabbCL* queryAabbs, const b4_AabbCL* treeLeafAabbs,
										  const int* rootNodeIndex, const b4_cuInt2* internalNodeChildIndices,
										  const b4_AabbCL* internalNodeAabbs,
										  const SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
										  b4_cuInt4* out_overlappingPairs, int maxPairs, int numQueryAabbs,
										  SapPairFilter filter)
{
	int queryIdx = get_global_id(0);
	if (queryIdx >= numQueryAabbs) return;

	const b4_AabbCL queryAabb = queryAabbs[queryIdx];
	int stack[B4_PLVBH_TRAVERSE_MAX_STACK_SIZE];
	int stackSize = 1;
	stack[0] = *rootNodeIndex;

	while (stackSize)
	{
		const int node = stack[--stackSize];
		const int isLeaf = b4_cuIsLeafNode(node);
		const int nodeIdx = getIndexWithInternalNodeMarkerRemoved(node);
		if (isLeaf)
		{
			const b4_AabbCL leafAabb = treeLeafAabbs[mortonCodesAndAabbIndices[nodeIdx].m_value];
			if (TestAabbAgainstAabb2(&queryAabb, &leafAabb))
			{
				b4_cuInt4 pair;
				pair.x = leafAabb.m_minIndices[3];
				pair.y = queryAabb.m_minIndices[3];
				if (!filter.active() || filter.allows(pair.x, pair.y))
				{
					pair.z = NEW_PAIR_MARKER;
					pair.w = NEW_PAIR_MARKER;

					int pairIndex = atomic_inc(out_numPairs);
					if (pairIndex < maxPairs) out_overlappingPairs[pairIndex] = pair;
				}
			}
		}
		else
		{
			const b4_AabbCL nodeAabb = internalNodeAabbs[nodeIdx];
			if (TestAabbAgainstAabb2(&queryAabb, &nodeAabb) && stackSize + 2 <= B4_PLVBH_TRAVERSE_MAX_STACK_SIZE)
			{
				stack[stackSize++] = internalNodeChildIndices[nodeIdx].x;
				stack[stackSize++] = internalNodeChildIndices[nodeIdx].y;
			}
		}
	}
}

__device__ void plbvhTestLargeAabbs(const b4_AabbCL& smallAabb, const b4_AabbCL* largeAabbs, int numLargeAabbRigids,
									int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs,
									SapPairFilter filter)
{
	for (int i = 0; i < numLargeAabbRigids; ++i)
	{
		b4_AabbCL largeAabb = largeAabbs[i];
		if (TestAabbAgainstAabb2(&smallAabb, &largeAabb))
		{
			b4_cuInt4 pair;
			pair.x = largeAabb.m_minIndices[3];
			pair.y = smallAabb.m_minIndices[3];
			if (!filter.active() || filter.allows(pair.x, pair.y))
			{
				pair.z = NEW_PAIR_MARKER;
				pair.w = NEW_PAIR_MARKER;

				int pairIndex = atomic_inc(out_numPairs);
				if (pairIndex < maxPairs) out_overlappingPairs[pairIndex] = pair;
			}
		}
	}
}

__global__ void plbvhLargeAabbRayTestImpl(b4_AabbCL* largeRigidAabbs, b4_RayInfo* rays, int* out_numRayRigidPairs,
										  b4_cuInt2* out_rayRigidPairs, int numLargeAabbRigids, int maxRayRigidPairs,
										  int numRays)
{
	int rayIndex = get_global_id(0);
	if (rayIndex >= numRays) return;

	b4_Vector3 rayFrom = rays[rayIndex].m_from;
	b4_Vector3 rayTo = rays[rayIndex].m_to;
	b4_Vector3 rayNormalizedDirection = b4_Vector3_normalize(rayTo - rayFrom);
	b4_Scalar rayLength = b4_Sqrt(b4_Vector3_length2(rayTo - rayFrom));

	for (int i = 0; i < numLargeAabbRigids; ++i)
	{
		b4_AabbCL rigidAabb = largeRigidAabbs[i];
		if (rayIntersectsAabb(rayFrom, rayLength, rayNormalizedDirection, rigidAabb))
		{
			b4_cuInt2 rayRigidPair;
			rayRigidPair.x = rayIndex;
			rayRigidPair.y = rigidAabb.m_minIndices[3];

			int pairIndex = atomic_inc(out_numRayRigidPairs);
			if (pairIndex < maxRayRigidPairs) out_rayRigidPairs[pairIndex] = rayRigidPair;
		}
	}
}

__device__ int computeCommonPrefixLength(b4_Int64 i, b4_Int64 j) { return (int)clz(i ^ j); }

__device__ b4_Int64 computeCommonPrefix(b4_Int64 i, b4_Int64 j)
{
	b4_Int64 commonPrefixLength = (b4_Int64)computeCommonPrefixLength(i, j);

	b4_Int64 sharedBits = i & j;
	b4_Int64 bitmask = ((b4_Int64)(~0)) << (64 - commonPrefixLength);  //Set all bits after the common prefix to 0

	return sharedBits & bitmask;
}

//Same as computeCommonPrefixLength(), but allows for prefixes with different lengths
__device__ int getSharedPrefixLength(b4_Int64 prefixA, int prefixLengthA, b4_Int64 prefixB, int prefixLengthB)
{
	return b4_Min(computeCommonPrefixLength(prefixA, prefixB), b4_Min(prefixLengthA, prefixLengthB));
}

__device__ void computeAdjacentPairCommonPrefixAt(int internalNodeIndex, const SortDataCL* mortonCodesAndAabbIndices,
												  b4_Int64* out_commonPrefixes, int* out_commonPrefixLengths);

__global__ void computeAdjacentPairCommonPrefixImpl(SortDataCL* mortonCodesAndAabbIndices,
													b4_Int64* out_commonPrefixes, int* out_commonPrefixLengths,
													int numInternalNodes)
{
	int internalNodeIndex = get_global_id(0);
	if (internalNodeIndex >= numInternalNodes) return;
	computeAdjacentPairCommonPrefixAt(internalNodeIndex, mortonCodesAndAabbIndices, out_commonPrefixes,
									  out_commonPrefixLengths);
}

__device__ void computeAdjacentPairCommonPrefixAt(int internalNodeIndex, const SortDataCL* mortonCodesAndAabbIndices,
												  b4_Int64* out_commonPrefixes, int* out_commonPrefixLengths)
{
	int leftLeafIndex = internalNodeIndex;
	int rightLeafIndex = internalNodeIndex + 1;

	int leftLeafMortonCode = mortonCodesAndAabbIndices[leftLeafIndex].m_key;
	int rightLeafMortonCode = mortonCodesAndAabbIndices[rightLeafIndex].m_key;

	//upsample(a, b) == ( ((b4_Int64)a) << 32) | b
	b4_Int64 nonduplicateLeftMortonCode = (b4_Int64)upsample((unsigned int)leftLeafMortonCode,
														   (unsigned int)leftLeafIndex);
	b4_Int64 nonduplicateRightMortonCode = (b4_Int64)upsample((unsigned int)rightLeafMortonCode,
															(unsigned int)rightLeafIndex);

	out_commonPrefixes[internalNodeIndex] =
		computeCommonPrefix(nonduplicateLeftMortonCode, nonduplicateRightMortonCode);
	out_commonPrefixLengths[internalNodeIndex] =
		computeCommonPrefixLength(nonduplicateLeftMortonCode, nonduplicateRightMortonCode);
}

__device__ void buildBinaryRadixTreeLeafNode(int leafNodeIndex, int numLeafNodes, const int* commonPrefixLengths,
											 int* out_leafNodeParentNodes, b4_cuInt2* out_childNodes);

__global__ void buildBinaryRadixTreeLeafNodesImpl(int* commonPrefixLengths, int* out_leafNodeParentNodes,
												  b4_cuInt2* out_childNodes, int numLeafNodes)
{
	int leafNodeIndex = get_global_id(0);
	if (leafNodeIndex >= numLeafNodes) return;
	buildBinaryRadixTreeLeafNode(leafNodeIndex, numLeafNodes, commonPrefixLengths, out_leafNodeParentNodes,
								 out_childNodes);
}

__device__ void buildBinaryRadixTreeLeafNode(int leafNodeIndex, int numLeafNodes, const int* commonPrefixLengths,
											 int* out_leafNodeParentNodes, b4_cuInt2* out_childNodes)
{
	int numInternalNodes = numLeafNodes - 1;

	int leftSplitIndex = leafNodeIndex - 1;
	int rightSplitIndex = leafNodeIndex;

	int leftCommonPrefix =
		(leftSplitIndex >= 0) ? commonPrefixLengths[leftSplitIndex] : B4_PLBVH_INVALID_COMMON_PREFIX;
	int rightCommonPrefix =
		(rightSplitIndex < numInternalNodes) ? commonPrefixLengths[rightSplitIndex] : B4_PLBVH_INVALID_COMMON_PREFIX;

	int isLeftHigherCommonPrefix = (leftCommonPrefix > rightCommonPrefix);

	if (leftCommonPrefix == B4_PLBVH_INVALID_COMMON_PREFIX) isLeftHigherCommonPrefix = false;
	if (rightCommonPrefix == B4_PLBVH_INVALID_COMMON_PREFIX) isLeftHigherCommonPrefix = true;

	int parentNodeIndex = (isLeftHigherCommonPrefix) ? leftSplitIndex : rightSplitIndex;
	out_leafNodeParentNodes[leafNodeIndex] = parentNodeIndex;

	int isRightChild = (isLeftHigherCommonPrefix);

	int isLeaf = 1;
	int* out_childNodesAsInt = (int*)(&out_childNodes[parentNodeIndex]);
	out_childNodesAsInt[isRightChild] = getIndexWithInternalNodeMarkerSet(isLeaf, leafNodeIndex);
}

__device__ void buildBinaryRadixTreeInternalNode(int internalNodeIndex, int numInternalNodes,
												 const b4_Int64* commonPrefixes, const int* commonPrefixLengths,
												 b4_cuInt2* out_childNodes, int* out_internalNodeParentNodes,
												 int* out_rootNodeIndex);

__global__ void buildBinaryRadixTreeInternalNodesImpl(b4_Int64* commonPrefixes, int* commonPrefixLengths,
													  b4_cuInt2* out_childNodes, int* out_internalNodeParentNodes,
													  int* out_rootNodeIndex, int numInternalNodes)
{
	int internalNodeIndex = get_group_id(0) * get_local_size(0) + get_local_id(0);
	if (internalNodeIndex >= numInternalNodes) return;
	buildBinaryRadixTreeInternalNode(internalNodeIndex, numInternalNodes, commonPrefixes, commonPrefixLengths,
									 out_childNodes, out_internalNodeParentNodes, out_rootNodeIndex);
}

__device__ void buildBinaryRadixTreeInternalNode(int internalNodeIndex, int numInternalNodes,
												 const b4_Int64* commonPrefixes, const int* commonPrefixLengths,
												 b4_cuInt2* out_childNodes, int* out_internalNodeParentNodes,
												 int* out_rootNodeIndex)
{
	b4_Int64 nodePrefix = commonPrefixes[internalNodeIndex];
	int nodePrefixLength = commonPrefixLengths[internalNodeIndex];

	//Find nearest element to left with a lower common prefix
	int leftIndex = -1;
	{
		int lower = 0;
		int upper = internalNodeIndex - 1;

		while (lower <= upper)
		{
			int mid = (lower + upper) / 2;
			b4_Int64 midPrefix = commonPrefixes[mid];
			int midPrefixLength = commonPrefixLengths[mid];

			int nodeMidSharedPrefixLength = getSharedPrefixLength(nodePrefix, nodePrefixLength, midPrefix,
																  midPrefixLength);
			if (nodeMidSharedPrefixLength < nodePrefixLength)
			{
				int right = mid + 1;
				if (right < internalNodeIndex)
				{
					b4_Int64 rightPrefix = commonPrefixes[right];
					int rightPrefixLength = commonPrefixLengths[right];

					int nodeRightSharedPrefixLength = getSharedPrefixLength(nodePrefix, nodePrefixLength,
																			rightPrefix, rightPrefixLength);
					if (nodeRightSharedPrefixLength < nodePrefixLength)
					{
						lower = right;
						leftIndex = right;
					}
					else
					{
						leftIndex = mid;
						break;
					}
				}
				else
				{
					leftIndex = mid;
					break;
				}
			}
			else
				upper = mid - 1;
		}
	}

	//Find nearest element to right with a lower common prefix
	int rightIndex = -1;
	{
		int lower = internalNodeIndex + 1;
		int upper = numInternalNodes - 1;

		while (lower <= upper)
		{
			int mid = (lower + upper) / 2;
			b4_Int64 midPrefix = commonPrefixes[mid];
			int midPrefixLength = commonPrefixLengths[mid];

			int nodeMidSharedPrefixLength = getSharedPrefixLength(nodePrefix, nodePrefixLength, midPrefix,
																  midPrefixLength);
			if (nodeMidSharedPrefixLength < nodePrefixLength)
			{
				int left = mid - 1;
				if (left > internalNodeIndex)
				{
					b4_Int64 leftPrefix = commonPrefixes[left];
					int leftPrefixLength = commonPrefixLengths[left];

					int nodeLeftSharedPrefixLength = getSharedPrefixLength(nodePrefix, nodePrefixLength, leftPrefix,
																		   leftPrefixLength);
					if (nodeLeftSharedPrefixLength < nodePrefixLength)
					{
						upper = left;
						rightIndex = left;
					}
					else
					{
						rightIndex = mid;
						break;
					}
				}
				else
				{
					rightIndex = mid;
					break;
				}
			}
			else
				lower = mid + 1;
		}
	}

	//Select parent
	{
		int leftPrefixLength = (leftIndex != -1) ? commonPrefixLengths[leftIndex] : B4_PLBVH_INVALID_COMMON_PREFIX;
		int rightPrefixLength = (rightIndex != -1) ? commonPrefixLengths[rightIndex] : B4_PLBVH_INVALID_COMMON_PREFIX;

		int isLeftHigherPrefixLength = (leftPrefixLength > rightPrefixLength);

		if (leftPrefixLength == B4_PLBVH_INVALID_COMMON_PREFIX)
			isLeftHigherPrefixLength = false;
		else if (rightPrefixLength == B4_PLBVH_INVALID_COMMON_PREFIX)
			isLeftHigherPrefixLength = true;

		int parentNodeIndex = (isLeftHigherPrefixLength) ? leftIndex : rightIndex;

		int isRootNode = (leftIndex == -1 && rightIndex == -1);
		out_internalNodeParentNodes[internalNodeIndex] = (!isRootNode) ? parentNodeIndex : B4_PLBVH_ROOT_NODE_MARKER;

		int isLeaf = 0;
		if (!isRootNode)
		{
			int isRightChild = (isLeftHigherPrefixLength);

			int* out_childNodesAsInt = (int*)(&out_childNodes[parentNodeIndex]);
			out_childNodesAsInt[isRightChild] = getIndexWithInternalNodeMarkerSet(isLeaf, internalNodeIndex);
		}
		else
			*out_rootNodeIndex = getIndexWithInternalNodeMarkerSet(isLeaf, internalNodeIndex);
	}
}

__global__ void findDistanceFromRootImpl(int* rootNodeIndex, int* internalNodeParentNodes,
										 int* out_maxDistanceFromRoot, int* out_distanceFromRoot,
										 int numInternalNodes)
{
	if (get_global_id(0) == 0) atomic_xchg(out_maxDistanceFromRoot, 0);

	int internalNodeIndex = get_global_id(0);

	//	PORTING NOTE: the original returns here for out-of-range work items, then
	//	uses barrier(CLK_LOCAL_MEM_FENCE) below. A barrier some work items never
	//	reach is undefined, and deadlocks in CUDA whenever numInternalNodes is
	//	not a multiple of the block size, so the guard is folded into the body.
	int distanceFromRoot = 0;
	const bool active = (internalNodeIndex < numInternalNodes);
	if (active)
	{
		int parentIndex = internalNodeParentNodes[internalNodeIndex];
		while (parentIndex != B4_PLBVH_ROOT_NODE_MARKER)
		{
			parentIndex = internalNodeParentNodes[parentIndex];
			++distanceFromRoot;
		}
		out_distanceFromRoot[internalNodeIndex] = distanceFromRoot;
	}

	//
	__shared__ int localMaxDistanceFromRoot;
	if (get_local_id(0) == 0) localMaxDistanceFromRoot = 0;
	barrier(CLK_LOCAL_MEM_FENCE);

	if (active) atomic_max(&localMaxDistanceFromRoot, distanceFromRoot);
	barrier(CLK_LOCAL_MEM_FENCE);

	if (get_local_id(0) == 0) atomic_max(out_maxDistanceFromRoot, localMaxDistanceFromRoot);
}

__global__ void buildBinaryRadixTreeAabbsRecursiveImpl(int* distanceFromRoot,
													   SortDataCL* mortonCodesAndAabbIndices, b4_cuInt2* childNodes,
													   b4_AabbCL* leafNodeAabbs, b4_AabbCL* internalNodeAabbs,
													   int maxDistanceFromRoot, int processedDistance,
													   int numInternalNodes)
{
	int internalNodeIndex = get_global_id(0);
	if (internalNodeIndex >= numInternalNodes) return;

	int distance = distanceFromRoot[internalNodeIndex];

	if (distance == processedDistance)
	{
		int leftChildIndex = childNodes[internalNodeIndex].x;
		int rightChildIndex = childNodes[internalNodeIndex].y;

		int isLeftChildLeaf = b4_cuIsLeafNode(leftChildIndex);
		int isRightChildLeaf = b4_cuIsLeafNode(rightChildIndex);

		leftChildIndex = getIndexWithInternalNodeMarkerRemoved(leftChildIndex);
		rightChildIndex = getIndexWithInternalNodeMarkerRemoved(rightChildIndex);

		//leftRigidIndex/rightRigidIndex is not used if internal node
		int leftRigidIndex = (isLeftChildLeaf) ? mortonCodesAndAabbIndices[leftChildIndex].m_value : -1;
		int rightRigidIndex = (isRightChildLeaf) ? mortonCodesAndAabbIndices[rightChildIndex].m_value : -1;

		b4_AabbCL leftChildAabb = (isLeftChildLeaf) ? leafNodeAabbs[leftRigidIndex] : internalNodeAabbs[leftChildIndex];
		b4_AabbCL rightChildAabb =
			(isRightChildLeaf) ? leafNodeAabbs[rightRigidIndex] : internalNodeAabbs[rightChildIndex];

		b4_AabbCL mergedAabb;
		mergedAabb.m_min = b4_Min(leftChildAabb.m_min, rightChildAabb.m_min);
		mergedAabb.m_max = b4_Max(leftChildAabb.m_max, rightChildAabb.m_max);
		internalNodeAabbs[internalNodeIndex] = mergedAabb;
	}
}

__device__ void findLeafIndexRange(int internalNodeIndex, const b4_cuInt2* internalNodeChildNodes,
								   b4_cuInt2* out_leafIndexRanges);

__global__ void findLeafIndexRangesImpl(b4_cuInt2* internalNodeChildNodes, b4_cuInt2* out_leafIndexRanges,
										int numInternalNodes)
{
	int internalNodeIndex = get_global_id(0);
	if (internalNodeIndex >= numInternalNodes) return;
	findLeafIndexRange(internalNodeIndex, internalNodeChildNodes, out_leafIndexRanges);
}

__device__ void findLeafIndexRange(int internalNodeIndex, const b4_cuInt2* internalNodeChildNodes,
								   b4_cuInt2* out_leafIndexRanges)
{
	b4_cuInt2 childNodes = internalNodeChildNodes[internalNodeIndex];

	b4_cuInt2 leafIndexRange;  //x == min leaf index, y == max leaf index

	//Find lowest leaf index covered by this internal node
	{
		int lowestIndex = childNodes.x;  //childNodes.x == Left child
		while (!b4_cuIsLeafNode(lowestIndex))
			lowestIndex = internalNodeChildNodes[getIndexWithInternalNodeMarkerRemoved(lowestIndex)].x;
		leafIndexRange.x = lowestIndex;
	}

	//Find highest leaf index covered by this internal node
	{
		int highestIndex = childNodes.y;  //childNodes.y == Right child
		while (!b4_cuIsLeafNode(highestIndex))
			highestIndex = internalNodeChildNodes[getIndexWithInternalNodeMarkerRemoved(highestIndex)].y;
		leafIndexRange.y = highestIndex;
	}

	//
	out_leafIndexRanges[internalNodeIndex] = leafIndexRange;
}

// --- a build and its queries with the counts on the device ---------------------------
//	(b4_GpuParallelLinearBvhCUDA::buildCounted.) Each kernel strides over its count: n leaves
//	(*gNumLeaves), n - 1 internal nodes.

const int kCountedBlock = 64;

__global__ void separateAabbsCountedImpl(const b4_AabbCL* unseparatedAabbs, const int* aabbIndices,
										 b4_AabbCL* out_aabbs, const int* gNum)
{
	const int n = *gNum;
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
		out_aabbs[i] = unseparatedAabbs[aabbIndices[i]];
}

__device__ void reduceAabbInBlock(b4_cuFloat4 lo, b4_cuFloat4 hi, b4_AabbCL* out)
{
	__shared__ b4_cuFloat4 sLo[kCountedBlock], sHi[kCountedBlock];
	sLo[threadIdx.x] = lo;
	sHi[threadIdx.x] = hi;
	__syncthreads();
	for (int s = kCountedBlock / 2; s > 0; s >>= 1)
	{
		if ((int)threadIdx.x < s)
		{
			sLo[threadIdx.x] = b4_Min(sLo[threadIdx.x], sLo[threadIdx.x + s]);
			sHi[threadIdx.x] = b4_Max(sHi[threadIdx.x], sHi[threadIdx.x + s]);
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
	{
		out->m_min = sLo[0];
		out->m_max = sHi[0];
	}
}

//	separateAabbsCountedImpl, and the merged AABB of the separated ones: each block's into
//	merged[1 + block], which mergedAabbFinalImpl then merges into merged[0].
__global__ void separateAndMergeAabbsCountedImpl(const b4_AabbCL* unseparatedAabbs, const int* aabbIndices,
												 b4_AabbCL* out_aabbs, const int* gNum, b4_AabbCL* merged)
{
	const float inf = __int_as_float(0x7f800000);
	b4_cuFloat4 lo = b4_cuMakeFloat4(inf, inf, inf, inf), hi = b4_cuMakeFloat4(-inf, -inf, -inf, -inf);
	const int n = *gNum;
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
	{
		const b4_AabbCL aabb = unseparatedAabbs[aabbIndices[i]];
		out_aabbs[i] = aabb;
		lo = b4_Min(lo, aabb.m_min);
		hi = b4_Max(hi, aabb.m_max);
	}
	reduceAabbInBlock(lo, hi, &merged[1 + blockIdx.x]);
}

__global__ void mergedAabbFinalImpl(b4_AabbCL* merged, int numPartials)
{
	const float inf = __int_as_float(0x7f800000);
	b4_cuFloat4 lo = b4_cuMakeFloat4(inf, inf, inf, inf), hi = b4_cuMakeFloat4(-inf, -inf, -inf, -inf);
	for (int i = threadIdx.x; i < numPartials; i += blockDim.x)
	{
		lo = b4_Min(lo, merged[1 + i].m_min);
		hi = b4_Max(hi, merged[1 + i].m_max);
	}
	reduceAabbInBlock(lo, hi, &merged[0]);
}

__global__ void assignMortonCodesCountedImpl(const b4_AabbCL* aabbs, const b4_AabbCL* merged, SortDataCL* out,
											 const int* gNumLeaves)
{
	const int n = *gNumLeaves;
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
		assignMortonCodeAndAabbIndex(i, aabbs, merged, out);
}

//	The internal nodes' visit counts are zeroed here, for buildAabbsBottomUpImpl.
__global__ void commonPrefixesCountedImpl(const SortDataCL* leaves, b4_Int64* prefixes, int* prefixLengths,
										  int* visits, const int* gNumLeaves)
{
	const int numInternalNodes = *gNumLeaves - 1;
	for (int i = B4_GRID_STRIDE_FIRST; i < numInternalNodes; i += B4_GRID_STRIDE_STEP)
	{
		computeAdjacentPairCommonPrefixAt(i, leaves, prefixes, prefixLengths);
		visits[i] = 0;
	}
}

__global__ void leafNodesCountedImpl(const int* prefixLengths, int* leafParents, b4_cuInt2* childNodes,
									 const int* gNumLeaves)
{
	const int n = *gNumLeaves;
	if (n < 2)
		return;
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
		buildBinaryRadixTreeLeafNode(i, n, prefixLengths, leafParents, childNodes);
}

__global__ void internalNodesCountedImpl(const b4_Int64* prefixes, const int* prefixLengths, b4_cuInt2* childNodes,
										 int* internalParents, int* rootNodeIndex, const int* gNumLeaves)
{
	const int n = *gNumLeaves;
	if (n < 2)
	{
		//	(no internal node: the root is leaf 0, or with no leaf -1, as build() has it)
		if (B4_GRID_STRIDE_FIRST == 0)
			*rootNodeIndex = n - 1;
		return;
	}
	for (int i = B4_GRID_STRIDE_FIRST; i < n - 1; i += B4_GRID_STRIDE_STEP)
		buildBinaryRadixTreeInternalNode(i, n - 1, prefixes, prefixLengths, childNodes, internalParents,
										 rootNodeIndex);
}

//	(past L1: another block of the same launch wrote it)
__device__ __forceinline__ b4_AabbCL loadAabbFromL2(const b4_AabbCL* p)
{
	const float4* f = reinterpret_cast<const float4*>(p);
	const float4 lo = __ldcg(f), hi = __ldcg(f + 1);
	b4_AabbCL a;
	a.m_min = b4_cuMakeFloat4(lo.x, lo.y, lo.z, lo.w);
	a.m_max = b4_cuMakeFloat4(hi.x, hi.y, hi.z, hi.w);
	return a;
}

//	The internal nodes' AABBs bottom-up, in one launch whatever the depth (Karras 2012): each
//	leaf's thread walks up from its parent; of a node's two children the second to get there
//	merges them and goes on, the first stops. (buildBinaryRadixTreeAabbsRecursive instead
//	launches once per level, which needs the depth on the host.)
__global__ void buildAabbsBottomUpImpl(const SortDataCL* leaves, const int* leafParents, const int* internalParents,
									   const b4_cuInt2* childNodes, const b4_AabbCL* leafAabbs,
									   b4_AabbCL* internalAabbs, int* visits, const int* gNumLeaves)
{
	const int n = *gNumLeaves;
	if (n < 2)
		return;
	for (int leaf = B4_GRID_STRIDE_FIRST; leaf < n; leaf += B4_GRID_STRIDE_STEP)
	{
		int node = leafParents[leaf];
		while (node >= 0)  // (the root's parent is B4_PLBVH_ROOT_NODE_MARKER)
		{
			//	(the child's AABB this thread wrote, before the count that hands it on)
			__threadfence();
			if (atomicAdd(&visits[node], 1) == 0)
				break;
			const b4_cuInt2 children = childNodes[node];
			b4_AabbCL a[2];
			for (int k = 0; k < 2; ++k)
			{
				const int child = k ? children.y : children.x;
				const int index = getIndexWithInternalNodeMarkerRemoved(child);
				a[k] = b4_cuIsLeafNode(child) ? leafAabbs[leaves[index].m_value] : loadAabbFromL2(&internalAabbs[index]);
			}
			b4_AabbCL merged;
			merged.m_min = b4_Min(a[0].m_min, a[1].m_min);
			merged.m_max = b4_Max(a[0].m_max, a[1].m_max);
			internalAabbs[node] = merged;
			node = internalParents[node];
		}
	}
}

__global__ void leafIndexRangesCountedImpl(const b4_cuInt2* childNodes, b4_cuInt2* ranges, const int* gNumLeaves)
{
	const int numInternalNodes = *gNumLeaves - 1;
	for (int i = B4_GRID_STRIDE_FIRST; i < numInternalNodes; i += B4_GRID_STRIDE_STEP)
		findLeafIndexRange(i, childNodes, ranges);
}

__global__ void calculateOverlappingPairsCountedImpl(const b4_AabbCL* rigidAabbs, const int* rootNodeIndex,
													 const b4_cuInt2* childNodes, const b4_AabbCL* internalNodeAabbs,
													 const b4_cuInt2* leafIndexRanges, const SortDataCL* leaves,
													 int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs,
													 const int* gNumLeaves, SapPairFilter filter)
{
	const int n = *gNumLeaves;
	if (n < 2)
		return;
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
		plbvhQueryOverlappingPairs(i, rigidAabbs, rootNodeIndex, childNodes, internalNodeAabbs, leafIndexRanges,
								   leaves, out_numPairs, out_overlappingPairs, maxPairs, filter);
}

__global__ void largeAabbAabbTestCountedImpl(const b4_AabbCL* smallAabbs, const b4_AabbCL* largeAabbs,
											 int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs,
											 const int* gNumLarge, const int* gNumSmall, SapPairFilter filter)
{
	const int numLarge = *gNumLarge, n = *gNumSmall;
	if (numLarge <= 0)
		return;
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
		plbvhTestLargeAabbs(smallAabbs[i], largeAabbs, numLarge, out_numPairs, out_overlappingPairs, maxPairs, filter);
}

}  // namespace

void separateAabbsCounted(int capacity, const b4_AabbCL* unseparatedAabbs, const int* aabbIndices,
						  b4_AabbCL* out_aabbs, const int* gNum, cudaStream_t stream)
{
	if (const int blocks = b4_GridStrideBlocks(capacity, kCountedBlock))
		B4_LAUNCH(separateAabbsCountedImpl, blocks, kCountedBlock, 0, stream)(unseparatedAabbs, aabbIndices, out_aabbs, gNum);
}

int mergedAabbCountedPartials(int capacity) { return std::max(1, b4_GridStrideBlocks(capacity, kCountedBlock)); }

void separateAndMergeAabbsCounted(int capacity, const b4_AabbCL* unseparatedAabbs, const int* aabbIndices,
								  b4_AabbCL* out_aabbs, const int* gNum, b4_AabbCL* out_merged, cudaStream_t stream)
{
#ifdef __EMSCRIPTEN__
	(void)capacity;
	(void)stream;
	const int n = gNum ? *gNum : 0;
	const float inf = __int_as_float(0x7f800000);
	b4_cuFloat4 lo = b4_cuMakeFloat4(inf, inf, inf, inf);
	b4_cuFloat4 hi = b4_cuMakeFloat4(-inf, -inf, -inf, -inf);
	for (int i = 0; i < n; ++i)
	{
		const b4_AabbCL aabb = unseparatedAabbs[aabbIndices[i]];
		out_aabbs[i] = aabb;
		lo = b4_Min(lo, aabb.m_min);
		hi = b4_Max(hi, aabb.m_max);
	}
	out_merged[0].m_min = lo;
	out_merged[0].m_max = hi;
	return;
#endif
	const int blocks = mergedAabbCountedPartials(capacity);
	B4_LAUNCH_COOP(separateAndMergeAabbsCountedImpl, blocks, kCountedBlock, 0, stream)(unseparatedAabbs, aabbIndices, out_aabbs,
																			gNum, out_merged);
	B4_LAUNCH_COOP(mergedAabbFinalImpl, 1, kCountedBlock, 0, stream)(out_merged, blocks);
}

void assignMortonCodesCounted(int capacity, const b4_AabbCL* aabbs, const b4_AabbCL* mergedAabb,
							  SortDataCL* out_mortonCodesAndAabbIndices, const int* gNumLeaves, cudaStream_t stream)
{
	if (const int blocks = b4_GridStrideBlocks(capacity, kCountedBlock))
		B4_LAUNCH(assignMortonCodesCountedImpl, blocks, kCountedBlock, 0, stream)(aabbs, mergedAabb,
																		   out_mortonCodesAndAabbIndices, gNumLeaves);
}

void buildBinaryRadixTreeCounted(int capacity, const SortDataCL* leaves, const b4_AabbCL* leafAabbs,
								 b4_Int64* commonPrefixes, int* commonPrefixLengths, int* leafNodeParentNodes,
								 b4_cuInt2* childNodes, int* internalNodeParentNodes, int* rootNodeIndex,
								 b4_AabbCL* internalNodeAabbs, b4_cuInt2* leafIndexRanges, int* visits,
								 const int* gNumLeaves, cudaStream_t stream)
{
	const int blocks = std::max(1, b4_GridStrideBlocks(capacity, kCountedBlock));
	B4_LAUNCH(commonPrefixesCountedImpl, blocks, kCountedBlock, 0, stream)(leaves, commonPrefixes, commonPrefixLengths, visits,
																	 gNumLeaves);
	B4_LAUNCH(leafNodesCountedImpl, blocks, kCountedBlock, 0, stream)(commonPrefixLengths, leafNodeParentNodes, childNodes,
																gNumLeaves);
	B4_LAUNCH(internalNodesCountedImpl, blocks, kCountedBlock, 0, stream)(commonPrefixes, commonPrefixLengths, childNodes,
																	internalNodeParentNodes, rootNodeIndex, gNumLeaves);
	B4_LAUNCH(buildAabbsBottomUpImpl, blocks, kCountedBlock, 0, stream)(leaves, leafNodeParentNodes, internalNodeParentNodes,
																  childNodes, leafAabbs, internalNodeAabbs, visits,
																  gNumLeaves);
	B4_LAUNCH(leafIndexRangesCountedImpl, blocks, kCountedBlock, 0, stream)(childNodes, leafIndexRanges, gNumLeaves);
}

void plbvhCalculateOverlappingPairsCounted(int capacity, const b4_AabbCL* rigidAabbs, const int* rootNodeIndex,
										   const b4_cuInt2* internalNodeChildIndices,
										   const b4_AabbCL* internalNodeAabbs,
										   const b4_cuInt2* internalNodeLeafIndexRanges,
										   const SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
										   b4_cuInt4* out_overlappingPairs, int maxPairs, const int* gNumLeaves,
										   cudaStream_t stream, SapPairFilter filter)
{
	if (const int blocks = b4_GridStrideBlocks(capacity, kCountedBlock))
		B4_LAUNCH(calculateOverlappingPairsCountedImpl, blocks, kCountedBlock, 0, stream)(
			rigidAabbs, rootNodeIndex, internalNodeChildIndices, internalNodeAabbs, internalNodeLeafIndexRanges,
			mortonCodesAndAabbIndices, out_numPairs, out_overlappingPairs, maxPairs, gNumLeaves, filter);
}

void plbvhLargeAabbAabbTestCounted(int capacity, const b4_AabbCL* smallAabbs, const b4_AabbCL* largeAabbs,
								   int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs,
								   const int* gNumLarge, const int* gNumSmall, cudaStream_t stream,
								   SapPairFilter filter)
{
	if (const int blocks = b4_GridStrideBlocks(capacity, kCountedBlock))
		B4_LAUNCH(largeAabbAabbTestCountedImpl, blocks, kCountedBlock, 0, stream)(
			smallAabbs, largeAabbs, out_numPairs, out_overlappingPairs, maxPairs, gNumLarge, gNumSmall, filter);
}

void separateAabbs(int blocks, int blockSize, b4_AabbCL* unseparatedAabbs, int* aabbIndices, b4_AabbCL* out_aabbs,
				   int numAabbsToSeparate, cudaStream_t stream)
{
	B4_LAUNCH(separateAabbsImpl, blocks, blockSize, 0, stream)(unseparatedAabbs, aabbIndices, out_aabbs, numAabbsToSeparate);
}

void findAllNodesMergedAabb(int blocks, int blockSize, b4_AabbCL* out_mergedAabb, int numAabbsNeedingMerge,
							cudaStream_t stream)
{
	B4_LAUNCH(findAllNodesMergedAabbImpl, blocks, blockSize, 0, stream)(out_mergedAabb, numAabbsNeedingMerge);
}

void assignMortonCodesAndAabbIndicies(int blocks, int blockSize, b4_AabbCL* worldSpaceAabbs,
									  b4_AabbCL* mergedAabbOfAllNodes, SortDataCL* out_mortonCodesAndAabbIndices,
									  int numAabbs, cudaStream_t stream)
{
	B4_LAUNCH(assignMortonCodesAndAabbIndiciesImpl, blocks, blockSize, 0, stream)(
		worldSpaceAabbs, mergedAabbOfAllNodes, out_mortonCodesAndAabbIndices, numAabbs);
}

void plbvhCalculateOverlappingPairs(int blocks, int blockSize, b4_AabbCL* rigidAabbs, int* rootNodeIndex,
									b4_cuInt2* internalNodeChildIndices, b4_AabbCL* internalNodeAabbs,
									b4_cuInt2* internalNodeLeafIndexRanges, SortDataCL* mortonCodesAndAabbIndices,
									int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs,
									int numQueryAabbs, cudaStream_t stream, SapPairFilter filter)
{
	B4_LAUNCH(plbvhCalculateOverlappingPairsImpl, blocks, blockSize, 0, stream)(
		rigidAabbs, rootNodeIndex, internalNodeChildIndices, internalNodeAabbs, internalNodeLeafIndexRanges,
		mortonCodesAndAabbIndices, out_numPairs, out_overlappingPairs, maxPairs, numQueryAabbs, filter);
}

void plbvhRayTraverse(int blocks, int blockSize, b4_AabbCL* rigidAabbs, int* rootNodeIndex,
					  b4_cuInt2* internalNodeChildIndices, b4_AabbCL* internalNodeAabbs,
					  b4_cuInt2* internalNodeLeafIndexRanges, SortDataCL* mortonCodesAndAabbIndices, b4_RayInfo* rays,
					  int* out_numRayRigidPairs, b4_cuInt2* out_rayRigidPairs, int maxRayRigidPairs, int numRays,
					  cudaStream_t stream)
{
	B4_LAUNCH(plbvhRayTraverseImpl, blocks, blockSize, 0, stream)(
		rigidAabbs, rootNodeIndex, internalNodeChildIndices, internalNodeAabbs, internalNodeLeafIndexRanges,
		mortonCodesAndAabbIndices, rays, out_numRayRigidPairs, out_rayRigidPairs, maxRayRigidPairs, numRays);
}

void plbvhLargeAabbAabbTest(int blocks, int blockSize, b4_AabbCL* smallAabbs, b4_AabbCL* largeAabbs, int* out_numPairs,
							b4_cuInt4* out_overlappingPairs, int maxPairs, int numLargeAabbRigids,
							int numSmallAabbRigids, cudaStream_t stream, SapPairFilter filter)
{
	B4_LAUNCH(plbvhLargeAabbAabbTestImpl, blocks, blockSize, 0, stream)(smallAabbs, largeAabbs, out_numPairs,
																 out_overlappingPairs, maxPairs, numLargeAabbRigids,
																 numSmallAabbRigids, filter);
}

void plbvhQueryExternalBvh(int blocks, int blockSize, const b4_AabbCL* queryAabbs, const b4_AabbCL* treeLeafAabbs,
						   const int* rootNodeIndex, const b4_cuInt2* internalNodeChildIndices,
						   const b4_AabbCL* internalNodeAabbs, const SortDataCL* mortonCodesAndAabbIndices,
						   int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs, int numQueryAabbs,
						   cudaStream_t stream, SapPairFilter filter)
{
	B4_LAUNCH(plbvhQueryExternalBvhImpl, blocks, blockSize, 0, stream)(
		queryAabbs, treeLeafAabbs, rootNodeIndex, internalNodeChildIndices, internalNodeAabbs,
		mortonCodesAndAabbIndices, out_numPairs, out_overlappingPairs, maxPairs, numQueryAabbs, filter);
}

void plbvhLargeAabbRayTest(int blocks, int blockSize, b4_AabbCL* largeRigidAabbs, b4_RayInfo* rays,
						   int* out_numRayRigidPairs, b4_cuInt2* out_rayRigidPairs, int numLargeAabbRigids,
						   int maxRayRigidPairs, int numRays, cudaStream_t stream)
{
	B4_LAUNCH(plbvhLargeAabbRayTestImpl, blocks, blockSize, 0, stream)(largeRigidAabbs, rays, out_numRayRigidPairs,
																out_rayRigidPairs, numLargeAabbRigids,
																maxRayRigidPairs, numRays);
}

void computeAdjacentPairCommonPrefix(int blocks, int blockSize, SortDataCL* mortonCodesAndAabbIndices,
									 b4_Int64* out_commonPrefixes, int* out_commonPrefixLengths,
									 int numInternalNodes, cudaStream_t stream)
{
	B4_LAUNCH(computeAdjacentPairCommonPrefixImpl, blocks, blockSize, 0, stream)(
		mortonCodesAndAabbIndices, out_commonPrefixes, out_commonPrefixLengths, numInternalNodes);
}

void buildBinaryRadixTreeLeafNodes(int blocks, int blockSize, int* commonPrefixLengths, int* out_leafNodeParentNodes,
								   b4_cuInt2* out_childNodes, int numLeafNodes, cudaStream_t stream)
{
	B4_LAUNCH(buildBinaryRadixTreeLeafNodesImpl, blocks, blockSize, 0, stream)(commonPrefixLengths, out_leafNodeParentNodes,
																		out_childNodes, numLeafNodes);
}

void buildBinaryRadixTreeInternalNodes(int blocks, int blockSize, b4_Int64* commonPrefixes, int* commonPrefixLengths,
									   b4_cuInt2* out_childNodes, int* out_internalNodeParentNodes,
									   int* out_rootNodeIndex, int numInternalNodes, cudaStream_t stream)
{
	B4_LAUNCH(buildBinaryRadixTreeInternalNodesImpl, blocks, blockSize, 0, stream)(
		commonPrefixes, commonPrefixLengths, out_childNodes, out_internalNodeParentNodes, out_rootNodeIndex,
		numInternalNodes);
}

void findDistanceFromRoot(int blocks, int blockSize, int* rootNodeIndex, int* internalNodeParentNodes,
						  int* out_maxDistanceFromRoot, int* out_distanceFromRoot, int numInternalNodes,
						  cudaStream_t stream)
{
#ifdef __EMSCRIPTEN__
	(void)blocks;
	(void)blockSize;
	(void)rootNodeIndex;
	(void)stream;
	int maxDist = 0;
	for (int i = 0; i < numInternalNodes; ++i)
	{
		int d = 0;
		int parent = internalNodeParentNodes[i];
		while (parent != B4_PLBVH_ROOT_NODE_MARKER)
		{
			parent = internalNodeParentNodes[parent];
			++d;
		}
		out_distanceFromRoot[i] = d;
		if (d > maxDist) maxDist = d;
	}
	if (out_maxDistanceFromRoot) *out_maxDistanceFromRoot = maxDist;
	return;
#endif
	B4_LAUNCH_COOP(findDistanceFromRootImpl, blocks, blockSize, 0, stream)(rootNodeIndex, internalNodeParentNodes,
															   out_maxDistanceFromRoot, out_distanceFromRoot,
															   numInternalNodes);
}

void buildBinaryRadixTreeAabbsRecursive(int blocks, int blockSize, int* distanceFromRoot,
										SortDataCL* mortonCodesAndAabbIndices, b4_cuInt2* childNodes,
										b4_AabbCL* leafNodeAabbs, b4_AabbCL* internalNodeAabbs,
										int maxDistanceFromRoot, int processedDistance, int numInternalNodes,
										cudaStream_t stream)
{
	B4_LAUNCH(buildBinaryRadixTreeAabbsRecursiveImpl, blocks, blockSize, 0, stream)(
		distanceFromRoot, mortonCodesAndAabbIndices, childNodes, leafNodeAabbs, internalNodeAabbs,
		maxDistanceFromRoot, processedDistance, numInternalNodes);
}

void findLeafIndexRanges(int blocks, int blockSize, b4_cuInt2* internalNodeChildNodes, b4_cuInt2* out_leafIndexRanges,
						 int numInternalNodes, cudaStream_t stream)
{
	B4_LAUNCH(findLeafIndexRangesImpl, blocks, blockSize, 0, stream)(internalNodeChildNodes, out_leafIndexRanges,
															  numInternalNodes);
}

}  // namespace b4_cuda
