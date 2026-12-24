// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/kernels/parallelLinearBvh.cl
Initial Author Jackson Lee, 2014.
*/
#ifndef B4_PARALLEL_LINEAR_BVH_CUDA_H
#define B4_PARALLEL_LINEAR_BVH_CUDA_H

#include "bullet4/broadphase/kernels/sap_kernels_cuda.h"
#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
namespace plbvh
{
typedef float b4_Scalar;
typedef b4_cuFloat4 b4_Vector3;
typedef long long b4_Int64;

struct SortDataCL
{
	unsigned int m_key;
	unsigned int m_value;
};

//	This .cl declares its own AABB type, same layout as sap.cl's btAabbCL.
struct b4_AabbCL
{
	union
	{
		b4_cuFloat4 m_min;
		float m_minElems[4];
		int m_minIndices[4];
	};
	union
	{
		b4_cuFloat4 m_max;
		float m_maxElems[4];
		int m_maxIndices[4];
	};
};

//	From rayCastKernels.cl
struct b4_RayInfo
{
	b4_cuFloat4 m_from;
	b4_cuFloat4 m_to;
};

#define B4_PLVBH_TRAVERSE_MAX_STACK_SIZE 128
#define B4_PLBVH_INVALID_COMMON_PREFIX 128
#define B4_PLBVH_ROOT_NODE_MARKER -1

}  // namespace plbvh

void separateAabbs(int blocks, int blockSize, plbvh::b4_AabbCL* unseparatedAabbs, int* aabbIndices,
				   plbvh::b4_AabbCL* out_aabbs, int numAabbsToSeparate, cudaStream_t stream = 0);

void findAllNodesMergedAabb(int blocks, int blockSize, plbvh::b4_AabbCL* out_mergedAabb, int numAabbsNeedingMerge,
							cudaStream_t stream = 0);

void assignMortonCodesAndAabbIndicies(int blocks, int blockSize, plbvh::b4_AabbCL* worldSpaceAabbs,
									  plbvh::b4_AabbCL* mergedAabbOfAllNodes,
									  plbvh::SortDataCL* out_mortonCodesAndAabbIndices, int numAabbs,
									  cudaStream_t stream = 0);

void plbvhCalculateOverlappingPairs(int blocks, int blockSize, plbvh::b4_AabbCL* rigidAabbs, int* rootNodeIndex,
									b4_cuInt2* internalNodeChildIndices, plbvh::b4_AabbCL* internalNodeAabbs,
									b4_cuInt2* internalNodeLeafIndexRanges,
									plbvh::SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
									b4_cuInt4* out_overlappingPairs, int maxPairs, int numQueryAabbs,
									cudaStream_t stream = 0, SapPairFilter filter = {});

void plbvhRayTraverse(int blocks, int blockSize, plbvh::b4_AabbCL* rigidAabbs, int* rootNodeIndex,
					  b4_cuInt2* internalNodeChildIndices, plbvh::b4_AabbCL* internalNodeAabbs,
					  b4_cuInt2* internalNodeLeafIndexRanges, plbvh::SortDataCL* mortonCodesAndAabbIndices,
					  plbvh::b4_RayInfo* rays, int* out_numRayRigidPairs, b4_cuInt2* out_rayRigidPairs,
					  int maxRayRigidPairs, int numRays, cudaStream_t stream = 0);

void plbvhLargeAabbAabbTest(int blocks, int blockSize, plbvh::b4_AabbCL* smallAabbs, plbvh::b4_AabbCL* largeAabbs,
							int* out_numPairs, b4_cuInt4* out_overlappingPairs, int maxPairs, int numLargeAabbRigids,
							int numSmallAabbRigids, cudaStream_t stream = 0, SapPairFilter filter = {});

///	Queries each AABB in queryAabbs[0 .. numQueryAabbs) against an external PLBVH (typically built
///	over large/static AABBs), emitting (leafBody, queryBody, -1, -1) pairs in O(N log M).
void plbvhQueryExternalBvh(int blocks, int blockSize, const plbvh::b4_AabbCL* queryAabbs,
						   const plbvh::b4_AabbCL* treeLeafAabbs, const int* rootNodeIndex,
						   const b4_cuInt2* internalNodeChildIndices, const plbvh::b4_AabbCL* internalNodeAabbs,
						   const plbvh::SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
						   b4_cuInt4* out_overlappingPairs, int maxPairs, int numQueryAabbs, cudaStream_t stream = 0,
						   SapPairFilter filter = {});

void plbvhLargeAabbRayTest(int blocks, int blockSize, plbvh::b4_AabbCL* largeRigidAabbs, plbvh::b4_RayInfo* rays,
						   int* out_numRayRigidPairs, b4_cuInt2* out_rayRigidPairs, int numLargeAabbRigids,
						   int maxRayRigidPairs, int numRays, cudaStream_t stream = 0);

void computeAdjacentPairCommonPrefix(int blocks, int blockSize, plbvh::SortDataCL* mortonCodesAndAabbIndices,
									 plbvh::b4_Int64* out_commonPrefixes, int* out_commonPrefixLengths,
									 int numInternalNodes, cudaStream_t stream = 0);

void buildBinaryRadixTreeLeafNodes(int blocks, int blockSize, int* commonPrefixLengths, int* out_leafNodeParentNodes,
								   b4_cuInt2* out_childNodes, int numLeafNodes, cudaStream_t stream = 0);

void buildBinaryRadixTreeInternalNodes(int blocks, int blockSize, plbvh::b4_Int64* commonPrefixes,
									   int* commonPrefixLengths, b4_cuInt2* out_childNodes,
									   int* out_internalNodeParentNodes, int* out_rootNodeIndex,
									   int numInternalNodes, cudaStream_t stream = 0);

void findDistanceFromRoot(int blocks, int blockSize, int* rootNodeIndex, int* internalNodeParentNodes,
						  int* out_maxDistanceFromRoot, int* out_distanceFromRoot, int numInternalNodes,
						  cudaStream_t stream = 0);

void buildBinaryRadixTreeAabbsRecursive(int blocks, int blockSize, int* distanceFromRoot,
										plbvh::SortDataCL* mortonCodesAndAabbIndices, b4_cuInt2* childNodes,
										plbvh::b4_AabbCL* leafNodeAabbs, plbvh::b4_AabbCL* internalNodeAabbs,
										int maxDistanceFromRoot, int processedDistance, int numInternalNodes,
										cudaStream_t stream = 0);

void findLeafIndexRanges(int blocks, int blockSize, b4_cuInt2* internalNodeChildNodes, b4_cuInt2* out_leafIndexRanges,
						 int numInternalNodes, cudaStream_t stream = 0);

//	A build and its queries with the counts on the device (b4_GpuParallelLinearBvhCUDA::
//	buildCounted): the same tree as the stages above, for *gNumLeaves leaves (at most capacity),
//	each launch striding over its count (b4_GridStrideCUDA.h), sized by the capacity only.

void separateAabbsCounted(int capacity, const plbvh::b4_AabbCL* unseparatedAabbs, const int* aabbIndices,
						  plbvh::b4_AabbCL* out_aabbs, const int* gNum, cudaStream_t stream);

///	The number of partial AABBs separateAndMergeAabbsCounted() writes after out_merged[0].
int mergedAabbCountedPartials(int capacity);
///	separateAabbsCounted(), and out_merged[0]: the AABB of the separated ones; out_merged has
///	1 + mergedAabbCountedPartials().
void separateAndMergeAabbsCounted(int capacity, const plbvh::b4_AabbCL* unseparatedAabbs, const int* aabbIndices,
								  plbvh::b4_AabbCL* out_aabbs, const int* gNum, plbvh::b4_AabbCL* out_merged,
								  cudaStream_t stream);

void assignMortonCodesCounted(int capacity, const plbvh::b4_AabbCL* aabbs, const plbvh::b4_AabbCL* mergedAabb,
							  plbvh::SortDataCL* out_mortonCodesAndAabbIndices, const int* gNumLeaves,
							  cudaStream_t stream);

///	The tree over the sorted leaves: topology, root, internal node AABBs (bottom-up, one launch)
///	and leaf index ranges. visits: one int per internal node.
void buildBinaryRadixTreeCounted(int capacity, const plbvh::SortDataCL* leaves, const plbvh::b4_AabbCL* leafAabbs,
								 plbvh::b4_Int64* commonPrefixes, int* commonPrefixLengths, int* leafNodeParentNodes,
								 b4_cuInt2* childNodes, int* internalNodeParentNodes, int* rootNodeIndex,
								 plbvh::b4_AabbCL* internalNodeAabbs, b4_cuInt2* leafIndexRanges, int* visits,
								 const int* gNumLeaves, cudaStream_t stream);

void plbvhCalculateOverlappingPairsCounted(int capacity, const plbvh::b4_AabbCL* rigidAabbs, const int* rootNodeIndex,
										   const b4_cuInt2* internalNodeChildIndices,
										   const plbvh::b4_AabbCL* internalNodeAabbs,
										   const b4_cuInt2* internalNodeLeafIndexRanges,
										   const plbvh::SortDataCL* mortonCodesAndAabbIndices, int* out_numPairs,
										   b4_cuInt4* out_overlappingPairs, int maxPairs, const int* gNumLeaves,
										   cudaStream_t stream, SapPairFilter filter = {});

void plbvhLargeAabbAabbTestCounted(int capacity, const plbvh::b4_AabbCL* smallAabbs,
								   const plbvh::b4_AabbCL* largeAabbs, int* out_numPairs,
								   b4_cuInt4* out_overlappingPairs, int maxPairs, const int* gNumLarge,
								   const int* gNumSmall, cudaStream_t stream, SapPairFilter filter = {});

}  // namespace b4_cuda

#endif  //B4_PARALLEL_LINEAR_BVH_CUDA_H
