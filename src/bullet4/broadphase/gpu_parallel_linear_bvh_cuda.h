// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/b4_GpuParallelLinearBvh.h
Initial Author Jackson Lee, 2014.

GPU Parallel Linearized Bounding Volume Hierarchy (LBVH), rebuilt every frame.
See docs/b4_GpuParallelLinearBvh.pdf for the algorithm; the stage sequence here
matches the original exactly.
*/
#ifndef B4_GPU_PARALLEL_LINEAR_BVH_CUDA_H
#define B4_GPU_PARALLEL_LINEAR_BVH_CUDA_H

#include "bullet4/broadphase/kernels/sap_kernels_cuda.h"
#include "bullet4/broadphase/sap_aabb_cuda.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include "bullet4/parallel/radix_sort32_cuda.h"
#include "bullet4/shared/cuda_math.h"

#include "bullet4/collision/narrow_phase/raycast_info.h"

class b4_GpuParallelLinearBvhCUDA
{
	cudaStream_t m_stream;

	b4_RadixSort32CUDA m_radixSorter;

	//1 element
	b4_CudaArray<int> m_rootNodeIndex;        //Most significant bit(0x80000000) is set to indicate internal node
	b4_CudaArray<int> m_maxDistanceFromRoot;  //Max number of internal nodes between an internal node and the root node
	b4_CudaArray<int> m_temp;                 //Used to hold the number of pairs in calculateOverlappingPairs()

	//1 element per internal node (number_of_internal_nodes == number_of_leaves - 1)
	b4_CudaArray<b4_SapAabbCUDA> m_internalNodeAabbs;
	b4_CudaArray<b4_cuInt2> m_internalNodeLeafIndexRanges;  //x == min leaf index, y == max leaf index
	b4_CudaArray<b4_cuInt2> m_internalNodeChildNodes;       //x == left child, y == right child; msb(0x80000000) is set to indicate internal node
	b4_CudaArray<int> m_internalNodeParentNodes;           //For parent node index, msb(0x80000000) is not set since it is always internal

	//1 element per internal node; for binary radix tree construction
	b4_CudaArray<long long> m_commonPrefixes;
	b4_CudaArray<int> m_commonPrefixLengths;
	b4_CudaArray<int> m_distanceFromRoot;  //Number of internal nodes between this node and the root

	//1 element per leaf node (leaf nodes only include small AABBs)
	b4_CudaArray<int> m_leafNodeParentNodes;                //For parent node index, msb(0x80000000) is not set since it is always internal
	b4_CudaArray<b4_SortData> m_mortonCodesAndAabbIndicies;  //m_key == morton code, m_value == aabb index in m_leafNodeAabbs
	b4_CudaArray<b4_SapAabbCUDA> m_mergedAabb;               //m_mergedAabb[0] contains the merged AABB of all leaf nodes
	b4_CudaArray<b4_SapAabbCUDA> m_leafNodeAabbs;            //Contains only small AABBs

	//1 element per large AABB, which is not stored in the small BVH
	b4_CudaArray<b4_SapAabbCUDA> m_largeAabbs;
	//	When many large (registered static) AABBs exist (> 32), index them in their own BVH so
	//	small-vs-large and ray-vs-large queries stay O(N log M) instead of scanning linearly.
	b4_GpuParallelLinearBvhCUDA* m_largeBvh = nullptr;  // owned, lazily allocated
	b4_CudaArray<int> m_emptyLargeIndices;
	bool m_useLargeBvh = false;

	//	buildCounted(): the counts of leaves and of large AABBs, on the device (0: build())
	const int* m_gNumLeaves = nullptr;
	const int* m_gNumLarge = nullptr;
	b4_CudaArray<int> m_visits;  // 1 element per internal node, for the AABBs bottom-up
	b4_CudaGraphRegionCUDA m_countedBuildGraph;  // its launches, replayed
	b4_cuda::SapPairFilter m_pairFilter;

public:
	explicit b4_GpuParallelLinearBvhCUDA(cudaStream_t stream = 0);
	virtual ~b4_GpuParallelLinearBvhCUDA();

	///Must be called before any other function
	void build(const b4_CudaArray<b4_SapAabbCUDA>& worldSpaceAabbs, const b4_CudaArray<int>& smallAabbIndices,
			   const b4_CudaArray<int>& largeAabbIndices, bool deviceOnly = false);

	///	build() of smallAabbIndices[0 .. *gNumSmall) and largeAabbIndices[0 .. *gNumLarge), the
	///	counts on the device, at most maxSmall and maxLarge: nothing is read back, and the launches
	///	depend on maxSmall and maxLarge only (each strides over its count), so a step that builds
	///	it can be captured into a CUDA graph. The same tree as build()'s, its internal nodes' AABBs
	///	merged bottom-up in one launch. calculateOverlappingPairs() then queries it with the counts
	///	on the device too. The counts must stay as they are until then.
	void buildCounted(const b4_CudaArray<b4_SapAabbCUDA>& worldSpaceAabbs, const int* smallAabbIndices,
					  const int* gNumSmall, int maxSmall, const int* largeAabbIndices, const int* gNumLarge,
					  int maxLarge);

	///	Optional world/mask filter applied before emitting overlapping pairs.
	void setPairFilter(b4_cuda::SapPairFilter filter) { m_pairFilter = filter; }

	///calculateOverlappingPairs() uses the worldSpaceAabbs parameter of build() as the query AABBs.
	///@param out_overlappingPairs The size() of this array is used to determine the max number of pairs.
	void calculateOverlappingPairs(b4_CudaArray<b4_cuInt4>& out_overlappingPairs, bool deviceOnly = false);
	///	Its pairs and their count, on the device, as found: neither clamped to the array's size
	///	nor read back (for more pairs to be appended, counting on getNumPairsGpu()).
	void countOverlappingPairs(b4_CudaArray<b4_cuInt4>& out_overlappingPairs);
	int readNumPairs();

	///	The pair count of the last calculateOverlappingPairs(), on the device.
	const int* getNumPairsGpu() const { return m_temp.getDeviceBuffer(); }
	int* getNumPairsGpu() { return m_temp.getDeviceBuffer(); }

	///	The tree as built, for queries of one's own (b4_GpuActiveBodiesCUDA): the root (the
	///	top bit set for an internal node), each internal node's children and AABB, and each
	///	leaf's index in the leaf AABBs (m_value), whose m_minIndices[3] is the body.
	const int* getRootNodeIndexGpu() const { return m_rootNodeIndex.getDeviceBuffer(); }
	const b4_cuInt2* getInternalNodeChildNodesGpu() const { return m_internalNodeChildNodes.getDeviceBuffer(); }
	const b4_SapAabbCUDA* getInternalNodeAabbsGpu() const { return m_internalNodeAabbs.getDeviceBuffer(); }
	const b4_SortData* getLeavesGpu() const { return m_mortonCodesAndAabbIndicies.getDeviceBuffer(); }
	const b4_SapAabbCUDA* getLeafNodeAabbsGpu() const { return m_leafNodeAabbs.getDeviceBuffer(); }
	///	(of build(); after buildCounted() the capacity)
	int getNumLeaves() const { return (int)m_leafNodeAabbs.size(); }
	///	The parents, for walks without a stack (raycast/kernels/bvh_query_cuda.h): each internal node's (the root's
	///	-1) and each leaf's, both internal node indices without the top bit.
	const int* getInternalNodeParentNodesGpu() const { return m_internalNodeParentNodes.getDeviceBuffer(); }
	const int* getLeafNodeParentNodesGpu() const { return m_leafNodeParentNodes.getDeviceBuffer(); }
	///	The large AABBs, kept out of the tree (m_minIndices[3]: the body), and their own tree when build() made one
	///	(more than 32 of them; otherwise nullptr).
	const b4_SapAabbCUDA* getLargeAabbsGpu() const { return m_largeAabbs.getDeviceBuffer(); }
	int getNumLargeAabbs() const { return (int)m_largeAabbs.size(); }
	const b4_GpuParallelLinearBvhCUDA* getLargeBvh() const
	{
		return (m_useLargeBvh && m_largeBvh && m_largeBvh->getNumLeaves() > 1) ? m_largeBvh : nullptr;
	}

	///@param out_numRayRigidPairs Array of length 1; contains the number of detected ray-rigid AABB intersections
	///@param out_rayRigidPairs x == ray index, y == rigid body index
	void testRaysAgainstBvhAabbs(const b4_CudaArray<b4_RayInfo>& rays, b4_CudaArray<int>& out_numRayRigidPairs,
								 b4_CudaArray<b4_cuInt2>& out_rayRigidPairs);

private:
	void constructBinaryRadixTree(bool deviceOnly);
};

#endif  //B4_GPU_PARALLEL_LINEAR_BVH_CUDA_H
