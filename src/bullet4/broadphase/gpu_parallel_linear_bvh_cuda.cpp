// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/BroadphaseCollision/b4_GpuParallelLinearBvh.cpp
Initial Author Jackson Lee, 2014.
*/
#include "bullet4/broadphase/gpu_parallel_linear_bvh_cuda.h"
#include "bullet4/parallel/kernels/copy_kernels_cuda.h"

#include "bullet4/broadphase/kernels/parallel_linear_bvh_cuda.h"
#include "bullet4/common/logging.h"

#include <cstdint>
#include <cstring>

#define B4_PLBVH_WG_SIZE 64

static int b4_PlbvhBlocks(int n) { return (n + B4_PLBVH_WG_SIZE - 1) / B4_PLBVH_WG_SIZE; }

typedef b4_cuda::plbvh::b4_AabbCL b4_PlbvhAabb;

static b4_PlbvhAabb* asAabbs(const b4_CudaArray<b4_SapAabbCUDA>& a)
{
	return reinterpret_cast<b4_PlbvhAabb*>(a.getDeviceBuffer());
}
static b4_cuda::plbvh::SortDataCL* asSortData(const b4_CudaArray<b4_SortData>& a)
{
	return reinterpret_cast<b4_cuda::plbvh::SortDataCL*>(a.getDeviceBuffer());
}

b4_GpuParallelLinearBvhCUDA::b4_GpuParallelLinearBvhCUDA(cudaStream_t stream)
	: m_stream(stream),
	  m_radixSorter(stream),
	  m_rootNodeIndex(stream),
	  m_maxDistanceFromRoot(stream),
	  m_temp(stream),
	  m_internalNodeAabbs(stream),
	  m_internalNodeLeafIndexRanges(stream),
	  m_internalNodeChildNodes(stream),
	  m_internalNodeParentNodes(stream),
	  m_commonPrefixes(stream),
	  m_commonPrefixLengths(stream),
	  m_distanceFromRoot(stream),
	  m_leafNodeParentNodes(stream),
	  m_mortonCodesAndAabbIndicies(stream),
	  m_mergedAabb(stream),
	  m_leafNodeAabbs(stream),
	  m_largeAabbs(stream),
	  m_emptyLargeIndices(stream),
	  m_visits(stream)
{
	m_rootNodeIndex.resize(1);
	m_maxDistanceFromRoot.resize(1);
	m_temp.resize(1);
}

b4_GpuParallelLinearBvhCUDA::~b4_GpuParallelLinearBvhCUDA()
{
	delete m_largeBvh;
	m_largeBvh = nullptr;
}

void b4_GpuParallelLinearBvhCUDA::build(const b4_CudaArray<b4_SapAabbCUDA>& worldSpaceAabbs,
									   const b4_CudaArray<int>& smallAabbIndices,
									   const b4_CudaArray<int>& largeAabbIndices, bool deviceOnly)
{
	B4_PROFILE("b4_ParallelLinearBvh::build()");
	m_gNumLeaves = m_gNumLarge = nullptr;

	int numLargeAabbs = (int)largeAabbIndices.size();
	int numSmallAabbs = (int)smallAabbIndices.size();
	if (worldSpaceAabbs.size() == 0 || (numLargeAabbs == 0 && numSmallAabbs == 0))
	{
		//	(an empty world - a raycast before any body: no tree, and nothing to read)
		m_largeAabbs.resize(0);
		m_leafNodeAabbs.resize(0);
		m_useLargeBvh = false;
		const int rootNodeIndex = -1;
		m_rootNodeIndex.copyFromHostPointer(&rootNodeIndex, 1, 0, false);
		return;
	}

	//Since all AABBs(both large and small) are input as a contiguous array,
	//with 2 additional arrays used to indicate the indices of large and small AABBs,
	//it is necessary to separate the AABBs so that the large AABBs will not degrade the quality of the BVH.
	{
		B4_PROFILE("Separate large and small AABBs");

		m_largeAabbs.resize(numLargeAabbs);
		m_leafNodeAabbs.resize(numSmallAabbs);

		if (numLargeAabbs)
		{
			b4_cuda::separateAabbs(b4_PlbvhBlocks(numLargeAabbs), B4_PLBVH_WG_SIZE, asAabbs(worldSpaceAabbs),
								  largeAabbIndices.getDeviceBuffer(), asAabbs(m_largeAabbs), numLargeAabbs, m_stream);
		}
		if (numSmallAabbs)
		{
			b4_cuda::separateAabbs(b4_PlbvhBlocks(numSmallAabbs), B4_PLBVH_WG_SIZE, asAabbs(worldSpaceAabbs),
								  smallAabbIndices.getDeviceBuffer(), asAabbs(m_leafNodeAabbs), numSmallAabbs, m_stream);
		}
	}

	if (numLargeAabbs > 32)
	{
		if (!m_largeBvh)
			m_largeBvh = new b4_GpuParallelLinearBvhCUDA(m_stream);
		bool needLargeBuild = true;
#ifdef B4_CPU
		if (m_useLargeBvh && (int)m_largeBvh->m_leafNodeAabbs.size() == numLargeAabbs &&
			std::memcmp(m_largeAabbs.getDeviceBuffer(), m_largeBvh->m_leafNodeAabbs.getDeviceBuffer(),
						(size_t)numLargeAabbs * sizeof(b4_SapAabbCUDA)) == 0)
		{
			needLargeBuild = false;
		}
#endif
		if (needLargeBuild)
			m_largeBvh->build(worldSpaceAabbs, largeAabbIndices, m_emptyLargeIndices, deviceOnly);
		m_useLargeBvh = true;
	}
	else
	{
		m_useLargeBvh = false;
	}

	int numLeaves = numSmallAabbs;  //Number of leaves in the BVH == Number of rigid bodies with small AABBs
	int numInternalNodes = numLeaves - 1;

	if (numLeaves < 2)
	{
		//Number of leaf nodes is checked in calculateOverlappingPairs() and testRaysAgainstBvhAabbs(),
		//so it does not matter if numLeaves == 0 and rootNodeIndex == -1
		int rootNodeIndex = numLeaves - 1;
		m_rootNodeIndex.copyFromHostPointer(&rootNodeIndex, 1, 0, false);

		//Since the AABBs need to be rearranged(sorted) for the BVH construction algorithm,
		//m_mortonCodesAndAabbIndicies.m_value is used to map a sorted AABB index to the unsorted AABB index
		//instead of directly moving the AABBs. It needs to be set for the ray cast traversal kernel to work.
		if (numLeaves == 1)
		{
			b4_SortData leaf;
			leaf.m_value = 0;  //1 leaf so index is always 0; leaf.m_key does not need to be set

			m_mortonCodesAndAabbIndicies.resize(1);
			m_mortonCodesAndAabbIndicies.copyFromHostPointer(&leaf, 1, 0, false);
		}

		return;
	}

	{
		m_internalNodeAabbs.resize(numInternalNodes);
		m_internalNodeLeafIndexRanges.resize(numInternalNodes);
		m_internalNodeChildNodes.resize(numInternalNodes);
		m_internalNodeParentNodes.resize(numInternalNodes);

		m_commonPrefixes.resize(numInternalNodes);
		m_commonPrefixLengths.resize(numInternalNodes);
		m_distanceFromRoot.resize(numInternalNodes);

		m_leafNodeParentNodes.resize(numLeaves);
		m_mortonCodesAndAabbIndicies.resize(numLeaves);
		m_mergedAabb.resize(numLeaves);
	}

	//Find the merged AABB of all small AABBs; this is used to define the size of
	//each cell in the virtual grid for the next kernel(2^10 cells in each dimension).
	{
		B4_PROFILE("Find AABB of merged nodes");

		m_mergedAabb.copyFromCudaArray(m_leafNodeAabbs);  //Need to make a copy since the kernel modifies the array

		for (int numAabbsNeedingMerge = numLeaves; numAabbsNeedingMerge >= 2;
			 numAabbsNeedingMerge = numAabbsNeedingMerge / 2 + numAabbsNeedingMerge % 2)
		{
			b4_cuda::findAllNodesMergedAabb(b4_PlbvhBlocks(numAabbsNeedingMerge), B4_PLBVH_WG_SIZE, asAabbs(m_mergedAabb),
										   numAabbsNeedingMerge, m_stream);
		}
	}

	//Insert the center of the AABBs into a virtual grid,
	//then convert the discrete grid coordinates into a morton code
	{
		B4_PROFILE("Assign morton codes");

		b4_cuda::assignMortonCodesAndAabbIndicies(b4_PlbvhBlocks(numLeaves), B4_PLBVH_WG_SIZE, asAabbs(m_leafNodeAabbs),
												 asAabbs(m_mergedAabb), asSortData(m_mortonCodesAndAabbIndicies),
												 numLeaves, m_stream);
	}

	{
		B4_PROFILE("Sort leaves by morton codes");
		m_radixSorter.execute(m_mortonCodesAndAabbIndicies);
	}

	constructBinaryRadixTree(deviceOnly);

	//Since it is a sorted binary radix tree, each internal node contains a contiguous subset of leaf node indices.
	//This property is used for optimizing calculateOverlappingPairs(), to avoid testing each AABB pair twice.
	{
		B4_PROFILE("m_findLeafIndexRangesKernel");

		b4_cuda::findLeafIndexRanges(b4_PlbvhBlocks(numInternalNodes), B4_PLBVH_WG_SIZE,
									m_internalNodeChildNodes.getDeviceBuffer(),
									m_internalNodeLeafIndexRanges.getDeviceBuffer(), numInternalNodes, m_stream);
	}
}

void b4_GpuParallelLinearBvhCUDA::buildCounted(const b4_CudaArray<b4_SapAabbCUDA>& worldSpaceAabbs,
											   const int* smallAabbIndices, const int* gNumSmall, int maxSmall,
											   const int* largeAabbIndices, const int* gNumLarge, int maxLarge)
{
	B4_PROFILE("b4_ParallelLinearBvh::buildCounted()");
	m_gNumLeaves = gNumSmall;
	m_gNumLarge = gNumLarge;
	m_useLargeBvh = false;
	maxSmall = b4_Max(maxSmall, 0);
	maxLarge = b4_Max(maxLarge, 0);

	//	(the steps of build(), each over its count; the buffers sized by the capacities first, as
	//	the launches are replayed from a CUDA graph, which must not allocate)
	m_largeAabbs.resize(maxLarge);
	m_leafNodeAabbs.resize(maxSmall);
	const int maxInternalNodes = b4_Max(maxSmall - 1, 1);
	const int alignment = b4_RadixSort32CUDA::DATA_ALIGNMENT;
	const int sortCapacity = (maxSmall + alignment - 1) / alignment * alignment;
	if (maxSmall)
	{
		m_internalNodeAabbs.resize(maxInternalNodes);
		m_internalNodeLeafIndexRanges.resize(maxInternalNodes);
		m_internalNodeChildNodes.resize(maxInternalNodes);
		m_internalNodeParentNodes.resize(maxInternalNodes);
		m_commonPrefixes.resize(maxInternalNodes);
		m_commonPrefixLengths.resize(maxInternalNodes);
		m_visits.resize(maxInternalNodes);
		m_leafNodeParentNodes.resize(maxSmall);
		//	(the sort of a count on the device sorts whole multiples of DATA_ALIGNMENT)
		m_mortonCodesAndAabbIndicies.resize(sortCapacity);
		m_mergedAabb.resize(1 + b4_cuda::mergedAabbCountedPartials(maxSmall));
		m_radixSorter.reserveForSize(sortCapacity);
	}

	auto launches = [&]() {
		if (maxLarge)
			b4_cuda::separateAabbsCounted(maxLarge, asAabbs(worldSpaceAabbs), largeAabbIndices, asAabbs(m_largeAabbs),
										   gNumLarge, m_stream);
		if (!maxSmall)
			return;
		b4_cuda::separateAndMergeAabbsCounted(maxSmall, asAabbs(worldSpaceAabbs), smallAabbIndices,
											   asAabbs(m_leafNodeAabbs), gNumSmall, asAabbs(m_mergedAabb), m_stream);
		b4_cuda::assignMortonCodesCounted(maxSmall, asAabbs(m_leafNodeAabbs), asAabbs(m_mergedAabb),
										   asSortData(m_mortonCodesAndAabbIndicies), gNumSmall, m_stream);
		m_radixSorter.executeMostlySmall(m_mortonCodesAndAabbIndicies, gNumSmall, 32);
		b4_cuda::buildBinaryRadixTreeCounted(
			maxSmall, asSortData(m_mortonCodesAndAabbIndicies), asAabbs(m_leafNodeAabbs),
			m_commonPrefixes.getDeviceBuffer(), m_commonPrefixLengths.getDeviceBuffer(),
			m_leafNodeParentNodes.getDeviceBuffer(), m_internalNodeChildNodes.getDeviceBuffer(),
			m_internalNodeParentNodes.getDeviceBuffer(), m_rootNodeIndex.getDeviceBuffer(), asAabbs(m_internalNodeAabbs),
			m_internalNodeLeafIndexRanges.getDeviceBuffer(), m_visits.getDeviceBuffer(), gNumSmall, m_stream);
	};

	//	The launches depend on the capacities and the buffers only, the counts being on the device,
	//	so from the second build on they are replayed from a CUDA graph: one launch rather than
	//	some 35. Not when the stream is being captured already (a whole step, say).
	cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
	B4_CUDA_CHECK(cudaStreamIsCapturing(m_stream, &capture));
	unsigned long long key = m_radixSorter.workBuffersKey();
	const auto mix = [&key](unsigned long long v) { key = (key ^ v) * 1099511628211ULL; };
	for (const void* p :
		 {(const void*)worldSpaceAabbs.getDeviceBuffer(), (const void*)smallAabbIndices, (const void*)gNumSmall,
		  (const void*)largeAabbIndices, (const void*)gNumLarge, (const void*)m_largeAabbs.getDeviceBuffer(),
		  (const void*)m_leafNodeAabbs.getDeviceBuffer(), (const void*)m_internalNodeAabbs.getDeviceBuffer(),
		  (const void*)m_internalNodeLeafIndexRanges.getDeviceBuffer(),
		  (const void*)m_internalNodeChildNodes.getDeviceBuffer(), (const void*)m_internalNodeParentNodes.getDeviceBuffer(),
		  (const void*)m_commonPrefixes.getDeviceBuffer(), (const void*)m_commonPrefixLengths.getDeviceBuffer(),
		  (const void*)m_visits.getDeviceBuffer(), (const void*)m_leafNodeParentNodes.getDeviceBuffer(),
		  (const void*)m_mortonCodesAndAabbIndicies.getDeviceBuffer(), (const void*)m_mergedAabb.getDeviceBuffer(),
		  (const void*)m_rootNodeIndex.getDeviceBuffer()})
		mix((unsigned long long)(uintptr_t)p);
	mix((unsigned)maxSmall);
	mix((unsigned)maxLarge);
	mix((unsigned)sortCapacity);
	m_countedBuildGraph.runCached(m_stream, capture == cudaStreamCaptureStatusNone, key, launches);
}

void b4_GpuParallelLinearBvhCUDA::calculateOverlappingPairs(b4_CudaArray<b4_cuInt4>& out_overlappingPairs, bool deviceOnly)
{
	countOverlappingPairs(out_overlappingPairs);
	const int maxPairs = (int)out_overlappingPairs.size();
	b4_CudaArray<int>& numPairsGpu = m_temp;
	if (deviceOnly)
	{
		b4_cuda::ClampCount(numPairsGpu.getDeviceBuffer(), maxPairs, numPairsGpu.getDeviceBuffer(), m_stream, true);
		return;
	}
	int numPairs = -1;
	numPairsGpu.copyToHostPointer(&numPairs, 1);
	if (numPairs > maxPairs)
	{
		b4_Error("Error running out of pairs: numPairs = %d, maxPairs = %d.\n", numPairs, maxPairs);
		numPairs = maxPairs;
		numPairsGpu.copyFromHostPointer(&maxPairs, 1);
	}

	out_overlappingPairs.resize(numPairs);
}

void b4_GpuParallelLinearBvhCUDA::countOverlappingPairs(b4_CudaArray<b4_cuInt4>& out_overlappingPairs)
{
	int maxPairs = (int)out_overlappingPairs.size();
	b4_CudaArray<int>& numPairsGpu = m_temp;

	cudaMemsetAsync(numPairsGpu.getDeviceBuffer(), 0, sizeof(int), m_stream);

	if (m_gNumLeaves)
	{
		//	(built by buildCounted(): the counts on the device, the arrays' sizes capacities)
		const int maxLeaves = (int)m_leafNodeAabbs.size();
		if (maxLeaves > 1)
		{
			B4_PROFILE("PLBVH small-small AABB test");
			b4_cuda::plbvhCalculateOverlappingPairsCounted(
				maxLeaves, asAabbs(m_leafNodeAabbs), m_rootNodeIndex.getDeviceBuffer(),
				m_internalNodeChildNodes.getDeviceBuffer(), asAabbs(m_internalNodeAabbs),
				m_internalNodeLeafIndexRanges.getDeviceBuffer(), asSortData(m_mortonCodesAndAabbIndicies),
				numPairsGpu.getDeviceBuffer(), out_overlappingPairs.getDeviceBuffer(), maxPairs, m_gNumLeaves,
				m_stream, m_pairFilter);
		}
		if (m_largeAabbs.size() > 0 && maxLeaves > 0)
		{
			B4_PROFILE("PLBVH large-small AABB test");
			b4_cuda::plbvhLargeAabbAabbTestCounted(maxLeaves, asAabbs(m_leafNodeAabbs), asAabbs(m_largeAabbs),
													numPairsGpu.getDeviceBuffer(),
													out_overlappingPairs.getDeviceBuffer(), maxPairs, m_gNumLarge,
													m_gNumLeaves, m_stream, m_pairFilter);
		}
	}
	else
	{
		if (m_leafNodeAabbs.size() > 1)
		{
			B4_PROFILE("PLBVH small-small AABB test");

			int numQueryAabbs = (int)m_leafNodeAabbs.size();

			b4_cuda::plbvhCalculateOverlappingPairs(
				b4_PlbvhBlocks(numQueryAabbs), B4_PLBVH_WG_SIZE, asAabbs(m_leafNodeAabbs),
				m_rootNodeIndex.getDeviceBuffer(), m_internalNodeChildNodes.getDeviceBuffer(),
				asAabbs(m_internalNodeAabbs), m_internalNodeLeafIndexRanges.getDeviceBuffer(),
				asSortData(m_mortonCodesAndAabbIndicies), numPairsGpu.getDeviceBuffer(),
				out_overlappingPairs.getDeviceBuffer(), maxPairs, numQueryAabbs, m_stream, m_pairFilter);
		}

		int numLargeAabbRigids = (int)m_largeAabbs.size();
		if (numLargeAabbRigids > 0 && m_leafNodeAabbs.size() > 0)
		{
			B4_PROFILE("PLBVH large-small AABB test");

			int numQueryAabbs = (int)m_leafNodeAabbs.size();

			if (m_useLargeBvh && m_largeBvh && m_largeBvh->getNumLeaves() > 1)
			{
				b4_cuda::plbvhQueryExternalBvh(
					b4_PlbvhBlocks(numQueryAabbs), B4_PLBVH_WG_SIZE, asAabbs(m_leafNodeAabbs),
					asAabbs(m_largeBvh->m_leafNodeAabbs), m_largeBvh->m_rootNodeIndex.getDeviceBuffer(),
					m_largeBvh->m_internalNodeChildNodes.getDeviceBuffer(), asAabbs(m_largeBvh->m_internalNodeAabbs),
					asSortData(m_largeBvh->m_mortonCodesAndAabbIndicies), numPairsGpu.getDeviceBuffer(),
					out_overlappingPairs.getDeviceBuffer(), maxPairs, numQueryAabbs, m_stream, m_pairFilter);
			}
			else
			{
				b4_cuda::plbvhLargeAabbAabbTest(b4_PlbvhBlocks(numQueryAabbs), B4_PLBVH_WG_SIZE,
											   asAabbs(m_leafNodeAabbs), asAabbs(m_largeAabbs),
											   numPairsGpu.getDeviceBuffer(), out_overlappingPairs.getDeviceBuffer(),
											   maxPairs, numLargeAabbRigids, numQueryAabbs, m_stream, m_pairFilter);
			}
		}
	}
}

int b4_GpuParallelLinearBvhCUDA::readNumPairs()
{
	int count = 0;
	m_temp.copyToHostPointer(&count, 1);
	return count;
}

void b4_GpuParallelLinearBvhCUDA::testRaysAgainstBvhAabbs(const b4_CudaArray<b4_RayInfo>& rays,
														 b4_CudaArray<int>& out_numRayRigidPairs,
														 b4_CudaArray<b4_cuInt2>& out_rayRigidPairs)
{
	B4_PROFILE("PLBVH testRaysAgainstBvhAabbs()");

	int numRays = (int)rays.size();
	int maxRayRigidPairs = (int)out_rayRigidPairs.size();

	int reset = 0;
	out_numRayRigidPairs.copyFromHostPointer(&reset, 1);

	if (m_leafNodeAabbs.size() > 0 && numRays)
	{
		B4_PROFILE("PLBVH ray test small AABB");

		b4_cuda::plbvhRayTraverse(b4_PlbvhBlocks(numRays), B4_PLBVH_WG_SIZE, asAabbs(m_leafNodeAabbs),
								 m_rootNodeIndex.getDeviceBuffer(), m_internalNodeChildNodes.getDeviceBuffer(),
								 asAabbs(m_internalNodeAabbs), m_internalNodeLeafIndexRanges.getDeviceBuffer(),
								 asSortData(m_mortonCodesAndAabbIndicies),
								 reinterpret_cast<b4_cuda::plbvh::b4_RayInfo*>(rays.getDeviceBuffer()),
								 out_numRayRigidPairs.getDeviceBuffer(), out_rayRigidPairs.getDeviceBuffer(),
								 maxRayRigidPairs, numRays, m_stream);
	}

	int numLargeAabbRigids = (int)m_largeAabbs.size();
	if (numLargeAabbRigids > 0 && numRays)
	{
		B4_PROFILE("PLBVH ray test large AABB");

		if (m_useLargeBvh && m_largeBvh && m_largeBvh->getNumLeaves() > 1)
		{
			b4_cuda::plbvhRayTraverse(
				b4_PlbvhBlocks(numRays), B4_PLBVH_WG_SIZE, asAabbs(m_largeBvh->m_leafNodeAabbs),
				m_largeBvh->m_rootNodeIndex.getDeviceBuffer(), m_largeBvh->m_internalNodeChildNodes.getDeviceBuffer(),
				asAabbs(m_largeBvh->m_internalNodeAabbs), m_largeBvh->m_internalNodeLeafIndexRanges.getDeviceBuffer(),
				asSortData(m_largeBvh->m_mortonCodesAndAabbIndicies),
				reinterpret_cast<b4_cuda::plbvh::b4_RayInfo*>(rays.getDeviceBuffer()),
				out_numRayRigidPairs.getDeviceBuffer(), out_rayRigidPairs.getDeviceBuffer(), maxRayRigidPairs, numRays,
				m_stream);
		}
		else
		{
			b4_cuda::plbvhLargeAabbRayTest(b4_PlbvhBlocks(numRays), B4_PLBVH_WG_SIZE, asAabbs(m_largeAabbs),
										  reinterpret_cast<b4_cuda::plbvh::b4_RayInfo*>(rays.getDeviceBuffer()),
										  out_numRayRigidPairs.getDeviceBuffer(), out_rayRigidPairs.getDeviceBuffer(),
										  numLargeAabbRigids, maxRayRigidPairs, numRays, m_stream);
		}
	}

	//	The original reads the count back here purely to print an overflow warning.
	//	Overflow is not an error at this level - out_numRayRigidPairs carries how
	//	many pairs were wanted, and the caller grows the buffer and asks again (see
	//	b4_GpuRaycastCUDA::castRaysGPU). Reading it here would also be a pipeline
	//	stall on a value the caller reads anyway.
}

void b4_GpuParallelLinearBvhCUDA::constructBinaryRadixTree(bool deviceOnly)
{
	B4_PROFILE("b4_GpuParallelLinearBvh::constructBinaryRadixTree()");

	int numLeaves = (int)m_leafNodeAabbs.size();
	int numInternalNodes = numLeaves - 1;

	//Each internal node is placed in between 2 leaf nodes.
	{
		B4_PROFILE("m_computeAdjacentPairCommonPrefixKernel");
		b4_cuda::computeAdjacentPairCommonPrefix(b4_PlbvhBlocks(numInternalNodes), B4_PLBVH_WG_SIZE,
												asSortData(m_mortonCodesAndAabbIndicies),
												m_commonPrefixes.getDeviceBuffer(),
												m_commonPrefixLengths.getDeviceBuffer(), numInternalNodes, m_stream);
	}

	//For each leaf node, select its parent node by comparing the 2 nearest internal nodes
	{
		B4_PROFILE("m_buildBinaryRadixTreeLeafNodesKernel");
		b4_cuda::buildBinaryRadixTreeLeafNodes(b4_PlbvhBlocks(numLeaves), B4_PLBVH_WG_SIZE,
											  m_commonPrefixLengths.getDeviceBuffer(),
											  m_leafNodeParentNodes.getDeviceBuffer(),
											  m_internalNodeChildNodes.getDeviceBuffer(), numLeaves, m_stream);
	}

	//For each internal node, binary search among the other internal nodes for its parent
	{
		B4_PROFILE("m_buildBinaryRadixTreeInternalNodesKernel");
		b4_cuda::buildBinaryRadixTreeInternalNodes(b4_PlbvhBlocks(numInternalNodes), B4_PLBVH_WG_SIZE,
												  m_commonPrefixes.getDeviceBuffer(),
												  m_commonPrefixLengths.getDeviceBuffer(),
												  m_internalNodeChildNodes.getDeviceBuffer(),
												  m_internalNodeParentNodes.getDeviceBuffer(),
												  m_rootNodeIndex.getDeviceBuffer(), numInternalNodes, m_stream);
	}

	//Find the number of nodes separating each internal node and the root node
	{
		B4_PROFILE("m_findDistanceFromRootKernel");
		b4_cuda::findDistanceFromRoot(b4_PlbvhBlocks(numInternalNodes), B4_PLBVH_WG_SIZE,
									 m_rootNodeIndex.getDeviceBuffer(), m_internalNodeParentNodes.getDeviceBuffer(),
									 m_maxDistanceFromRoot.getDeviceBuffer(), m_distanceFromRoot.getDeviceBuffer(),
									 numInternalNodes, m_stream);
	}

	//Starting from the internal nodes nearest to the leaf nodes, recursively move up
	//the tree towards the root to set the AABBs of each internal node
	{
		B4_PROFILE("m_buildBinaryRadixTreeAabbsRecursiveKernel");

		// A binary radix tree over the unique 64-bit Morton/index keys has
		// at most 64 levels. Reuse the existing per-level kernels without
		// downloading the measured depth in device-only mode. Empty levels
		// return immediately; the usual exact-count path remains unchanged.
		int maxDistanceFromRoot = b4_Min(63, numInternalNodes - 1);
		if (!deviceOnly)
		{
			B4_PROFILE("copy maxDistanceFromRoot to CPU");
			m_maxDistanceFromRoot.copyToHostPointer(&maxDistanceFromRoot, 1);
		}

		for (int distanceFromRoot = maxDistanceFromRoot; distanceFromRoot >= 0; --distanceFromRoot)
		{
			//It may seem inefficient to launch a thread for each internal node when a
			//much smaller number of nodes is actually processed, but this is actually
			//faster than determining the exact nodes that are ready to merge their child AABBs.
			b4_cuda::buildBinaryRadixTreeAabbsRecursive(
				b4_PlbvhBlocks(numInternalNodes), B4_PLBVH_WG_SIZE, m_distanceFromRoot.getDeviceBuffer(),
				asSortData(m_mortonCodesAndAabbIndicies), m_internalNodeChildNodes.getDeviceBuffer(),
				asAabbs(m_leafNodeAabbs), asAabbs(m_internalNodeAabbs), maxDistanceFromRoot, distanceFromRoot,
				numInternalNodes, m_stream);
		}
	}
}
