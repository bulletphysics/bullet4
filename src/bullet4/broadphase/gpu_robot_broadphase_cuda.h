// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A two-level broadphase for worlds of many robots (World(broadphase="robot_sap" or "robot_lbvh")): the pairs of
another broadphase (SAP or the linear BVH, the inner one) of one box per robot - the union of its links' boxes - and
one per other body, each pair of boxes then expanded to the pairs of their bodies whose own boxes overlap, and each
robot's own candidate link pairs (with self-collision) tested box against box.

A crowd of robots that mostly do not touch each other then costs the inner broadphase one box per robot instead of
one per link (65,536 humanoids: 65,536 boxes rather than 850,000), and its sort and sweep (or its tree) shrink
accordingly; a robot's links near each other cost the tests of its candidate pairs, not the sweep's interval overlaps
across the whole world. As Newton's aggregate broad phase and PhysX's aggregates.

To the pipeline it is a broadphase like the others: one proxy per body, the bodies' boxes (getAabbBufferWS, which
the pipeline writes each step), the pairs of bodies (x, y; z = w = -1) with their count on the device and a capacity
of maxPairs, as the linear BVH's. Which bodies make a robot, and its candidate pairs, come from the pipeline
(setAggregates, from b4_GpuArticulationsCUDA::robotAggregates) whenever the robots or the bodies change; bodies of no
robot are boxes of their own (large proxies, such as planes, the inner broadphase's large proxies).
*/
#ifndef B4_GPU_ROBOT_BROADPHASE_CUDA_H
#define B4_GPU_ROBOT_BROADPHASE_CUDA_H

#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"
#include "bullet4/common/array.h"
#include "bullet4/common/span.h"
#include "bullet4/parallel/async_counts_cuda.h"

class b4_GpuRobotBroadphaseCUDA : public b4_GpuBroadphaseInterfaceCUDA
{
public:
	using Factory = b4_GpuBroadphaseInterfaceCUDA* (*)(cudaStream_t);
	///	inner: makes the broadphase of the boxes (SAP or the linear BVH).
	b4_GpuRobotBroadphaseCUDA(cudaStream_t stream, Factory inner);
	~b4_GpuRobotBroadphaseCUDA() override;
	b4_GpuBroadphaseKind getBroadphaseKind() const override { return B4_BROADPHASE_ROBOT; }

	///	The robots: bodyRobot[body] (one per proxy, in the bodies' order), the robot of each body or -1; and the
	///	candidate pairs of each robot's own links (bodies), tested box against box. version: the caller's, to tell
	///	whether this is up to date (aggregatesVersion). Waits for the stream (uploads); not in a capture.
	void setAggregates(b4_Span<const int> bodyRobot, b4_Span<const b4_cuInt2> selfCandidates, unsigned version);
	unsigned aggregatesVersion() const { return m_version; }
	///	The proxies (bodies) setAggregates was given: a body added since needs another call.
	int aggregatedProxies() const { return m_aggregatedProxies; }
	int numProxies() const { return m_allAabbsCPU.size(); }
	int numAggregates() const { return m_numAggregates; }

	void createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr, int collisionFilterGroup,
					 int collisionFilterMask) override;
	void createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
						  int collisionFilterGroup, int collisionFilterMask) override;
	void calculateOverlappingPairs(int maxPairs) override;
	void calculateOverlappingPairsHost(int maxPairs) override;
	void writeAabbsToGpu() override;

	b4_SapAabbCUDA* getAabbBufferWS() override { return m_allAabbsGPU.getDeviceBuffer(); }
	int getNumOverlap() override { return (int)m_pairs.size(); }
	const int* getNumOverlapGpu() const override { return m_numPairs.getDeviceBuffer(); }
	void setExactCounts(bool exact) override;
	bool setDeviceOnlyPairs(bool enabled, int capacity = 0) override;
	int readNumOverlap() override;
	long long getDroppedPairs() override;
	b4_cuInt4* getOverlappingPairBuffer() override { return m_pairs.getDeviceBuffer(); }
	b4_CudaArray<b4_cuInt4>& getOverlappingPairsGPU() override { return m_pairs; }
	b4_CudaArray<int>& getSmallAabbIndicesGPU() override { return m_smallAabbsMappingGPU; }
	b4_CudaArray<int>& getLargeAabbIndicesGPU() override { return m_largeAabbsMappingGPU; }
	b4_CudaArray<b4_SapAabbCUDA>& getAllAabbsGPU() override { return m_allAabbsGPU; }
	b4_AlignedObjectArray<b4_SapAabbCUDA>& getAllAabbsCPU() override { return m_allAabbsCPU; }

private:
	cudaStream_t m_stream;
	Factory m_factory;
	b4_GpuBroadphaseInterfaceCUDA* m_inner = nullptr;  // owned; of the aggregates' boxes

	//	the bodies' proxies, as the linear BVH's (the pipeline writes the bodies' boxes into m_allAabbsGPU)
	b4_CudaArray<b4_SapAabbCUDA> m_allAabbsGPU;
	b4_AlignedObjectArray<b4_SapAabbCUDA> m_allAabbsCPU;
	b4_CudaArray<int> m_smallAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_smallAabbsMappingCPU;
	b4_CudaArray<int> m_largeAabbsMappingGPU;
	b4_AlignedObjectArray<int> m_largeAabbsMappingCPU;
	b4_Array<char> m_large;  // per proxy: a large one

	//	the aggregates: aggregate i's bodies are m_members[m_start[i]], ... m_members[m_start[i + 1] - 1]
	b4_CudaArray<int> m_start;
	b4_CudaArray<int> m_members;
	b4_CudaArray<b4_cuInt2> m_selfCandidates;
	int m_numAggregates = 0;
	int m_aggregatedProxies = -1;
	unsigned m_version = ~0u;

	b4_CudaArray<b4_cuInt4> m_pairs;
	b4_CudaArray<int> m_numPairs;  // [0] the pairs' count (clamped to the capacity), [1] the pairs found
	bool m_exactCounts = true;
	bool m_deviceOnlyPairs = false;
	int m_pairCapacity = 0;       // with device-only pairs (0: maxPairs)
	int m_pairHighWater = 0;      // the most pairs a step found, so far as read back
	long long m_dropped = 0;      // pairs that had no room, so far as read back
	bool m_warnedStale = false;
	struct PairCounts
	{
		int count;     // found
		int capacity;  // the step's
	};
	b4_AsyncCountsCUDA<PairCounts> m_pairCounts;  // read back without waiting
	b4_FirstCountCUDA m_firstPairCount;

	void makeInner();
	///	The pairs' capacity: as the SAP broadphase's, a coarse step above twice the most pairs a step found.
	int pairCapacity(int maxPairs) const;
};

#endif  //B4_GPU_ROBOT_BROADPHASE_CUDA_H
