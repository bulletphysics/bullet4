// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_GpuRobotBroadphaseCUDA.h.
*/
#include "bullet4/broadphase/gpu_robot_broadphase_cuda.h"

#include <algorithm>
#include <cfloat>

#include "bullet4/broadphase/kernels/robot_broadphase_cuda.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/common/logging.h"

b4_GpuRobotBroadphaseCUDA::b4_GpuRobotBroadphaseCUDA(cudaStream_t stream, Factory inner)
	: m_stream(stream),
	  m_factory(inner),
	  m_allAabbsGPU(stream),
	  m_smallAabbsMappingGPU(stream),
	  m_largeAabbsMappingGPU(stream),
	  m_start(stream),
	  m_members(stream),
	  m_selfCandidates(stream),
	  m_pairs(stream),
	  m_numPairs(stream)
{
	m_numPairs.resizeAndZeroAsync(2);
}

b4_GpuRobotBroadphaseCUDA::~b4_GpuRobotBroadphaseCUDA() { delete m_inner; }

void b4_GpuRobotBroadphaseCUDA::makeInner()
{
	delete m_inner;
	m_inner = m_factory(m_stream);
	m_inner->setExactCounts(m_exactCounts);
	if (m_deviceOnlyPairs)
		m_inner->setDeviceOnlyPairs(true, 0);
}

void b4_GpuRobotBroadphaseCUDA::createProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
											 int collisionFilterGroup, int collisionFilterMask)
{
	b4_SapAabbCUDA aabb;
	for (int i = 0; i < 4; i++)
	{
		aabb.m_min[i] = aabbMin[i];
		aabb.m_max[i] = aabbMax[i];
	}
	aabb.m_minIndices[3] = userPtr;
	aabb.m_signedMaxIndices[3] = m_allAabbsCPU.size();
	m_smallAabbsMappingCPU.push_back(m_allAabbsCPU.size());
	m_allAabbsCPU.push_back(aabb);
	m_large.push_back(0);
}

void b4_GpuRobotBroadphaseCUDA::createLargeProxy(const b4_Vector3& aabbMin, const b4_Vector3& aabbMax, int userPtr,
												  int collisionFilterGroup, int collisionFilterMask)
{
	b4_SapAabbCUDA aabb;
	for (int i = 0; i < 4; i++)
	{
		aabb.m_min[i] = aabbMin[i];
		aabb.m_max[i] = aabbMax[i];
	}
	aabb.m_minIndices[3] = userPtr;
	aabb.m_signedMaxIndices[3] = m_allAabbsCPU.size();
	m_largeAabbsMappingCPU.push_back(m_allAabbsCPU.size());
	m_allAabbsCPU.push_back(aabb);
	m_large.push_back(1);
}

void b4_GpuRobotBroadphaseCUDA::writeAabbsToGpu()
{
	m_allAabbsGPU.copyFromHost(m_allAabbsCPU);
	m_smallAabbsMappingGPU.copyFromHost(m_smallAabbsMappingCPU);
	m_largeAabbsMappingGPU.copyFromHost(m_largeAabbsMappingCPU);
}

void b4_GpuRobotBroadphaseCUDA::setAggregates(b4_Span<const int> bodyRobot, b4_Span<const b4_cuInt2> selfCandidates,
											   unsigned version)
{
	const int n = m_allAabbsCPU.size();
	//	the aggregates: the robots' (in the order of their first bodies), then the other small bodies, then the
	//	large ones (the inner broadphase's large proxies)
	b4_Array<b4_Array<int>> members;
	b4_HashMap<int, int> robotAggregate;
	b4_Array<int> singles, larges;
	for (int b = 0; b < n; ++b)
	{
		const int r = b < (int)bodyRobot.size() ? bodyRobot[(size_t)b] : -1;
		if (m_large[(size_t)b])
			larges.push_back(b);
		else if (r < 0)
			singles.push_back(b);
		else
		{
			bool inserted = false;
			int* agg = robotAggregate.insertIfAbsent(r, (int)members.size(), &inserted);
			if (inserted)
				members.emplace_back();
			members[(size_t)*agg].push_back(b);
		}
	}
	const int numRobots = (int)members.size();
	for (int b : singles)
	{
		members.emplace_back();
		members.back().push_back(b);
	}
	for (int b : larges)
	{
		members.emplace_back();
		members.back().push_back(b);
	}
	m_numAggregates = (int)members.size();

	b4_Array<int> start(1, 0), flat;
	flat.reserve((size_t)n);
	makeInner();
	for (int i = 0; i < m_numAggregates; ++i)
	{
		b4_Vector3 lo = b4_MakeVector3(FLT_MAX, FLT_MAX, FLT_MAX), hi = b4_MakeVector3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
		for (int b : members[i])
		{
			const b4_SapAabbCUDA& box = m_allAabbsCPU[b];
			for (int d = 0; d < 3; ++d)
			{
				lo[d] = std::min(lo[d], (b4_Scalar)box.m_min[d]);
				hi[d] = std::max(hi[d], (b4_Scalar)box.m_max[d]);
			}
			flat.push_back(b);
		}
		start.push_back((int)flat.size());
		//	(the user pointer is the aggregate: the inner broadphase's pairs are of aggregates)
		if (i >= numRobots + (int)singles.size())
			m_inner->createLargeProxy(lo, hi, i, 1, 1);
		else
			m_inner->createProxy(lo, hi, i, 1, 1);
	}
	m_inner->writeAabbsToGpu();
	m_start.resize(start.size());
	m_start.copyFromHostPointer(start.data(), start.size());
	m_members.resize(std::max<size_t>(flat.size(), 1));
	if (!flat.empty())
		m_members.copyFromHostPointer(flat.data(), flat.size());
	m_selfCandidates.resize(selfCandidates.size());
	if (!selfCandidates.empty())
		m_selfCandidates.copyFromHostPointer(selfCandidates.data(), selfCandidates.size());
	m_aggregatedProxies = n;
	m_version = version;
}

int b4_GpuRobotBroadphaseCUDA::pairCapacity(int maxPairs) const
{
	if (m_deviceOnlyPairs)
		return m_pairCapacity > 0 ? std::min(maxPairs, m_pairCapacity) : maxPairs;
	//	coarse steps, so that the launches (and a graph of them) stay the same, as the SAP broadphase's
	const int granularity = 4096;
	const int estimate = std::max(m_pairHighWater, 2 * m_allAabbsCPU.size());  // (a robot crowd's first guess)
	return std::max(1, std::min(maxPairs, ((2 * estimate) / granularity + 1) * granularity));
}

void b4_GpuRobotBroadphaseCUDA::calculateOverlappingPairs(int maxPairs)
{
	if (!m_inner || m_aggregatedProxies != m_allAabbsCPU.size())
	{
		//	(the pipeline tells the robots before each step that needs it; without, every body is a box of its own)
		if (b4_Capturing())
		{
			if (!m_warnedStale)
				b4_Error("Error: robot broadphase: bodies added within a captured step have no pairs until the next "
						  "step that is not captured\n");
			m_warnedStale = true;
		}
		else
			setAggregates(b4_Span<const int>(), b4_Span<const b4_cuInt2>(), m_version);
		if (!m_inner)
		{
			//	(nothing to pair until a step that is not captured makes the aggregates)
			m_pairs.resize(1);
			B4_CUDA_CHECK(cudaMemsetAsync(m_numPairs.getDeviceBuffer(), 0, 2 * sizeof(int), m_stream));
			return;
		}
	}
	const int* raw = m_numPairs.getDeviceBuffer() + 1;
	int* count = m_numPairs.getDeviceBuffer();
	//	the aggregates' boxes, and their pairs
	b4_cuda::robotbp::AggregateAabbs(m_numAggregates, m_start.getDeviceBuffer(), m_members.getDeviceBuffer(),
									  m_allAabbsGPU.getDeviceBuffer(), m_inner->getAllAabbsGPU().getDeviceBuffer(),
									  m_stream);
	const int innerMax = std::min(maxPairs, std::max(4096, 64 * m_numAggregates));
	m_inner->calculateOverlappingPairs(innerMax);
	const int innerCapacity = m_inner->getNumOverlap();
	m_pairCounts.poll([this](const PairCounts& c) {
		m_pairHighWater = std::max(m_pairHighWater, c.count);
		if (c.count > c.capacity)
			m_dropped += c.count - c.capacity;
	});
	int capacity = pairCapacity(maxPairs);
	int numPairs = capacity;
	for (;;)
	{
		m_pairs.resize(capacity);
		B4_CUDA_CHECK(cudaMemsetAsync((void*)raw, 0, sizeof(int), m_stream));
		b4_cuda::robotbp::ExpandPairs(innerCapacity, m_inner->getNumOverlapGpu(), m_inner->getOverlappingPairBuffer(),
									   m_start.getDeviceBuffer(), m_members.getDeviceBuffer(),
									   m_allAabbsGPU.getDeviceBuffer(), m_pairs.getDeviceBuffer(), capacity,
									   (int*)raw, m_stream);
		b4_cuda::robotbp::SelfPairs(m_selfCandidates.size(), m_selfCandidates.getDeviceBuffer(),
									 m_allAabbsGPU.getDeviceBuffer(), m_pairs.getDeviceBuffer(), capacity, (int*)raw,
									 m_stream);
		//	The count stays on the device; with exact counts (and for the first capacity) it is read back here,
		//	waiting for the stream, as the SAP broadphase's.
		if (m_deviceOnlyPairs || !(m_exactCounts || m_firstPairCount.needed()))
			break;
		int n = 0;
		B4_CUDA_CHECK(cudaMemcpyAsync(&n, raw, sizeof(int), cudaMemcpyDeviceToHost, m_stream));
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		if (n > capacity && capacity < maxPairs)
		{
			//	(more than there was room for: again, with room for them)
			m_pairHighWater = std::max(m_pairHighWater, std::min(n, maxPairs));
			capacity = pairCapacity(maxPairs);
			continue;
		}
		if (n > maxPairs)
		{
			b4_Error("Error running out of pairs: numPairs = %d, maxPairs = %d.\n", n, maxPairs);
			n = maxPairs;
		}
		m_pairHighWater = std::max(m_pairHighWater, n);
		m_firstPairCount.read(n);
		if (m_exactCounts)
			numPairs = n;
		break;
	}
	b4_cuda::robotbp::ClampPairs(raw, count, numPairs, m_stream);
	m_pairs.resize(numPairs);
	using AsyncCounts = b4_AsyncCountsCUDA<PairCounts>;
	if (!m_deviceOnlyPairs)
		m_pairCounts.issue(m_stream, {AsyncCounts::field(offsetof(PairCounts, count), raw),
									  AsyncCounts::value(offsetof(PairCounts, capacity), capacity)});
}

void b4_GpuRobotBroadphaseCUDA::calculateOverlappingPairsHost(int maxPairs)
{
	b4_Assert(0);  //	no CPU version, as the linear BVH's
}

void b4_GpuRobotBroadphaseCUDA::setExactCounts(bool exact)
{
	m_exactCounts = exact;
	if (m_inner)
		m_inner->setExactCounts(exact);
}

bool b4_GpuRobotBroadphaseCUDA::setDeviceOnlyPairs(bool enabled, int capacity)
{
	m_deviceOnlyPairs = enabled;
	m_pairCapacity = capacity;
	if (m_inner)
		m_inner->setDeviceOnlyPairs(enabled, 0);
	return true;
}

int b4_GpuRobotBroadphaseCUDA::readNumOverlap()
{
	int n = 0;
	B4_CUDA_CHECK(cudaMemcpyAsync(&n, m_numPairs.getDeviceBuffer(), sizeof(int), cudaMemcpyDeviceToHost, m_stream));
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	return n;
}

long long b4_GpuRobotBroadphaseCUDA::getDroppedPairs()
{
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	m_pairCounts.poll([this](const PairCounts& c) {
		m_pairHighWater = std::max(m_pairHighWater, c.count);
		if (c.count > c.capacity)
			m_dropped += c.count - c.capacity;
	});
	long long dropped = m_dropped;
	m_pairCounts.peek([&](const PairCounts& c) { dropped += std::max(c.count - c.capacity, 0); });
	return dropped;
}
