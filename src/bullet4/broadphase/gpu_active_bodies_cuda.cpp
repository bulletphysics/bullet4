// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Active bodies: see the header.
*/
#include "bullet4/broadphase/gpu_active_bodies_cuda.h"
#include "bullet4/rigidbody/kernels/update_aabbs_kernel_cuda.h"

#include "bullet4/common/logging.h"

#include <algorithm>
#include <cstddef>

using namespace b4_cuda::active;

b4_GpuActiveBodiesCUDA::b4_GpuActiveBodiesCUDA(cudaStream_t stream)
	: m_stream(stream),
	  m_static(stream),
	  m_staticLarge(stream),
	  m_emptyIndices(stream),
	  m_snapPos(stream),
	  m_snapQuat(stream),
	  m_wasMoving(stream),
	  m_listed(stream),
	  m_large(stream),
	  m_smallList(stream),
	  m_largeList(stream),
	  m_listedBodies(stream),
	  m_counts(stream)
{
	m_counts.resizeAndZeroAsync(NUM_COUNTS);
}

void b4_GpuActiveBodiesCUDA::classify(bool snapshot)
{
	B4_CUDA_CHECK(cudaMemsetAsync(m_counts.getDeviceBuffer(), 0, NUM_COUNTS * sizeof(int), m_stream));
	b4_cuda::active::classify(m_numBodies, m_bodies, m_large.getDeviceBuffer(), m_snapPos.getDeviceBuffer(),
							   m_snapQuat.getDeviceBuffer(), m_wasMoving.getDeviceBuffer(), m_listed.getDeviceBuffer(),
							   m_smallList.getDeviceBuffer(), m_largeList.getDeviceBuffer(),
							   m_listedBodies.getDeviceBuffer(), m_counts.getDeviceBuffer(), snapshot, m_stream);
	//	The parked count, for a later step's decision, with the build it was counted against;
	//	every few steps, as the decision is about many steps (and writing it costs a few
	//	microseconds of the step).
	if (m_classified++ % 8)
		return;
	typedef b4_AsyncCountsCUDA<PolledCounts> Polled;
	m_polledCounts.issue(m_stream, {Polled::field(offsetof(PolledCounts, parked), m_counts.getDeviceBuffer() + COUNT_PARKED),
									Polled::value(offsetof(PolledCounts, builds), (int)m_numBuilds)});
}

void b4_GpuActiveBodiesCUDA::update(int numBodies, const b4_cuRigidBodyData_t* bodies,
									 const b4_cuCollidable_t* collidables, const b4_cuAabb_t* localAabbs,
									 b4_GpuBroadphaseInterfaceCUDA& broadphase, b4_cuSpeculative spec)
{
	B4_PROFILE("active bodies");
	m_bodies = bodies;
	m_ready = true;
	m_builtThisStep = false;
	//	(an AABB per body, in the order they were registered)
	const int n = std::min(numBodies, (int)broadphase.getAllAabbsGPU().size());
	b4_cuAabb_t* worldAabbs = reinterpret_cast<b4_cuAabb_t*>(broadphase.getAabbBufferWS());
	if (n != m_numBodies)
	{
		m_numBodies = n;
		m_snapPos.resize(n, false);
		m_snapQuat.resize(n, false);
		m_wasMoving.resizeAndZeroAsync(n);
		m_listed.resizeAndZeroAsync(n);
		m_large.resizeAndZeroAsync(n);
		const b4_CudaArray<int>& large = broadphase.getLargeAabbIndicesGPU();
		m_numLarge = (int)large.size();
		markLarge(m_numLarge, large.getDeviceBuffer(), m_large.getDeviceBuffer(), m_stream);
		m_smallList.resize(n, false);
		m_largeList.resize(n, false);
		m_listedBodies.resize(n, false);
		m_invalid = true;
	}
	if (n <= 0)
	{
		//	(none listed)
		B4_CUDA_CHECK(cudaMemsetAsync(m_counts.getDeviceBuffer(), 0, NUM_COUNTS * sizeof(int), m_stream));
		return;
	}

	//	Parked bodies (static ones the application moved) are in the listed bodies' BVH every
	//	step until the static BVH has them where they are: built again when there are many (as
	//	counted a step or two before), but not more than once a second (at 60 Hz), or now and
	//	then for a few.
	m_polledCounts.poll([this](const PolledCounts& c) {
		if (c.builds == (int)m_numBuilds)
			m_parked = c.parked;
	});
	bool build = m_invalid;
	if (!build)
	{
		++m_stepsSinceBuild;
		build = m_parked > 0 &&
				((m_parked >= std::max(1024, n / 256) && m_stepsSinceBuild >= 60) || m_stepsSinceBuild >= 600);
	}
	if (build)
	{
		B4_PROFILE("build the static BVH");
		b4_cuda::initializeGpuAabbsFull((n + 255) / 256, 256, n, const_cast<b4_cuRigidBodyData_t*>(bodies),
										const_cast<b4_cuCollidable_t*>(collidables), const_cast<b4_cuAabb_t*>(localAabbs),
										worldAabbs, m_stream, spec);
		//	(deviceOnly: the depth is not read back either)
		m_static.build(broadphase.getAllAabbsGPU(), broadphase.getSmallAabbIndicesGPU(),
					   broadphase.getLargeAabbIndicesGPU(), true);
		const b4_CudaArray<int>& largeIndices = broadphase.getLargeAabbIndicesGPU();
		if (largeIndices.size() > 32)
		{
			m_staticLarge.build(broadphase.getAllAabbsGPU(), largeIndices, m_emptyIndices, true);
			m_useStaticLargeTree = true;
		}
		else
		{
			m_useStaticLargeTree = false;
		}
		++m_numBuilds;
		m_invalid = false;
		m_stepsSinceBuild = 0;
		m_parked = 0;
		m_builtThisStep = true;
		classify(true);
		return;
	}
	classify(false);
	updateListedAabbs(n, numListedGpu(), m_listedBodies.getDeviceBuffer(), bodies, collidables, localAabbs, worldAabbs,
					  spec, m_stream);
}

void b4_GpuActiveBodiesCUDA::appendStaticPairs(b4_GpuBroadphaseInterfaceCUDA& broadphase, b4_cuInt4* pairs,
												int maxPairs, int* gNumPairs, b4_cuda::SapPairFilter filter)
{
	if (!m_ready || m_numBodies <= 0)
		return;
	B4_PROFILE("listed bodies with the static BVH");
	using namespace b4_cuda::plbvh;
	StaticTree tree;
	tree.rootNodeIndex = m_static.getRootNodeIndexGpu();
	tree.childNodes = m_static.getInternalNodeChildNodesGpu();
	tree.internalNodeAabbs = reinterpret_cast<const b4_AabbCL*>(m_static.getInternalNodeAabbsGpu());
	tree.leaves = reinterpret_cast<const SortDataCL*>(m_static.getLeavesGpu());
	tree.leafAabbs = reinterpret_cast<const b4_AabbCL*>(m_static.getLeafNodeAabbsGpu());
	tree.numLeaves = m_static.getNumLeaves();
	StaticTree largeTree{};
	if (m_useStaticLargeTree && m_staticLarge.getNumLeaves() > 1)
	{
		largeTree.rootNodeIndex = m_staticLarge.getRootNodeIndexGpu();
		largeTree.childNodes = m_staticLarge.getInternalNodeChildNodesGpu();
		largeTree.internalNodeAabbs = reinterpret_cast<const b4_AabbCL*>(m_staticLarge.getInternalNodeAabbsGpu());
		largeTree.leaves = reinterpret_cast<const SortDataCL*>(m_staticLarge.getLeavesGpu());
		largeTree.leafAabbs = reinterpret_cast<const b4_AabbCL*>(m_staticLarge.getLeafNodeAabbsGpu());
		largeTree.numLeaves = m_staticLarge.getNumLeaves();
	}
	const b4_CudaArray<int>& large = broadphase.getLargeAabbIndicesGPU();
	queryStatic(m_numBodies, numListedGpu(), m_listedBodies.getDeviceBuffer(), m_bodies, m_listed.getDeviceBuffer(),
				m_large.getDeviceBuffer(), reinterpret_cast<const b4_AabbCL*>(broadphase.getAabbBufferWS()), tree,
				largeTree, large.getDeviceBuffer(), (int)large.size(), gNumPairs, pairs, maxPairs, m_stream, filter);
}

void b4_GpuActiveBodiesCUDA::readCounts(int counts[NUM_COUNTS]) const
{
	if (!m_ready || m_numBodies <= 0)
	{
		std::fill(counts, counts + NUM_COUNTS, 0);
		return;
	}
	m_counts.copyToHostPointer(counts, NUM_COUNTS);
}
