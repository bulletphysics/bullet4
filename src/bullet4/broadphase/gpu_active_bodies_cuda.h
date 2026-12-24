// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Active bodies: the broadphase, the AABBs and the solver's passes over bodies only for the
bodies that can move.

Bodies with an inverse mass of zero that stay where they are - static ones, and those an
application keeps frozen until something happens to them, as TearUp's voxels until shot -
need no new AABB, have no pairs among themselves and are not integrated. A world of 340 000
frozen voxels and one walking player otherwise spends its step on all of them: every AABB,
the whole BVH built again, 1.2 million pairs of neighbouring voxels for 8 contacts, and the
solver's passes over every body.

Each step one pass over the bodies lists the others: dynamic bodies (inverse mass not zero),
static ones away from where the static BVH has them (moved by the application: "parked"), and
for one step more those that were either (so that the solver prepares them as static again).
Then
	- the static BVH holds every body as it was when it was built. Bodies listed are masked
	  out of it. It is built again only when parked bodies pile up, when bodies are added, or
	  when asked (invalidate()): a body frozen again where it was taken from it (as TearUp's
	  reset puts them back) is static at once, without building it again;
	- the listed bodies' BVH (the broadphase's own b4_GpuParallelLinearBvhCUDA) is built
	  every step, of the listed bodies only;
	- the pairs are the listed bodies' BVH's with itself and the listed dynamic bodies' with
	  the static BVH (and with the static large bodies): no pair of two static bodies but of
	  two listed ones (frozen in this step, or parked);
	- the AABBs of the listed bodies are updated; the others' stay as they are;
	- the PGS manifold solver prepares and integrates the listed bodies only.
The counts stay on the device: every pass over the listed bodies (their AABBs, their BVH's build
and queries, the solver's passes) strides over the count a kernel wrote, its launch sized by the
number of bodies only (b4_GridStrideCUDA.h), so a step reads nothing back for them and can be
captured into a CUDA graph. Whether the static BVH is built again follows the parked count of a
step or two before, which b4_AsyncCountsCUDA hands over without waiting. B4_ACTIVE_BODIES=0
turns it all off (World.set_track_active_bodies).
*/
#ifndef B4_GPU_ACTIVE_BODIES_CUDA_H
#define B4_GPU_ACTIVE_BODIES_CUDA_H

#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"
#include "bullet4/broadphase/gpu_parallel_linear_bvh_cuda.h"
#include "bullet4/broadphase/kernels/active_bodies_cuda.h"
#include "bullet4/parallel/async_counts_cuda.h"
#include "bullet4/parallel/cuda_array.h"

class b4_GpuActiveBodiesCUDA
{
	cudaStream_t m_stream;
	b4_GpuParallelLinearBvhCUDA m_static;       // small bodies' AABBs when built
	b4_GpuParallelLinearBvhCUDA m_staticLarge;  // large (registered static) bodies' AABBs when > 32
	b4_CudaArray<int> m_emptyIndices;
	bool m_useStaticLargeTree = false;

	//	per body
	b4_CudaArray<b4_cuFloat4> m_snapPos;   // the pose the static BVH has (xyz, collidable)
	b4_CudaArray<b4_cuFloat4> m_snapQuat;
	b4_CudaArray<unsigned char> m_wasMoving;  // listed for moving last step
	b4_CudaArray<unsigned char> m_listed;     // listed this step
	b4_CudaArray<unsigned char> m_large;      // a large AABB (registered static)

	//	this step's lists and counts (b4_cuda::active::COUNT_*), on the device
	b4_CudaArray<int> m_smallList, m_largeList, m_listedBodies;
	b4_CudaArray<int> m_counts;

	//	The parked count of earlier steps, without waiting for them; with the static BVH build
	//	it was counted against (counts of steps before a build are of no use after it).
	struct PolledCounts
	{
		int parked;
		int builds;
	};
	b4_AsyncCountsCUDA<PolledCounts> m_polledCounts;
	int m_parked = 0;          // the newest polled since the last build
	long long m_classified = 0;  // (the count is handed over every few classifications)

	const b4_cuRigidBodyData_t* m_bodies = nullptr;
	int m_numBodies = -1;
	int m_numLarge = 0;  // bodies with a large AABB
	bool m_invalid = true;
	bool m_ready = false;
	bool m_builtThisStep = false;
	int m_stepsSinceBuild = 0;
	long long m_numBuilds = 0;

	void classify(bool snapshot);

public:
	explicit b4_GpuActiveBodiesCUDA(cudaStream_t stream);

	///	This step's lists, and the AABBs (in the broadphase's buffer, by body) of the listed
	///	bodies, or of all when the static BVH is built again. Reads nothing back.
	void update(int numBodies, const b4_cuRigidBodyData_t* bodies, const b4_cuCollidable_t* collidables,
				const b4_cuAabb_t* localAabbs, b4_GpuBroadphaseInterfaceCUDA& broadphase, b4_cuSpeculative spec);

	///	Appends the pairs of the listed dynamic bodies with the static bodies to pairs (as the
	///	BVH's: (a, b, -1, -1)), counting in *gNumPairs.
	void appendStaticPairs(b4_GpuBroadphaseInterfaceCUDA& broadphase, b4_cuInt4* pairs, int maxPairs, int* gNumPairs,
						   b4_cuda::SapPairFilter filter = {});

	///	The static BVH is built again at the next update (bodies changed in ways the pass does
	///	not see: their AABBs).
	void invalidate() { m_invalid = true; }

	///	update() has run (since the bodies were registered).
	bool ready() const { return m_ready; }
	///	The static BVH was built in this step's update(): every body's AABB is new.
	bool builtThisStep() const { return m_builtThisStep; }

	///	The lists, with their counts on the device (at most maxSmall(), maxLarge() and numBodies()).
	const int* smallList() const { return m_smallList.getDeviceBuffer(); }
	const int* largeList() const { return m_largeList.getDeviceBuffer(); }
	const int* listedBodies() const { return m_listedBodies.getDeviceBuffer(); }
	const int* numSmallGpu() const { return m_counts.getDeviceBuffer() + b4_cuda::active::COUNT_SMALL; }
	const int* numLargeGpu() const { return m_counts.getDeviceBuffer() + b4_cuda::active::COUNT_LARGE; }
	const int* numListedGpu() const { return m_counts.getDeviceBuffer() + b4_cuda::active::COUNT_LISTED; }
	int numBodies() const { return m_numBodies > 0 ? m_numBodies : 0; }
	int maxLarge() const { return m_numLarge; }
	int maxSmall() const { return numBodies() > m_numLarge ? numBodies() - m_numLarge : 0; }
	long long numBuilds() const { return m_numBuilds; }

	///	The last update()'s counts (b4_cuda::active::COUNT_*), read back (statistics: it waits
	///	for the stream).
	void readCounts(int counts[b4_cuda::active::NUM_COUNTS]) const;
};

#endif  // B4_GPU_ACTIVE_BODIES_CUDA_H
