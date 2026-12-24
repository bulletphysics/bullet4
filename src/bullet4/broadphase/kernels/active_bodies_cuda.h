// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The kernels of b4_GpuActiveBodiesCUDA: which bodies can move this step, their AABBs, and
their pairs with the static BVH. See b4_GpuActiveBodiesCUDA.h.
*/
#ifndef B4_ACTIVE_BODIES_CUDA_H
#define B4_ACTIVE_BODIES_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/update_aabbs.h"
#include "bullet4/broadphase/kernels/parallel_linear_bvh_cuda.h"

namespace b4_cuda
{
namespace active
{
//	The counts classify() leaves on the device.
enum
{
	COUNT_SMALL,   // listed bodies with a small AABB (in the BVHs)
	COUNT_LARGE,   // listed bodies with a large AABB (registered static: planes, terrain)
	COUNT_LISTED,  // all listed bodies
	COUNT_ACTIVE,  // dynamic bodies (inverse mass not zero)
	COUNT_PARKED,  // static bodies away from where the static BVH has them
	NUM_COUNTS
};

//	The static BVH, as b4_GpuParallelLinearBvhCUDA builds it.
struct StaticTree
{
	const int* rootNodeIndex;
	const b4_cuInt2* childNodes;
	const plbvh::b4_AabbCL* internalNodeAabbs;
	const plbvh::SortDataCL* leaves;     // by leaf: m_value, the index of its AABB in leafAabbs
	const plbvh::b4_AabbCL* leafAabbs;  // m_minIndices[3]: the body
	int numLeaves;
};

///	Lists the bodies that can move this step: dynamic ones, static ones away from their
///	snapshot (the pose the static BVH has them at), and those that were either last step
///	(one step more, so that the solver prepares them as static). snapshot: take every body's
///	pose as its snapshot (the static BVH is being built). counts: NUM_COUNTS, zeroed.
void classify(int numBodies, const b4_cuRigidBodyData_t* bodies, const unsigned char* large, b4_cuFloat4* snapPos,
			  b4_cuFloat4* snapQuat, unsigned char* wasMoving, unsigned char* listed, int* smallList, int* largeList,
			  int* listedBodies, int* counts, bool snapshot, cudaStream_t stream);

///	large[body] = 1 for the bodies with a large AABB (after zeroing large).
void markLarge(int numLarge, const int* largeAabbIndices, unsigned char* large, cudaStream_t stream);

///	The world AABBs of the listed bodies, listedBodies[0 .. *gNumListed) (at most numBodies; the
///	launch strides over the count, see b4_GridStrideCUDA.h).
void updateListedAabbs(int numBodies, const int* gNumListed, const int* listedBodies, const b4_cuRigidBodyData_t* bodies,
					   const b4_cuCollidable_t* collidables, const b4_cuAabb_t* localAabbs, b4_cuAabb_t* worldAabbs,
					   b4_cuSpeculative spec, cudaStream_t stream);

///	Appends the pairs of the listed dynamic bodies (listedBodies[0 .. *gNumListed), at most
///	numBodies) with the static BVH's bodies and with the static large ones (those not listed) to
///	pairs, counting in *gNumPairs. When largeTree.numLeaves > 0, static large bodies are queried
///	via largeTree instead of scanning largeAabbIndices linearly.
void queryStatic(int numBodies, const int* gNumListed, const int* listedBodies, const b4_cuRigidBodyData_t* bodies,
				 const unsigned char* listed, const unsigned char* large, const plbvh::b4_AabbCL* worldAabbs,
				 StaticTree tree, StaticTree largeTree, const int* largeAabbIndices, int numLarge, int* gNumPairs,
				 b4_cuInt4* pairs, int maxPairs, cudaStream_t stream, SapPairFilter filter = {});
}  // namespace active
}  // namespace b4_cuda

#endif  // B4_ACTIVE_BODIES_CUDA_H
