// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The compound midphase's BVH version (B4_COMPOUND_MIDPHASE_BVH): for every
broadphase pair with a compound in it, the children worth handing to the
narrowphase. See Metamorphysics/shared/b4_CompoundMidphase.h.
*/
#ifndef B4_COMPOUND_MIDPHASE_CUDA_H
#define B4_COMPOUND_MIDPHASE_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/aabb.h"
#include "bullet4/shared/compound_midphase.h"
#include "bullet4/shared/sat_bvh_data.h"

namespace b4_cuda
{
///	A warp per pair. Compound-compound and compound-convex pairs (child indices
///	in the shared child array, -1 for a side that is not a compound) are appended
///	to compoundPairsOut, as findCompoundPairsKernel appends them; compound-mesh
///	pairs to concavePairsOut as (mesh body, compound body, triangle, child), as
///	bvhTraversalKernel appends them. numPairsLaunch sizes the grid; the real
///	count is numPairs, or *gNumPairs when that is given.
void compoundMidphaseKernel(int numPairsLaunch, const b4_cuInt4* pairs, const narrowphase::BodyData* rigidBodies,
							const narrowphase::btCollidableGpu* collidables, const b4_cuAabb_t* aabbLocalSpace,
							const narrowphase::b4_cuQuantizedBvhNode* quantizedNodes,
							const narrowphase::b4_cuBvhInfo* bvhInfos, b4_cuInt4* compoundPairsOut,
							int* numCompoundPairsOut, int compoundPairCapacity, b4_cuInt4* concavePairsOut,
							int* numConcavePairsOut, int concavePairCapacity, int numPairs, cudaStream_t stream = 0,
							const int* gNumPairs = 0, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f},
							//	(given, the pairs of a compound of one child that primitiveContactsKernel takes - it
							//	was given them too - are left: narrowphase::singleChildCapsulePair)
							const narrowphase::btGpuChildShape* childShapes = nullptr);
}  // namespace b4_cuda

#endif  //B4_COMPOUND_MIDPHASE_CUDA_H
