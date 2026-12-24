// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Batched shape casts and overlaps on the raycast PLBVH (query/shape_query_types.h has the inputs and outputs).

One thread per query. A cast walks the tree as a ray does (b4_bvhq::SegmentWalker, nearest subtree first, pruned by
the closest hit so far and the collision mask), its shape's start box swept along the translation; each body it reaches
gets the GJK ray cast (query/shape_cast.h, after Bullet 2's btSubsimplexConvexCast), or, if the cast starts touching or
overlapping it, conservative advancement with Bullet 2's GJK and EPA, as the host b4_SpatialQuery does. An overlap walks
the bodies whose boxes meet the shape's box (b4_bvhq::walkOverlap) and keeps those GJK/EPA finds overlapping, in body
order. A CUDA kernel, or on the CPU backend a loop over the queries on its worker threads.
*/
#ifndef B4_SHAPE_QUERY_KERNELS_CUDA_H
#define B4_SHAPE_QUERY_KERNELS_CUDA_H

#include "bullet4/query/shape_query_types.h"
#include "bullet4/raycast/kernels/ray_cast_kernels_cuda.h"

namespace b4_cuda
{
struct ShapeQueryBatch
{
	const b4_BatchShapeCast* casts;  //	castShapesBatch
	b4_BatchShapeCastHit* castResults;
	const b4_BatchShape* shapes;  //	overlapShapesBatch
	int* hitBodies;               //	maxHits per shape, ascending
	int* hitCounts;               //	per shape: how many bodies overlap it (may exceed maxHits)
	int maxHits;
	int count;
	const b4_QueryFilter* filters;  //	one per query, or nullptr: filter
	b4_QueryFilter filter;
	int anyHit;
};

void castShapesBatch(const ShapeQueryBatch& batch, const RayCastWorld& world, const RayCastTrees& trees,
					 cudaStream_t stream = 0);
void overlapShapesBatch(const ShapeQueryBatch& batch, const RayCastWorld& world, const RayCastTrees& trees,
						cudaStream_t stream = 0);
}  // namespace b4_cuda

#endif  //	B4_SHAPE_QUERY_KERNELS_CUDA_H
