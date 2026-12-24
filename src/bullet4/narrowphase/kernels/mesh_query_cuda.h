// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Queries against a static scene - a triangle mesh, and optionally convex obstacles - at many poses at once, with no
world, bodies or contacts: does a set of convex pieces placed at a pose touch the scene (overlap), how far is it from
the scene (distance), and where do rays hit the triangles (ray casts, the nearest hits or all of them). The host side
is b4_MeshQueryCUDA (NarrowphaseCollision/b4_MeshQueryCUDA.h); see there for the semantics.

The scene's primitives (its triangles, then its obstacles) are the leaves of one quantized BVH in the scene's frame,
Bullet's layout as the concave meshes use it (shared/b4_CompoundMidphase.h: a node's left child follows it, an
internal node's escape index is minus the size of its subtree, a leaf holds its primitive's index).

A query is a group of convex pieces (hulls: point clouds in their own frames) placed by a 4x4 row-major pose (the
group's frame in the scene's). Each (piece, query) is a thread, all the queries' first pieces before their second
ones: the piece's box is carried into the scene's frame for the BVH, each node that overlaps it is also tested in
the piece's frame, a triangle is tested against the piece's own box (separating axes) and only then by GJK
(gjk/b4_GjkWithin.h, MMP's). A query is decided by the first of its pieces to find an overlap; the others see that
and stop.
*/
#ifndef B4_MESH_QUERY_CUDA_H
#define B4_MESH_QUERY_CUDA_H

#include <cuda_runtime.h>

//	A node of the quantized BVH: b4_QuantizedBvhNode's layout (16 bytes).
struct b4_cuMeshQueryNode
{
	unsigned short m_quantizedAabbMin[3];
	unsigned short m_quantizedAabbMax[3];
	int m_escapeIndexOrTriangleIndex;
};

//	The scene, in its own frame.
struct b4_cuMeshQueryScene
{
	const b4_cuMeshQueryNode* nodes;  //	the BVH, root first (none when the scene is empty)
	int numNodes;
	int numTriangles;				   //	primitives 0 .. numTriangles - 1: triangle i is points[3 i .. 3 i + 2]
	int numObstacles;				   //	primitive numTriangles + j: points[obstacles[j].x ..][obstacles[j].y]
	const float4* points;
	const int2* obstacles;
	float4 aabbMin;		  //	the BVH's quantization: a node's box is aabbMin + its corners / quantization
	float4 aabbMax;
	float4 quantization;
};

//	The convex pieces queries are made of. Hull h: points[hulls[h].x ..][hulls[h].y] in its own frame, its vertex graph
//	at graphs + hulls[h].z (gjk/b4_GjkWithin.h HullGraphA; hulls[h].z < 0: none, every point is tried), inside its box
//	boxes[2 h] (centre) and [2 h + 1] (half extents). Group g: members[groups[g].x ..][groups[g].y], member m the hull
//	memberHulls[m] at memberPoses[3 m .. 3 m + 2] (the rows of a 3x4 transform into the group's frame). The members are
//	tried in the order order[groups[g].x ..] (absolute member indices; null: as they are); stats[2 m] counts the
//	queries member m found touching and stats[2 m + 1] what its runs cost (of every eighth query; null: not counted).
struct b4_cuMeshQueryShapes
{
	const float4* points;
	const int4* hulls;
	const int* graphs;
	const float4* boxes;
	const int2* groups;
	const int* memberHulls;
	const float4* memberPoses;
	const int* order;
	int* stats;
	int numGroups;
	int maxGroupSize;
};

namespace b4_cuda
{
//	Query i: group groups[i] at poses[16 i ..] (4x4 row-major; the last row is not read). A group index out of range is
//	a query with no pieces.
//
//	overlap: out[i] = 1 where a piece is within `margin` of a triangle or overlaps an obstacle, else 0.
void meshQueryOverlapKernel(const b4_cuMeshQueryScene& scene, const b4_cuMeshQueryShapes& shapes, int numQueries,
							const int* groups, const float* poses, float margin, int* out, cudaStream_t stream = 0);

//	distance: out[i] the smallest distance between a piece of the query and the scene (0 for an overlap), or
//	maxDistance (>= 0) when none is smaller.
void meshQueryDistanceKernel(const b4_cuMeshQueryScene& scene, const b4_cuMeshQueryShapes& shapes, int numQueries,
							 const int* groups, const float* poses, float maxDistance, float* out, cudaStream_t stream = 0);

//	Each group's members ordered by their stats, the most touching found per cost first, into order (shapes.order's array, which the queries on the
//	same stream read before and after): the order of the next queries.
void meshQueryOrderKernel(const b4_cuMeshQueryShapes& shapes, int* order, cudaStream_t stream = 0);

//	Rays from origins[3 i] along directions[3 i] (any length, not zero) up to maxDistances[i] (or maxDistance when
//	maxDistances is null), against the triangles: the maxHits nearest hits, nearest first - distances[maxHits i ..]
//	along the unit direction (inf past the last), triangles[maxHits i ..] (-1 past the last), and if not null the
//	triangles' unit normals (normals[3 (maxHits i + k)], as the triangle's corners turn, zero past the last) and the hit
//	points (points[...], origin + distance direction, NaN past the last). The test is watertight (Woop, Benthin and
//	Wald 2013): a ray through an edge or vertex shared by triangles hits each of them, unless mergeDistance > 0, when
//	a hit within mergeDistance of one already kept is dropped (as re-casting from just past each hit drops it).
//	counts (if not null): how many hits there are within the distance in all (may be more than maxHits; the whole
//	ray is then traversed, while without counts the search stops at the maxHits-th nearest hit so far).
void meshQueryRaycastKernel(const b4_cuMeshQueryScene& scene, int numRays, const float* origins,
							const float* directions, const float* maxDistances, float maxDistance, int maxHits,
							float mergeDistance, float* distances, int* triangles, int* counts, float* normals,
							float* points, cudaStream_t stream = 0);
}  // namespace b4_cuda

#endif  //B4_MESH_QUERY_CUDA_H
