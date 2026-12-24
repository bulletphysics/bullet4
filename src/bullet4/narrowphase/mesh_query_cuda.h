// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Batched queries against a static scene on the GPU, apart from any world: a triangle mesh (and optionally convex
obstacles) in its own frame, under a BVH built once, asked at once about many poses of convex pieces, and about rays.

	overlap	 per query, whether a group of convex pieces (a gripper at one opening, say) placed at a pose touches the
			 scene: a piece within `margin` of a triangle, or overlapping an obstacle. Exact: MMP's GJK
			 (gjk/b4_GjkWithin.h) on every candidate the BVH and a box-triangle separating-axis test leave, no
			 contact points or manifolds; a query stops at its first touching piece. A triangle counts when a piece
			 crosses or touches it, as FCL's BVH-against-convex collision decides, so a piece wholly inside a closed
			 mesh does not (an obstacle is solid). GJK out of iterations counts as touching (conservative).
	distance per query, the smallest distance from its pieces to the scene, up to a limit (0 when touching).
	raycast	 per ray, the nearest hits on the triangles (the first, or all of them up to a number, nearest first) with
			 their triangles, normals and points, and how many there are.

Pieces are hulls: point clouds in their own frames (any points; their convex hull is the piece, no limit on its
faces). Each is kept as its hull's vertices and their graph (b4_ConvexHullComputer), for GJK's support points by hill
climbing; a flat or degenerate one as its points, all of them tried. A group is a list of hulls, each at a pose in the group's frame. A query is a group index and a 4x4 pose
(row-major, the group's frame in the scene's).

The device calls take device pointers and run on a stream, asynchronously; the scene and shapes are uploaded on the
first call after they changed (adding a hull, group or obstacle is a host call, and the BVH is rebuilt when an
obstacle is added). Kernels: kernels/b4_MeshQueryCUDA.cu. Python: metamorphysics.MeshQuery.

A query ends at its first touching piece, so the order in which a group's pieces are tried matters (a factor of 2 to
4 for a gripper, whose finger pads touch far more often than its wrist): with adaptiveOrder (the default), every call
counts, for a sample of the queries, how often each piece found one touching and what its runs cost, and then orders
each group's pieces for the next call, the most found per cost first. The answers do not depend on the order. The order is state of the object: calls on it must not overlap in
time on different streams.
*/
#ifndef B4_MESH_QUERY_CUDA_HOST_H
#define B4_MESH_QUERY_CUDA_HOST_H

#include <cuda_runtime.h>

#include <cstddef>

#include "bullet4/common/array.h"
#include "bullet4/narrowphase/kernels/mesh_query_cuda.h"

class b4_MeshQueryCUDA
{
public:
	//	The mesh: numVertices points (x, y, z) and numTriangles vertex index triples (none for a scene of obstacles).
	//	The BVH is built on the host, now.
	b4_MeshQueryCUDA(const float* vertices, int numVertices, const int* triangles, int numTriangles);
	~b4_MeshQueryCUDA();
	b4_MeshQueryCUDA(const b4_MeshQueryCUDA&) = delete;
	b4_MeshQueryCUDA& operator=(const b4_MeshQueryCUDA&) = delete;

	//	A static convex obstacle: count points in its own frame, placed by pose (the rows of a 3x4 transform into the
	//	scene's frame; null for none). Returns its primitive index (numTriangles() + the obstacle's number).
	int addObstacle(const float* points, int count, const float* pose);
	//	A convex piece: count points in its own frame. Returns its index.
	int addHull(const float* points, int count);
	//	A group of count hulls, hull hulls[i] at poses[12 i ..] (3x4 rows; null: all at the group's origin). Returns
	//	its index.
	int addGroup(const int* hulls, const float* poses, int count);

	//	Device pointers. Query i: group groups[i] at poses[16 i ..]. out[i]: 1 if it touches the scene, else 0.
	void overlap(int numQueries, const int* groups, const float* poses, float margin, int* out, cudaStream_t stream = 0);
	//	out[i]: the smallest distance from query i to the scene, or maxDistance when none is smaller.
	void distance(int numQueries, const int* groups, const float* poses, float maxDistance, float* out,
				  cudaStream_t stream = 0);
	//	See b4_cuda::meshQueryRaycastKernel. maxHits: 1 .. maxRayHits(); counts, normals, points: null if not wanted.
	void raycast(int numRays, const float* origins, const float* directions, const float* maxDistances, float maxDistance,
				 int maxHits, float mergeDistance, float* distances, int* triangles, int* counts, float* normals,
				 float* points, cudaStream_t stream = 0);

	int numTriangles() const { return m_numTriangles; }
	int numObstacles() const { return (int)m_obstacleRanges.size(); }
	int numHulls() const { return (int)m_hullRanges.size(); }
	int numGroups() const { return (int)m_groupRanges.size(); }
	int numNodes() const { return (int)m_nodes.size(); }
	static int maxRayHits();
	//	The scene on the device (uploaded first): its BVH, triangle corners and quantization, for kernels of one's own
	//	(kernels/b4_MeshQueryCUDA.h); valid while this object lives and its scene does not change.
	b4_cuMeshQueryScene deviceScene(cudaStream_t stream = 0)
	{
		upload(stream);
		return scene();
	}
	void setAdaptiveOrder(bool on) { m_adaptiveOrder = on; }
	bool adaptiveOrder() const { return m_adaptiveOrder; }
	//	Device memory held for the scene and the shapes.
	size_t deviceBytes() const;

private:
	struct Buffer
	{
		void* ptr = nullptr;
		size_t size = 0;
		void upload(const void* data, size_t bytes, cudaStream_t stream);
		void release();
	};
	void buildBvh();
	void upload(cudaStream_t stream);
	b4_cuMeshQueryScene scene() const;
	b4_cuMeshQueryShapes shapes() const;

	int m_numTriangles = 0;
	b4_Array<float4> m_points;  //	the triangles' corners, then the obstacles' points, in the scene's frame
	b4_Array<int2> m_obstacleRanges;
	b4_Array<b4_cuMeshQueryNode> m_nodes;
	float4 m_aabbMin, m_aabbMax, m_quantization;
	b4_Array<float4> m_hullPoints, m_hullBoxes, m_memberPoses;
	b4_Array<int4> m_hullRanges;  //	points offset, count, graph offset (-1: none)
	b4_Array<int2> m_groupRanges;
	b4_Array<int> m_hullGraphs;   //	the hulls' vertex graphs (gjk/b4_GjkWithin.h HullGraphA)
	b4_Array<int> m_memberHulls;
	int m_maxGroupSize = 0;
	bool m_sceneDirty = true, m_shapesDirty = true;
	bool m_adaptiveOrder = true;
	Buffer m_nodesGpu, m_pointsGpu, m_obstaclesGpu;
	Buffer m_hullPointsGpu, m_hullRangesGpu, m_hullBoxesGpu, m_groupRangesGpu, m_memberHullsGpu, m_memberPosesGpu;
	Buffer m_hullGraphsGpu;
	Buffer m_orderGpu, m_hitsGpu;  //	the members' order, and their counts (adaptiveOrder)
};

#endif  //B4_MESH_QUERY_CUDA_HOST_H
