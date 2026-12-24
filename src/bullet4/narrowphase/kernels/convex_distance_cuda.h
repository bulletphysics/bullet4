// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Distances between convex hulls on the GPU, by one of the GJK ports (NarrowphaseCollision/gjk/b4_GjkDistance.h):
between bodies of a world (their convex hull shapes), or between point clouds kept on their own, of any number of
points and with no limits on their faces (clearance queries, where only the points matter).

Penetration depths are a second stage (b4_gjk::bullet, NarrowphaseCollision/gjk/b4_GjkEpaBullet.h): a GJK pass with
method BULLET that is given an b4_cuGjkStage keeps each query's last simplex and lists the overlapping ones, and
the EPA kernel then runs on that list alone (read on the device: no copy back, and both fit in a CUDA graph),
replacing their answers with the penetration (distance -depth).
*/
#ifndef B4_CONVEX_DISTANCE_CUDA_H
#define B4_CONVEX_DISTANCE_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/convex_polyhedron_data.h"
#include "bullet4/shared/rigid_body_data.h"

//	One query's answer, in the world frame (struct_layout["b4_ConvexDistance"] in Python).
struct b4_cuConvexDistance
{
	b4_cuFloat4 m_pointA;	//	closest point on A
	b4_cuFloat4 m_pointB;	//	closest point on B
	b4_cuFloat4 m_normal;	//	unit, from A towards B; zero when they overlap
	float m_distance;		//	between the points; 0 when they overlap
	float m_separation;		//	a certified lower bound on the distance: the gap of their projections on the best of a
							//	few axes (b4_gjk::certifiedSeparation)
	int m_iterations;		//	GJK iterations
	int m_status;			//	b4_gjk::Status: 0 separated, 1 overlap, 2 iteration limit, 3 not a pair of convex hulls,
							//	4 EPA could not grow its polytope
};

//	GJK's last simplex by its points' vertex indices (b4_gjk::bullet::Simplex): the EPA stage's start.
struct b4_cuGjkSimplex
{
	int m_count;
	int m_indexA[4];
	int m_indexB[4];
};

//	What a BULLET GJK pass leaves for the EPA stage: per query its simplex (simplexes[query]), and the overlapping
//	queries (overlaps[0 .. numOverlaps[0]), in no particular order). The GJK kernels zero numOverlaps first, on the same
//	stream. Each array holds a slot per query of the pass.
struct b4_cuGjkStage
{
	b4_cuGjkSimplex* simplexes;
	int* overlaps;
	int* numOverlaps;
};

namespace b4_cuda
{
//	pairs[i].x, .y: body indices (the rest unused, as the broadphase's pairs). A pair whose bodies are not both convex
//	hulls gets status 3.
void convexDistanceBodiesKernel(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
								const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
								const b4_cuFloat4* vertices, int method, b4_cuConvexDistance* out, cudaStream_t stream = 0,
								const b4_cuGjkStage* stage = nullptr);

//	The EPA stage after convexDistanceBodiesKernel with method BULLET and `stage`: the same pairs and bodies.
void convexPenetrationBodiesKernel(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
								   const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
								   const b4_cuFloat4* vertices, const b4_cuGjkStage& stage, b4_cuConvexDistance* out,
								   cudaStream_t stream = 0);

//	Point clouds: hull h is points[offsets[h] ..][counts[h]] in its own frame. A configuration places all numHulls of
//	them: poses[2 (c numHulls + h)] the position, [.. + 1] the orientation (x, y, z, w). pairs[i] = (hull a, hull b);
//	out[c numPairs + i] for every configuration c.
void convexDistanceHullsKernel(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
							   const int* counts, const float4* points, const float4* poses, int method,
							   b4_cuConvexDistance* out, cudaStream_t stream = 0, const b4_cuGjkStage* stage = nullptr);

//	The EPA stage after convexDistanceHullsKernel with method BULLET and `stage` (queries numbered as out's).
void convexPenetrationHullsKernel(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
								  const int* counts, const float4* points, const float4* poses, const b4_cuGjkStage& stage,
								  b4_cuConvexDistance* out, cudaStream_t stream = 0);
}  // namespace b4_cuda

#endif  //B4_CONVEX_DISTANCE_CUDA_H
