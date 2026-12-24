// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Distances between convex hulls by the GJK ports, one thread per query. See b4_ConvexDistanceCUDA.h. The kernels are
templates on the method, so each port is compiled on its own, with only the registers and stack it needs.
The MuJoCo method kernels live in convex_distance_mujoco_cuda.cu so they compile in parallel.
*/
#include "convex_distance_impl_cuda.h"

namespace b4_cuda
{
namespace
{
using convex_distance_detail::convexOfBody;
using convex_distance_detail::convexOfHull;
using convex_distance_detail::launchBodies;
using convex_distance_detail::launchHulls;
using convex_distance_detail::toAnswer;

__device__ b4_cuConvexDistance penetration(const b4_gjk::Convex& a, const b4_gjk::Convex& b, const b4_cuGjkSimplex& s)
{
	return toAnswer(b4_gjk::bullet::epa(a, b, *reinterpret_cast<const b4_gjk::bullet::Simplex*>(&s)), a, b);
}

__global__ void convexPenetrationBodiesKernelImpl(const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
												  const b4_cuCollidable_t* collidables,
												  const b4_cuConvexPolyhedronData_t* polyhedra,
												  const b4_cuFloat4* vertices, b4_cuGjkStage stage, b4_cuConvexDistance* out)
{
	int k = get_global_id(0);
	if (k >= *stage.numOverlaps) return;
	int i = stage.overlaps[k];
	const b4_cuRigidBodyData_t& bodyA = bodies[pairs[i].x];
	const b4_cuRigidBodyData_t& bodyB = bodies[pairs[i].y];
	const b4_cuCollidable_t& colA = collidables[bodyA.m_collidableIdx];
	const b4_cuCollidable_t& colB = collidables[bodyB.m_collidableIdx];
	out[i] = penetration(convexOfBody(bodyA, polyhedra[colA.m_shapeIndex], vertices),
						 convexOfBody(bodyB, polyhedra[colB.m_shapeIndex], vertices), stage.simplexes[i]);
}

__global__ void convexPenetrationHullsKernelImpl(int numPairs, const int2* pairs, int numHulls, const int* offsets,
												 const int* counts, const float4* points, const float4* poses,
												 b4_cuGjkStage stage, b4_cuConvexDistance* out)
{
	int k = get_global_id(0);
	if (k >= *stage.numOverlaps) return;
	int i = stage.overlaps[k];
	int configuration = i / numPairs;
	int2 pair = pairs[i % numPairs];
	out[i] = penetration(convexOfHull(pair.x, configuration, numHulls, offsets, counts, points, poses),
						 convexOfHull(pair.y, configuration, numHulls, offsets, counts, points, poses), stage.simplexes[i]);
}

b4_cuGjkStage stageOrNone(const b4_cuGjkStage* stage, int method, cudaStream_t stream)
{
	b4_cuGjkStage s = {nullptr, nullptr, nullptr};
	if (!stage || method != b4_gjk::BULLET) return s;
	cudaMemsetAsync(stage->numOverlaps, 0, sizeof(int), stream);
	return *stage;
}
}  // namespace

void convexDistanceBodiesKernel(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
								const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
								const b4_cuFloat4* vertices, int method, b4_cuConvexDistance* out, cudaStream_t stream,
								const b4_cuGjkStage* stage)
{
	b4_cuGjkStage s = stageOrNone(stage, method, stream);
	if (numPairs <= 0) return;
	//	(an unknown method: -1, whose answers are NOT_IMPLEMENTED)
	switch (method)
	{
		case b4_gjk::JOLT:
			launchBodies<b4_gjk::JOLT>(numPairs, pairs, bodies, collidables, polyhedra, vertices, out, stream, s);
			break;
		case b4_gjk::MUJOCO:
			convex_distance_detail::launchBodiesMujoco(numPairs, pairs, bodies, collidables, polyhedra, vertices, out,
													   stream, s);
			break;
		case b4_gjk::BULLET:
			launchBodies<b4_gjk::BULLET>(numPairs, pairs, bodies, collidables, polyhedra, vertices, out, stream, s);
			break;
		default:
			launchBodies<-1>(numPairs, pairs, bodies, collidables, polyhedra, vertices, out, stream, s);
	}
}

void convexPenetrationBodiesKernel(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
								   const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
								   const b4_cuFloat4* vertices, const b4_cuGjkStage& stage, b4_cuConvexDistance* out,
								   cudaStream_t stream)
{
	if (numPairs <= 0) return;
	//	(a thread per query: those past the device's count of overlaps return at once)
	B4_LAUNCH(convexPenetrationBodiesKernelImpl, (numPairs + 63) / 64, 64, 0, stream)(pairs, bodies, collidables, polyhedra,
																			   vertices, stage, out);
}

void convexDistanceHullsKernel(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
							   const int* counts, const float4* points, const float4* poses, int method,
							   b4_cuConvexDistance* out, cudaStream_t stream, const b4_cuGjkStage* stage)
{
	b4_cuGjkStage s = stageOrNone(stage, method, stream);
	int n = numPairs * numConfigurations;
	if (n <= 0) return;
	switch (method)
	{
		case b4_gjk::JOLT:
			launchHulls<b4_gjk::JOLT>(numPairs, pairs, numConfigurations, numHulls, offsets, counts, points, poses, out, stream, s);
			break;
		case b4_gjk::MUJOCO:
			convex_distance_detail::launchHullsMujoco(numPairs, pairs, numConfigurations, numHulls, offsets, counts,
													  points, poses, out, stream, s);
			break;
		case b4_gjk::BULLET:
			launchHulls<b4_gjk::BULLET>(numPairs, pairs, numConfigurations, numHulls, offsets, counts, points, poses, out, stream, s);
			break;
		default:
			launchHulls<-1>(numPairs, pairs, numConfigurations, numHulls, offsets, counts, points, poses, out, stream, s);
	}
}

void convexPenetrationHullsKernel(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
								  const int* counts, const float4* points, const float4* poses, const b4_cuGjkStage& stage,
								  b4_cuConvexDistance* out, cudaStream_t stream)
{
	int n = numPairs * numConfigurations;
	if (n <= 0) return;
	B4_LAUNCH(convexPenetrationHullsKernelImpl, (n + 63) / 64, 64, 0, stream)(numPairs, pairs, numHulls, offsets, counts, points,
																	   poses, stage, out);
}

}  // namespace b4_cuda
