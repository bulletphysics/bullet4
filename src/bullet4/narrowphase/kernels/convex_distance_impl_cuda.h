// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Internal shared device helpers and kernel templates for convex_distance_cuda.cu and
convex_distance_mujoco_cuda.cu (split across TUs so nvcc compiles the GJK methods in parallel).
*/
#ifndef B4_CONVEX_DISTANCE_IMPL_CUDA_H
#define B4_CONVEX_DISTANCE_IMPL_CUDA_H

#include "convex_distance_cuda.h"
#include "bullet4/narrowphase/gjk/gjk_distance.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace convex_distance_detail
{
inline __device__ b4_cuFloat4 toFloat4(b4_gjk::Vec3 v) { return b4_cuMakeFloat4(v.x, v.y, v.z, 0.f); }

static_assert(sizeof(b4_cuGjkSimplex) == sizeof(b4_gjk::bullet::Simplex), "b4_cuGjkSimplex is b4_gjk::bullet::Simplex");

inline __device__ b4_cuConvexDistance toAnswer(const b4_gjk::Result& r, const b4_gjk::Convex& a, const b4_gjk::Convex& b)
{
	b4_cuConvexDistance d;
	d.m_pointA = toFloat4(r.pointA);
	d.m_pointB = toFloat4(r.pointB);
	d.m_normal = toFloat4(r.normal);
	d.m_distance = r.distance;
	//	(overlapping: no normal, and nothing apart to bound)
	d.m_separation = r.status == b4_gjk::OVERLAP || b4_gjk::lengthSq(r.normal) < 0.25f ? 0.f
																						 : b4_gjk::certifiedSeparation(a, b, r.normal);
	d.m_iterations = r.iterations;
	d.m_status = r.status;
	return d;
}

//	Query i's answer; with a stage (method BULLET), its simplex too, and its place on the list of overlaps.
template <int Method>
inline __device__ b4_cuConvexDistance answer(const b4_gjk::Convex& a, const b4_gjk::Convex& b, int i, b4_cuGjkStage stage)
{
	if constexpr (Method != b4_gjk::BULLET)
	{
		return toAnswer(b4_gjk::distance(Method, a, b), a, b);
	}
	else
	{
		if (!stage.simplexes) return toAnswer(b4_gjk::distance(Method, a, b), a, b);
		b4_gjk::bullet::Simplex simplex;
		b4_gjk::Result r = b4_gjk::bullet::gjk(a, b, &simplex);
		stage.simplexes[i] = *reinterpret_cast<const b4_cuGjkSimplex*>(&simplex);
		if (r.status == b4_gjk::OVERLAP) stage.overlaps[atomicAdd(stage.numOverlaps, 1)] = i;
		return toAnswer(r, a, b);
	}
}

inline __device__ b4_gjk::Convex convexOfBody(const b4_cuRigidBodyData_t& body, const b4_cuConvexPolyhedronData_t& hull,
											  const b4_cuFloat4* vertices)
{
	b4_gjk::Convex c;
	c.points = reinterpret_cast<const float4*>(vertices + hull.m_vertexOffset);
	c.count = hull.m_numVertices;
	c.position = b4_gjk::makeVec3(body.m_pos.x, body.m_pos.y, body.m_pos.z);
	c.orientation = b4_gjk::makeQuat(body.m_quat.x, body.m_quat.y, body.m_quat.z, body.m_quat.w);
	return c;
}

template <int Method>
__global__ void convexDistanceBodiesKernelImpl(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
											   const b4_cuCollidable_t* collidables,
											   const b4_cuConvexPolyhedronData_t* polyhedra, const b4_cuFloat4* vertices,
											   b4_cuConvexDistance* out, b4_cuGjkStage stage)
{
	int i = get_global_id(0);
	if (i >= numPairs) return;
	const b4_cuRigidBodyData_t& bodyA = bodies[pairs[i].x];
	const b4_cuRigidBodyData_t& bodyB = bodies[pairs[i].y];
	const b4_cuCollidable_t& colA = collidables[bodyA.m_collidableIdx];
	const b4_cuCollidable_t& colB = collidables[bodyB.m_collidableIdx];
	if (colA.m_shapeType != B4_CU_SHAPE_CONVEX_HULL || colB.m_shapeType != B4_CU_SHAPE_CONVEX_HULL)
	{
		b4_cuConvexDistance d = {};
		d.m_status = b4_gjk::NOT_IMPLEMENTED;
		out[i] = d;
		return;
	}
	out[i] = answer<Method>(convexOfBody(bodyA, polyhedra[colA.m_shapeIndex], vertices),
							convexOfBody(bodyB, polyhedra[colB.m_shapeIndex], vertices), i, stage);
}

inline __device__ b4_gjk::Convex convexOfHull(int hull, int configuration, int numHulls, const int* offsets,
											  const int* counts, const float4* points, const float4* poses)
{
	const float4* pose = poses + 2 * (configuration * numHulls + hull);
	b4_gjk::Convex c;
	c.points = points + offsets[hull];
	c.count = counts[hull];
	c.position = b4_gjk::makeVec3(pose[0].x, pose[0].y, pose[0].z);
	c.orientation = b4_gjk::makeQuat(pose[1].x, pose[1].y, pose[1].z, pose[1].w);
	return c;
}

template <int Method>
__global__ void convexDistanceHullsKernelImpl(int numPairs, const int2* pairs, int numConfigurations, int numHulls,
											  const int* offsets, const int* counts, const float4* points,
											  const float4* poses, b4_cuConvexDistance* out, b4_cuGjkStage stage)
{
	int i = get_global_id(0);
	if (i >= numPairs * numConfigurations) return;
	int configuration = i / numPairs;
	int2 pair = pairs[i % numPairs];
	out[i] = answer<Method>(convexOfHull(pair.x, configuration, numHulls, offsets, counts, points, poses),
							convexOfHull(pair.y, configuration, numHulls, offsets, counts, points, poses), i, stage);
}

template <int Method>
inline void launchBodies(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
						 const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
						 const b4_cuFloat4* vertices, b4_cuConvexDistance* out, cudaStream_t stream,
						 b4_cuGjkStage stage)
{
	B4_LAUNCH(convexDistanceBodiesKernelImpl<Method>, (numPairs + 127) / 128, 128, 0, stream)(
		numPairs, pairs, bodies, collidables, polyhedra, vertices, out, stage);
}

template <int Method>
inline void launchHulls(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
						const int* counts, const float4* points, const float4* poses, b4_cuConvexDistance* out,
						cudaStream_t stream, b4_cuGjkStage stage)
{
	int n = numPairs * numConfigurations;
	B4_LAUNCH(convexDistanceHullsKernelImpl<Method>, (n + 127) / 128, 128, 0, stream)(
		numPairs, pairs, numConfigurations, numHulls, offsets, counts, points, poses, out, stage);
}

void launchBodiesMujoco(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
						const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
						const b4_cuFloat4* vertices, b4_cuConvexDistance* out, cudaStream_t stream,
						b4_cuGjkStage stage);

void launchHullsMujoco(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
					   const int* counts, const float4* points, const float4* poses, b4_cuConvexDistance* out,
					   cudaStream_t stream, b4_cuGjkStage stage);
}  // namespace convex_distance_detail
}  // namespace b4_cuda

#endif  // B4_CONVEX_DISTANCE_IMPL_CUDA_H
