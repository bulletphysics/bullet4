// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
MuJoCo GJK distance kernel instantiations, split from convex_distance_cuda.cu so nvcc compiles them in parallel.
*/
#include "convex_distance_impl_cuda.h"

namespace b4_cuda
{
namespace convex_distance_detail
{
void launchBodiesMujoco(int numPairs, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
						const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* polyhedra,
						const b4_cuFloat4* vertices, b4_cuConvexDistance* out, cudaStream_t stream,
						b4_cuGjkStage stage)
{
	launchBodies<b4_gjk::MUJOCO>(numPairs, pairs, bodies, collidables, polyhedra, vertices, out, stream, stage);
}

void launchHullsMujoco(int numPairs, const int2* pairs, int numConfigurations, int numHulls, const int* offsets,
					   const int* counts, const float4* points, const float4* poses, b4_cuConvexDistance* out,
					   cudaStream_t stream, b4_cuGjkStage stage)
{
	launchHulls<b4_gjk::MUJOCO>(numPairs, pairs, numConfigurations, numHulls, offsets, counts, points, poses, out,
								stream, stage);
}
}  // namespace convex_distance_detail
}  // namespace b4_cuda
