// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/satConcave.cl
Written by Erwin Coumans.

These two kernels are sat.cl's findConcaveSeparatingAxisKernel split into a
vertex-face stage and an edge-edge stage, with the running minimum handed
between them through `dmins`.
*/
#ifndef B4_SAT_CONCAVE_CUDA_H
#define B4_SAT_CONCAVE_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/aabb.h"
#include "bullet4/shared/sat_bvh_data.h"

namespace b4_cuda
{
void findConcaveSeparatingAxisVertexFaceKernel(
	int blocks, int blockSize, b4_cuInt4* concavePairs, const narrowphase::BodyData* rigidBodies,
	const narrowphase::btCollidableGpu* collidables, const narrowphase::ConvexPolyhedronCL* convexShapes,
	const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces, const int* indices,
	const narrowphase::btGpuChildShape* gpuChildShapes, narrowphase::btAabbCL* aabbs,
	b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals, b4_cuInt4* clippingFacesOut,
	b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU, float* dmins,
	int vertexFaceCapacity, int numConcavePairs, cudaStream_t stream = 0, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

void findConcaveSeparatingAxisEdgeEdgeKernel(
	int blocks, int blockSize, b4_cuInt4* concavePairs, const narrowphase::BodyData* rigidBodies,
	const narrowphase::btCollidableGpu* collidables, const narrowphase::ConvexPolyhedronCL* convexShapes,
	const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces, const int* indices,
	const narrowphase::btGpuChildShape* gpuChildShapes, narrowphase::btAabbCL* aabbs,
	b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals, b4_cuInt4* clippingFacesOut,
	b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU, float* dmins,
	int vertexFaceCapacity, int numConcavePairs, cudaStream_t stream = 0, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

}  // namespace b4_cuda

#endif  //B4_SAT_CONCAVE_CUDA_H
