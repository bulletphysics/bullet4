// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/sat.cl
Written by Erwin Coumans.
*/
#ifndef B4_SAT_CUDA_H
#define B4_SAT_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/aabb.h"
#include "bullet4/shared/compound_midphase.h"
#include "bullet4/shared/sat_bvh_data.h"
#include "bullet4/narrowphase/kernels/sat_cache.h"

namespace b4_cuda
{
void processCompoundPairsKernel(int blocks, int blockSize, const b4_cuInt4* gpuCompoundPairs,
								const narrowphase::BodyData* rigidBodies,
								const narrowphase::btCollidableGpu* collidables,
								const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
								const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces,
								const int* indices, narrowphase::btAabbCL* aabbs,
								const narrowphase::btGpuChildShape* gpuChildShapes,
								b4_cuFloat4* gpuCompoundSepNormalsOut, int* gpuHasCompoundSepNormalsOut,
								int numCompoundPairs, cudaStream_t stream = 0, const int* gCount = 0,
								b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f}, int onlyMarked = 0);

void findCompoundPairsKernel(int blocks, int blockSize, const b4_cuInt4* pairs,
							 const narrowphase::BodyData* rigidBodies,
							 const narrowphase::btCollidableGpu* collidables,
							 const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
							 const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces, const int* indices,
							 b4_cuAabb_t* aabbLocalSpace, const narrowphase::btGpuChildShape* gpuChildShapes,
							 b4_cuInt4* gpuCompoundPairsOut, int* numCompoundPairsOut,
							 const narrowphase::b4_cuBvhSubtreeInfo* subtrees,
							 const narrowphase::b4_cuQuantizedBvhNode* quantizedNodes,
							 const narrowphase::b4_cuBvhInfo* bvhInfos, int numPairs,
							 int maxNumCompoundPairsCapacity, cudaStream_t stream = 0, const int* gNumPairs = 0,
							 int midphase = B4_COMPOUND_MIDPHASE_LEGACY, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

void findSeparatingAxisKernel(int blocks, int blockSize, const b4_cuInt4* pairs,
							  const narrowphase::BodyData* rigidBodies,
							  const narrowphase::btCollidableGpu* collidables,
							  const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
							  const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces, const int* indices,
							  narrowphase::btAabbCL* aabbs, b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
							  int numPairs, cudaStream_t stream = 0, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

void findSeparatingAxisVertexFaceKernel(int blocks, int blockSize, const b4_cuInt4* pairs,
										const narrowphase::BodyData* rigidBodies,
										const narrowphase::btCollidableGpu* collidables,
										const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
										const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces,
										const int* indices, narrowphase::btAabbCL* aabbs, b4_cuFloat4* separatingNormals,
										int* hasSeparatingAxis, float* dmins, int numPairs, cudaStream_t stream = 0, const int* gNumPairs = 0,
										b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f},
										const b4_cuSatCache& satCache = b4_cuSatCache{}, int* satState = nullptr,
										b4_cuSatCacheEntry* satPending = nullptr, const int* supportIndex = nullptr,
										int numSupportIndices = 0, int gjkAllHulls = 0, int markSeparatedForGjk = 0);

void findSeparatingAxisEdgeEdgeKernel(int blocks, int blockSize, const b4_cuInt4* pairs,
									  const narrowphase::BodyData* rigidBodies,
									  const narrowphase::btCollidableGpu* collidables,
									  const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
									  const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces,
									  const int* indices, narrowphase::btAabbCL* aabbs, b4_cuFloat4* separatingNormals,
									  int* hasSeparatingAxis, float* dmins, int numPairs, cudaStream_t stream = 0,
									  const int* gNumPairs = 0, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f},
									  const b4_cuSatCache& satCache = b4_cuSatCache{}, const int* satState = nullptr,
									  const b4_cuSatCacheEntry* satPending = nullptr, int markSeparatedForGjk = 0);

//	The SAT cache's tables (sat_cache.h; GPU: two halves of capacity keys each, picked by *parity): at the start of a
//	step, clears the half it writes and makes it the current one.
void satCacheBeginStepKernel(unsigned long long* keys, int capacity, int* parity, cudaStream_t stream = 0);

//	After the hull pairs' contact reduction: a pair whose cached axis was taken (satState 1) but which clipped to no
//	points (clippingFaces[i].w) loses its entry, so the next step runs the full test.
void satCacheDropUntouchedKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const int* satState,
								 const int* hasSeparatingAxis, const b4_cuInt4* clippingFaces, int numPairs,
								 const int* gNumPairs, const b4_cuSatCache& satCache, cudaStream_t stream = 0);

void findConcaveSeparatingAxisKernel(int blocks, int blockSize, b4_cuInt4* concavePairs,
									 const narrowphase::BodyData* rigidBodies,
									 const narrowphase::btCollidableGpu* collidables,
									 const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
									 const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces,
									 const int* indices, const narrowphase::btGpuChildShape* gpuChildShapes,
									 narrowphase::btAabbCL* aabbs, b4_cuFloat4* concaveSeparatingNormalsOut,
									 int* concaveHasSeparatingNormals, b4_cuInt4* clippingFacesOut,
									 b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU,
									 int vertexFaceCapacity, int numConcavePairs, cudaStream_t stream = 0, const int* gCount = 0,
									 b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

}  // namespace b4_cuda

#endif  //B4_SAT_CUDA_H
