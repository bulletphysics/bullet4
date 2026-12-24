// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/primitiveContacts.cl
Written by Erwin Coumans.
*/
#ifndef B4_PRIMITIVE_CONTACTS_CUDA_H
#define B4_PRIMITIVE_CONTACTS_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/narrowphase_prelude.h"

namespace b4_cuda
{
void primitiveContactsKernel(int blocks, int blockSize, b4_cuInt4* pairs, const narrowphase::BodyData* rigidBodies,
							 const narrowphase::btCollidableGpu* collidables,
							 const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
							 const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces, const int* indices,
							 struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut, int numPairs,
							 int maxContactCapacity, cudaStream_t stream = 0, const int* gNumPairs = 0,
							 b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f},
							 //	(the compounds' children: a compound of one child that takes the capsule contacts as that
							 //	child, singleChildCapsulePair; null: none - the compound midphase must then not leave them)
							 const narrowphase::btGpuChildShape* childShapes = nullptr);

void processCompoundPairsPrimitivesKernel(int blocks, int blockSize, const b4_cuInt4* gpuCompoundPairs,
										  const narrowphase::BodyData* rigidBodies,
										  const narrowphase::btCollidableGpu* collidables,
										  const narrowphase::ConvexPolyhedronCL* convexShapes,
										  const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
										  const narrowphase::btGpuFace* faces, const int* indices,
										  narrowphase::btAabbCL* aabbs,
										  const narrowphase::btGpuChildShape* gpuChildShapes,
										  struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
										  int numCompoundPairs, int maxContactCapacity, cudaStream_t stream = 0, const int* gCount = 0,
										  b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

void findConcaveSphereContactsKernel(int blocks, int blockSize, b4_cuInt4* concavePairs,
									 const narrowphase::BodyData* rigidBodies,
									 const narrowphase::btCollidableGpu* collidables,
									 const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
									 const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces,
									 const int* indices, const narrowphase::btGpuChildShape* gpuChildShapes,
									 narrowphase::btAabbCL* aabbs,
									 struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
									 int numConcavePairs, int maxContactCapacity, cudaStream_t stream = 0, const int* gCount = 0,
									 b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

#ifdef B4_CPU
///	The CPU backend's findConcaveSphereContactsKernel for one concave pair (a sphere or capsule, or a compound's sphere
///	or capsule child, against a mesh triangle), its contact written to `out` instead of appended: whether it wrote one.
///	For the fused concave pass (concaveHullContactsCpu), which keeps the pairs' order and needs no atomics.
bool concaveSphereContactCpu(int pairIndex, const b4_cuInt4* concavePairs, const narrowphase::BodyData* rigidBodies,
							 const narrowphase::btCollidableGpu* collidables,
							 const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
							 const narrowphase::btGpuFace* faces, const int* indices,
							 const narrowphase::btGpuChildShape* gpuChildShapes, b4_cuSpeculative spec,
							 struct b4_cuContact4Data& out);
///	The CPU backend's primitiveContactsKernel for one broadphase pair, its contact (at most one) written to `out`:
///	0 none, 1 a contact, 2 a contact whose place the pair's z is to hold (a plane's). For hullHullContactsCpu's pass.
int primitiveContactCpu(int pairIndex, b4_cuInt4* pairs, const narrowphase::BodyData* rigidBodies,
						const narrowphase::btCollidableGpu* collidables,
						const narrowphase::ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
						const b4_cuFloat4* uniqueEdges, const narrowphase::btGpuFace* faces, const int* indices,
						b4_cuSpeculative spec, const narrowphase::btGpuChildShape* childShapes,
						struct b4_cuContact4Data& out);
#endif

}  // namespace b4_cuda

#endif  //B4_PRIMITIVE_CONTACTS_CUDA_H
