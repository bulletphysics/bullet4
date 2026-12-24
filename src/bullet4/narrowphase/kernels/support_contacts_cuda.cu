// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Hull pairs by Jolt's GJK / EPA on the GPU (see support_contacts_cuda.h).
*/
#ifdef B4_CPU
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif
#include "support_contacts_cuda.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
//	Pair i, when it is two hulls that take GJK / EPA (b4_cuSupportPair): the separating axis kernels and the clipping
//	left it with hasSeparatingAxis 0. Its contact goes where the clipping puts a pair's, for newContactReductionKernel:
//	the normal from B towards A, the points on B (w: their signed distance) and their count.
__device__ void supportPairContact(int i, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
								   const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* convexShapes,
								   const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces, const int* indices,
								   const int* supportIndex, int numSupportIndices, const b4_cuSupportShape* supports,
								   int allHulls, b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
								   b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2, int vertexFaceCapacity,
								   b4_cuSpeculative spec, b4_gjk::ContactWorkspace& workspace)
{
	const int bodyA = pairs[i].x, bodyB = pairs[i].y;
	const b4_cuRigidBodyData_t& rbA = bodies[bodyA];
	const b4_cuRigidBodyData_t& rbB = bodies[bodyB];
	if (rbA.m_invMass == 0.f && rbB.m_invMass == 0.f)
		return;
	const int colA = rbA.m_collidableIdx, colB = rbB.m_collidableIdx;
	if (collidables[colA].m_shapeType != B4_CU_SHAPE_CONVEX_HULL ||
		collidables[colB].m_shapeType != B4_CU_SHAPE_CONVEX_HULL)
		return;
	const b4_cuSupportShape *shapeA, *shapeB;
	if (!b4_cuSupportPair(colA, colB, supportIndex, numSupportIndices, supports, allHulls, &shapeA, &shapeB))
		return;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyA, bodyB);
	b4_cuFloat4 posA = rbA.m_pos, posB = rbB.m_pos;
	posA.w = 0.f;
	posB.w = 0.f;
	b4_cuFloat4 normal;
	b4_cuFloat4 points[4];
	const int n = b4_cuSupportPairContact(shapeA, &convexShapes[collidables[colA].m_shapeIndex], posA, rbA.m_quat,
										  shapeB, &convexShapes[collidables[colB].m_shapeIndex], posB, rbB.m_quat,
										  vertices, faces, indices, spec.convex, &normal, points, workspace);
	const int count = n < vertexFaceCapacity ? n : vertexFaceCapacity;
	if (count <= 0)
	{
		hasSeparatingAxis[i] = 0;
		return;
	}
	for (int k = 0; k < count; ++k)
		worldVertsB2[(size_t)i * vertexFaceCapacity + k] = points[k];
	clippingFaces[i].w = count;
	separatingNormals[i] = normal;
	hasSeparatingAxis[i] = 1;
}

//	A fixed number of threads (numWorkspaces) stride over the pairs, each working in its own workspace in global
//	memory: on the stack, GJK and EPA's large state (b4_gjk::ContactWorkspace, about 25 KB) would be reserved for every
//	thread the GPU can hold.
__global__ void supportContactsKernelImpl(b4_gjk::ContactWorkspace* workspaces, int numWorkspaces,
										  const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
										  const b4_cuCollidable_t* collidables,
										  const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
										  const b4_cuGpuFace_t* faces, const int* indices, const int* supportIndex,
										  int numSupportIndices, const b4_cuSupportShape* supports, int allHulls,
										  b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
										  b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2, int vertexFaceCapacity,
										  int numPairs, const int* gNumPairs, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	if (gNumPairs)
		numPairs = *gNumPairs;
	const int thread = get_global_id(0);
	if (thread >= numWorkspaces)
		return;
	b4_gjk::ContactWorkspace& workspace = workspaces[thread];
	for (int i = thread; i < numPairs; i += numWorkspaces)
		supportPairContact(i, pairs, bodies, collidables, convexShapes, vertices, faces, indices, supportIndex,
						   numSupportIndices, supports, allHulls, separatingNormals, hasSeparatingAxis, clippingFaces,
						   worldVertsB2, vertexFaceCapacity, spec, workspace);
}
}  // namespace

void supportContactsKernel(b4_gjk::ContactWorkspace* workspaces, int numWorkspaces, const b4_cuInt4* pairs,
						   const b4_cuRigidBodyData_t* bodies, const b4_cuCollidable_t* collidables,
						   const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
						   const b4_cuGpuFace_t* faces, const int* indices, const int* supportIndex,
						   int numSupportIndices, const b4_cuSupportShape* supports, int allHulls,
						   b4_cuFloat4* separatingNormals, int* hasSeparatingAxis, b4_cuInt4* clippingFaces,
						   b4_cuFloat4* worldVertsB2, int vertexFaceCapacity, int numPairs, const int* gNumPairs,
						   b4_cuSpeculative spec, cudaStream_t stream)
{
	const int blockSize = 64;
	const int blocks = (numWorkspaces + blockSize - 1) / blockSize;
	if (blocks <= 0)
		return;
	B4_LAUNCH(supportContactsKernelImpl, blocks, blockSize, 0, stream)(
		workspaces, numWorkspaces, pairs, bodies, collidables, convexShapes, vertices, faces, indices, supportIndex,
		numSupportIndices, supports, allHulls, separatingNormals, hasSeparatingAxis, clippingFaces, worldVertsB2,
		vertexFaceCapacity, numPairs, gNumPairs, spec);
}

namespace
{
__device__ void gjkSeparatedHullOne(int i, const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
									const b4_cuCollidable_t* collidables,
									const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
									const b4_cuGpuFace_t* faces, const int* indices, const int* supportIndex,
									int numSupportIndices, b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
									b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2, int vertexFaceCapacity,
									b4_cuSpeculative spec, b4_gjk::GjkManifoldWorkspace& workspace)
{
	//	Only process pairs that SAT proved strictly separated within spec.convex (flag 2). Overlapping pairs (1),
	//	apart pairs (0), and non-hull pairs are skipped in a single load — zero GJK work on overlapping stacks!
	if (hasSeparatingAxis[i] != 2)
		return;
	(void)supportIndex;
	(void)numSupportIndices;
	const int bodyA = pairs[i].x, bodyB = pairs[i].y;
	const b4_cuRigidBodyData_t& rbA = bodies[bodyA];
	const b4_cuRigidBodyData_t& rbB = bodies[bodyB];
	const int colA = rbA.m_collidableIdx, colB = rbB.m_collidableIdx;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyA, bodyB);
	if (spec.convex <= 0.f)
	{
		hasSeparatingAxis[i] = 0;
		return;
	}
	b4_cuFloat4 posA = rbA.m_pos, posB = rbB.m_pos;
	posA.w = 0.f;
	posB.w = 0.f;
	b4_cuFloat4 normal, points[4];
	int n = 0;
	const int status = b4_cuGjkSeparatedHullContact(
		&convexShapes[collidables[colA].m_shapeIndex], posA, rbA.m_quat,
		&convexShapes[collidables[colB].m_shapeIndex], posB, rbB.m_quat, vertices, faces, indices, spec.convex, &normal,
		points, &n, workspace);
	if (status == B4_GJK_SEP_APART)
	{
		hasSeparatingAxis[i] = 0;
		return;
	}
	if (status == B4_GJK_SEP_OVERLAP)
	{
		//	Numerical boundary tie (sub-tolerance): fall back to SAT clipping with the already-computed separatingNormal.
		hasSeparatingAxis[i] = 1;
		return;
	}
	const int count = n < vertexFaceCapacity ? n : vertexFaceCapacity;
	if (count <= 0)
	{
		hasSeparatingAxis[i] = 0;
		return;
	}
	for (int k = 0; k < count; ++k)
		worldVertsB2[(size_t)i * vertexFaceCapacity + k] = points[k];
	clippingFaces[i].w = count;
	separatingNormals[i] = normal;
	hasSeparatingAxis[i] = 3;  //	GJK separated contact ready for newContactReductionKernel
}

__global__ void gjkSeparatedHullKernelImpl(b4_gjk::GjkManifoldWorkspace* workspaces, int numWorkspaces,
										   const b4_cuInt4* pairs, const b4_cuRigidBodyData_t* bodies,
										   const b4_cuCollidable_t* collidables,
										   const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
										   const b4_cuGpuFace_t* faces, const int* indices, const int* supportIndex,
										   int numSupportIndices, b4_cuFloat4* separatingNormals,
										   int* hasSeparatingAxis, b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2,
										   int vertexFaceCapacity, int numPairs, const int* gNumPairs,
										   b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	if (gNumPairs)
		numPairs = *gNumPairs;
	const int thread = get_global_id(0);
	if (thread >= numWorkspaces)
		return;
	b4_gjk::GjkManifoldWorkspace& workspace = workspaces[thread];
	for (int i = thread; i < numPairs; i += numWorkspaces)
		gjkSeparatedHullOne(i, pairs, bodies, collidables, convexShapes, vertices, faces, indices, supportIndex,
							numSupportIndices, separatingNormals, hasSeparatingAxis, clippingFaces, worldVertsB2,
							vertexFaceCapacity, spec, workspace);
}

__device__ void gjkSeparatedCompoundOne(int i, const b4_cuInt4* gpuCompoundPairs, const b4_cuRigidBodyData_t* bodies,
										const b4_cuCollidable_t* collidables,
										const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
										const b4_cuGpuFace_t* faces, const int* indices,
										const b4_cuGpuChildShape_t* gpuChildShapes,
										b4_cuFloat4* gpuCompoundSepNormalsOut, int* gpuHasCompoundSepNormalsOut,
										struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
										int maxContactCapacity, b4_cuSpeculative spec,
										b4_gjk::GjkManifoldWorkspace& workspace)
{
	const b4_cuInt4 pair = gpuCompoundPairs[i];
	const int bodyA = pair.x, bodyB = pair.y;
	const int childA = pair.z, childB = pair.w;
	const b4_cuRigidBodyData_t& rbA = bodies[bodyA];
	const b4_cuRigidBodyData_t& rbB = bodies[bodyB];
	if (rbA.m_invMass == 0.f && rbB.m_invMass == 0.f)
	{
		gpuHasCompoundSepNormalsOut[i] = 0;
		return;
	}
	b4_cuFloat4 posA = rbA.m_pos, ornA = rbA.m_quat;
	b4_cuFloat4 posB = rbB.m_pos, ornB = rbB.m_quat;
	int colA, colB;
	if (childA >= 0)
	{
		colA = gpuChildShapes[childA].m_shapeIndex;
		posA = b4_cuQuatRotate(ornA, gpuChildShapes[childA].m_childPosition) + posA;
		ornA = b4_cuQuatMul(ornA, gpuChildShapes[childA].m_childOrientation);
	}
	else
		colA = rbA.m_collidableIdx;
	if (childB >= 0)
	{
		colB = gpuChildShapes[childB].m_shapeIndex;
		posB = b4_cuQuatRotate(ornB, gpuChildShapes[childB].m_childPosition) + posB;
		ornB = b4_cuQuatMul(ornB, gpuChildShapes[childB].m_childOrientation);
	}
	else
		colB = rbB.m_collidableIdx;

	if (collidables[colA].m_shapeType != B4_CU_SHAPE_CONVEX_HULL ||
		collidables[colB].m_shapeType != B4_CU_SHAPE_CONVEX_HULL)
	{
		gpuHasCompoundSepNormalsOut[i] = 0;
		return;
	}
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyA, bodyB);
	if (spec.convex <= 0.f)
	{
		gpuHasCompoundSepNormalsOut[i] = 2;  //	no speculative reach on this pair -> SAT + clipping
		return;
	}
	posA.w = 0.f;
	posB.w = 0.f;
	b4_cuFloat4 normal, points[4];
	int n = 0;
	const int status = b4_cuGjkSeparatedHullContact(
		&convexShapes[collidables[colA].m_shapeIndex], posA, ornA,
		&convexShapes[collidables[colB].m_shapeIndex], posB, ornB, vertices, faces, indices, spec.convex, &normal,
		points, &n, workspace);
	if (status == B4_GJK_SEP_APART)
	{
		gpuHasCompoundSepNormalsOut[i] = 0;
		return;
	}
	if (status == B4_GJK_SEP_OVERLAP)
	{
		gpuHasCompoundSepNormalsOut[i] = 2;  //	overlapping -> SAT + clipping
		return;
	}
	if (n <= 0)
	{
		gpuHasCompoundSepNormalsOut[i] = 0;
		return;
	}
	//	Store exact GJK separating normal (B -> A) with flag 3 so SAT and clipCompoundsHullHullKernel skip it, while
	//	DAT's keptPairs (kept[i] != 0) keeps the pair with the true GJK separating axis.
	gpuCompoundSepNormalsOut[i] = normal;
	gpuHasCompoundSepNormalsOut[i] = 3;

	const int dstIdx = atomicAdd(nGlobalContactsOut, 1);
	if (dstIdx < maxContactCapacity)
	{
		struct b4_cuContact4Data* c = globalContactsOut + dstIdx;
		c->m_worldNormalOnB = normal;
		c->m_restituitionCoeffCmp = 0;
		c->m_frictionCoeffCmp = (unsigned short)(0.7f * 0xffff);
		c->m_batchIdx = i;
		c->m_bodyAPtrAndSignBit = rbA.m_invMass == 0.f ? -bodyA : bodyA;
		c->m_bodyBPtrAndSignBit = rbB.m_invMass == 0.f ? -bodyB : bodyB;
		c->m_childIndexA = childA;
		c->m_childIndexB = childB;
		c->m_unused1 = 0;
		c->m_unused2 = 0;
		for (int k = 0; k < n; ++k)
			c->m_worldPosB[k] = points[k];
		b4_cuContact4Data_setNumPoints(c, n);
	}
}

__global__ void gjkSeparatedCompoundKernelImpl(b4_gjk::GjkManifoldWorkspace* workspaces, int numWorkspaces,
											   const b4_cuInt4* gpuCompoundPairs, const b4_cuRigidBodyData_t* bodies,
											   const b4_cuCollidable_t* collidables,
											   const b4_cuConvexPolyhedronData_t* convexShapes,
											   const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces,
											   const int* indices, const b4_cuGpuChildShape_t* gpuChildShapes,
											   b4_cuFloat4* gpuCompoundSepNormalsOut, int* gpuHasCompoundSepNormalsOut,
											   struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
											   int numCompoundPairs, int maxContactCapacity, const int* gCount,
											   b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	const int n = gCount ? (gCount[0] < numCompoundPairs ? gCount[0] : numCompoundPairs) : numCompoundPairs;
	const int thread = get_global_id(0);
	if (thread >= numWorkspaces)
		return;
	b4_gjk::GjkManifoldWorkspace& workspace = workspaces[thread];
	for (int i = thread; i < n; i += numWorkspaces)
		gjkSeparatedCompoundOne(i, gpuCompoundPairs, bodies, collidables, convexShapes, vertices, faces, indices,
								gpuChildShapes, gpuCompoundSepNormalsOut, gpuHasCompoundSepNormalsOut,
								globalContactsOut, nGlobalContactsOut, maxContactCapacity, spec, workspace);
}
}  // namespace

void gjkSeparatedHullKernel(b4_gjk::GjkManifoldWorkspace* workspaces, int numWorkspaces, const b4_cuInt4* pairs,
							const b4_cuRigidBodyData_t* bodies, const b4_cuCollidable_t* collidables,
							const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
							const b4_cuGpuFace_t* faces, const int* indices, const int* supportIndex,
							int numSupportIndices, b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
							b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2, int vertexFaceCapacity, int numPairs,
							const int* gNumPairs, b4_cuSpeculative spec, cudaStream_t stream)
{
	const int blockSize = 64;
#ifdef B4_CPU
	const int active = std::min(numWorkspaces, (int)mmpCpuItems(gNumPairs, numPairs));
	if (active <= 0)
		return;
	const int blocks = (active + blockSize - 1) / blockSize;
	B4_CPU_THREAD_LIMIT(active);
	B4_LAUNCH(gjkSeparatedHullKernelImpl, blocks, blockSize, 0, stream)(
		workspaces, active, pairs, bodies, collidables, convexShapes, vertices, faces, indices, supportIndex,
		numSupportIndices, separatingNormals, hasSeparatingAxis, clippingFaces, worldVertsB2, vertexFaceCapacity,
		numPairs, gNumPairs, spec);
#else
	const int blocks = (numWorkspaces + blockSize - 1) / blockSize;
	if (blocks <= 0)
		return;
	B4_LAUNCH(gjkSeparatedHullKernelImpl, blocks, blockSize, 0, stream)(
		workspaces, numWorkspaces, pairs, bodies, collidables, convexShapes, vertices, faces, indices, supportIndex,
		numSupportIndices, separatingNormals, hasSeparatingAxis, clippingFaces, worldVertsB2, vertexFaceCapacity,
		numPairs, gNumPairs, spec);
#endif
}

void gjkSeparatedCompoundKernel(b4_gjk::GjkManifoldWorkspace* workspaces, int numWorkspaces,
								const b4_cuInt4* gpuCompoundPairs, const b4_cuRigidBodyData_t* bodies,
								const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* convexShapes,
								const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces, const int* indices,
								const b4_cuGpuChildShape_t* gpuChildShapes, b4_cuFloat4* gpuCompoundSepNormalsOut,
								int* gpuHasCompoundSepNormalsOut, struct b4_cuContact4Data* globalContactsOut,
								int* nGlobalContactsOut, int numCompoundPairs, int maxContactCapacity,
								const int* gCount, b4_cuSpeculative spec, cudaStream_t stream)
{
	const int blockSize = 64;
#ifdef B4_CPU
	const int active = std::min(numWorkspaces, (int)mmpCpuItems(gCount, numCompoundPairs));
	if (active <= 0)
		return;
	const int blocks = (active + blockSize - 1) / blockSize;
	B4_CPU_THREAD_LIMIT(active);
	B4_LAUNCH(gjkSeparatedCompoundKernelImpl, blocks, blockSize, 0, stream)(
		workspaces, active, gpuCompoundPairs, bodies, collidables, convexShapes, vertices, faces, indices,
		gpuChildShapes, gpuCompoundSepNormalsOut, gpuHasCompoundSepNormalsOut, globalContactsOut, nGlobalContactsOut,
		numCompoundPairs, maxContactCapacity, gCount, spec);
#else
	const int blocks = (numWorkspaces + blockSize - 1) / blockSize;
	if (blocks <= 0)
		return;
	B4_LAUNCH(gjkSeparatedCompoundKernelImpl, blocks, blockSize, 0, stream)(
		workspaces, numWorkspaces, gpuCompoundPairs, bodies, collidables, convexShapes, vertices, faces, indices,
		gpuChildShapes, gpuCompoundSepNormalsOut, gpuHasCompoundSepNormalsOut, globalContactsOut, nGlobalContactsOut,
		numCompoundPairs, maxContactCapacity, gCount, spec);
#endif
}

}  // namespace b4_cuda
