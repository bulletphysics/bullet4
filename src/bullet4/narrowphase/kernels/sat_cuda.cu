// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef B4_CPU
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif
#include <algorithm>
#include <cstdlib>
/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/sat.cl
Written by Erwin Coumans.

The `volatile` on the .cl's float4/int4 output pointers marks buffers written
from many work items; each individual slot still has exactly one writer, and a
volatile-qualified struct assignment does not compile in C++, so those
qualifiers are dropped (the scalar counters that really are contended keep
theirs).

The SAT helpers come in "Local" and "__global" flavours in the original,
differing only in address space. CUDA has one address space, so each pair
collapses to a single function here; the names are kept so the kernel bodies
stay recognisable against the .cl.
*/
#include "sat_cuda.h"
#include "sat_gauss_map.h"
#include "sat_cache.h"
#include "bullet4/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/mesh_edge_flag_bits.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
using namespace narrowphase;

namespace
{
#define B4_CU_SHAPE_CONVEX_HULL B4_NP_SHAPE_CONVEX_HULL
#define B4_CU_SHAPE_CONCAVE_TRIMESH B4_NP_SHAPE_CONCAVE_TRIMESH
#define B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS
#define TRIANGLE_NUM_CONVEX_FACES B4_SAT_TRIANGLE_NUM_CONVEX_FACES
#define B4_MAX_STACK_DEPTH B4_SAT_MAX_STACK_DEPTH

__device__ void project(const ConvexPolyhedronCL* hull, const b4_cuFloat4 pos, const b4_cuFloat4 orn, const b4_cuFloat4* dir,
						const b4_cuFloat4* vertices, float* min_, float* max_)
{
	min_[0] = FLT_MAX;
	max_[0] = -FLT_MAX;
	int numVerts = hull->m_numVertices;

	const b4_cuFloat4 localDir = qtInvRotate(orn, *dir);
	float offset = dot(pos, *dir);
	for (int i = 0; i < numVerts; i++)
	{
		float dp = dot(vertices[hull->m_vertexOffset + i], localDir);
		if (dp < min_[0])
			min_[0] = dp;
		if (dp > max_[0])
			max_[0] = dp;
	}
	if (min_[0] > max_[0])
	{
		float tmp = min_[0];
		min_[0] = max_[0];
		max_[0] = tmp;
	}
	min_[0] += offset;
	max_[0] += offset;
}

//	projectLocal and project differ only in address space in the .cl.
__device__ __forceinline__ void projectLocal(const ConvexPolyhedronCL* hull, const b4_cuFloat4 pos, const b4_cuFloat4 orn,
											 const b4_cuFloat4* dir, const b4_cuFloat4* vertices, float* min_, float* max_)
{
	project(hull, pos, orn, dir, vertices, min_, max_);
}

__device__ bool TestSepAxisLocalA(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
								  const b4_cuFloat4 posA, const b4_cuFloat4 ornA, const b4_cuFloat4 posB, const b4_cuFloat4 ornB,
								  b4_cuFloat4* sep_axis, const b4_cuFloat4* verticesA, const b4_cuFloat4* verticesB,
								  float* depth, float margin)
{
	float Min0, Max0;
	float Min1, Max1;
	projectLocal(hullA, posA, ornA, sep_axis, verticesA, &Min0, &Max0);
	project(hullB, posB, ornB, sep_axis, verticesB, &Min1, &Max1);

	if (B4_CU_PROJECTIONS_APART(Min0, Max0, Min1, Max1, margin))
		return false;

	float d0 = Max0 - Min1;
	float d1 = Max1 - Min0;
	*depth = d0 < d1 ? d0 : d1;
	return true;
}

__device__ bool IsAlmostZero(const b4_cuFloat4 v)
{
	if (fabsf(v.x) > 1e-6f || fabsf(v.y) > 1e-6f || fabsf(v.z) > 1e-6f)
		return false;
	return true;
}

__device__ bool findSeparatingAxisLocalA(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
										 const b4_cuFloat4 posA1, const b4_cuFloat4 ornA, const b4_cuFloat4 posB1,
										 const b4_cuFloat4 ornB, const b4_cuFloat4 DeltaC2, const b4_cuFloat4* verticesA,
										 const b4_cuFloat4* uniqueEdgesA, const btGpuFace* facesA, const int* indicesA,
										 const b4_cuFloat4* verticesB, const b4_cuFloat4* uniqueEdgesB,
										 const btGpuFace* facesB, const int* indicesB, b4_cuFloat4* sep, float* dmin, float margin)
{
	b4_cuFloat4 posA = posA1;
	posA.w = 0.f;
	b4_cuFloat4 posB = posB1;
	posB.w = 0.f;
	int curPlaneTests = 0;
	{
		int numFacesA = hullA->m_numFaces;
		// Test normals from hullA
		for (int i = 0; i < numFacesA; i++)
		{
			const b4_cuFloat4 normal = facesA[hullA->m_faceOffset + i].m_plane;
			b4_cuFloat4 faceANormalWS = qtRotate(ornA, normal);
			if (dot3F4(DeltaC2, faceANormalWS) < 0)
				faceANormalWS *= -1.f;
			curPlaneTests++;
			float d;
			if (!TestSepAxisLocalA(hullA, hullB, posA, ornA, posB, ornB, &faceANormalWS, verticesA, verticesB, &d, margin))
				return false;
			if (d < *dmin)
			{
				*dmin = d;
				*sep = faceANormalWS;
			}
		}
	}
	if ((dot3F4(-DeltaC2, *sep)) > 0.0f)
	{
		*sep = -(*sep);
	}
	return true;
}

__device__ bool findSeparatingAxisLocalB(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
										 const b4_cuFloat4 posA1, const b4_cuFloat4 ornA, const b4_cuFloat4 posB1,
										 const b4_cuFloat4 ornB, const b4_cuFloat4 DeltaC2, const b4_cuFloat4* verticesA,
										 const b4_cuFloat4* uniqueEdgesA, const btGpuFace* facesA, const int* indicesA,
										 const b4_cuFloat4* verticesB, const b4_cuFloat4* uniqueEdgesB,
										 const btGpuFace* facesB, const int* indicesB, b4_cuFloat4* sep, float* dmin, float margin)
{
	b4_cuFloat4 posA = posA1;
	posA.w = 0.f;
	b4_cuFloat4 posB = posB1;
	posB.w = 0.f;
	int curPlaneTests = 0;
	{
		int numFacesA = hullA->m_numFaces;
		// Test normals from hullA
		for (int i = 0; i < numFacesA; i++)
		{
			const b4_cuFloat4 normal = facesA[hullA->m_faceOffset + i].m_plane;
			b4_cuFloat4 faceANormalWS = qtRotate(ornA, normal);
			if (dot3F4(DeltaC2, faceANormalWS) < 0)
				faceANormalWS *= -1.f;
			curPlaneTests++;
			float d;
			if (!TestSepAxisLocalA(hullB, hullA, posB, ornB, posA, ornA, &faceANormalWS, verticesB, verticesA, &d, margin))
				return false;
			if (d < *dmin)
			{
				*dmin = d;
				*sep = faceANormalWS;
			}
		}
	}
	if ((dot3F4(-DeltaC2, *sep)) > 0.0f)
	{
		*sep = -(*sep);
	}
	return true;
}

__device__ bool findSeparatingAxisEdgeEdgeLocalA(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
												 const b4_cuFloat4 posA1, const b4_cuFloat4 ornA, const b4_cuFloat4 posB1,
												 const b4_cuFloat4 ornB, const b4_cuFloat4 DeltaC2,
												 const b4_cuFloat4* verticesA, const b4_cuFloat4* uniqueEdgesA,
												 const btGpuFace* facesA, const int* indicesA,
												 const b4_cuFloat4* verticesB, const b4_cuFloat4* uniqueEdgesB,
												 const btGpuFace* facesB, const int* indicesB, b4_cuFloat4* sep,
												 float* dmin, float margin)
{
	b4_cuFloat4 posA = posA1;
	posA.w = 0.f;
	b4_cuFloat4 posB = posB1;
	posB.w = 0.f;

	int curPlaneTests = 0;

	int curEdgeEdge = 0;
	// Test edges
	for (int e0 = 0; e0 < hullA->m_numUniqueEdges; e0++)
	{
		const b4_cuFloat4 edge0 = uniqueEdgesA[hullA->m_uniqueEdgesOffset + e0];
		b4_cuFloat4 edge0World = qtRotate(ornA, edge0);

		for (int e1 = 0; e1 < hullB->m_numUniqueEdges; e1++)
		{
			const b4_cuFloat4 edge1 = uniqueEdgesB[hullB->m_uniqueEdgesOffset + e1];
			b4_cuFloat4 edge1World = qtRotate(ornB, edge1);

			b4_cuFloat4 crossje = cross3(edge0World, edge1World);

			curEdgeEdge++;
			if (!IsAlmostZero(crossje))
			{
				crossje = normalize3(crossje);
				if (dot3F4(DeltaC2, crossje) < 0)
					crossje *= -1.f;

				float dist;
				bool result = true;
				{
					float Min0, Max0;
					float Min1, Max1;
					projectLocal(hullA, posA, ornA, &crossje, verticesA, &Min0, &Max0);
					project(hullB, posB, ornB, &crossje, verticesB, &Min1, &Max1);

					if (B4_CU_PROJECTIONS_APART(Min0, Max0, Min1, Max1, margin))
						result = false;

					float d0 = Max0 - Min1;
					float d1 = Max1 - Min0;
					dist = d0 < d1 ? d0 : d1;
					result = true;
				}

				if (dist < *dmin)
				{
					*dmin = dist;
					*sep = crossje;
				}
			}
		}
	}

	if ((dot3F4(-DeltaC2, *sep)) > 0.0f)
	{
		*sep = -(*sep);
	}
	return true;
}

__device__ bool TestSepAxis(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB, const b4_cuFloat4 posA,
							const b4_cuFloat4 ornA, const b4_cuFloat4 posB, const b4_cuFloat4 ornB, b4_cuFloat4* sep_axis,
							const b4_cuFloat4* vertices, float* depth, float margin)
{
	float Min0, Max0;
	float Min1, Max1;
	project(hullA, posA, ornA, sep_axis, vertices, &Min0, &Max0);
	project(hullB, posB, ornB, sep_axis, vertices, &Min1, &Max1);

	if (B4_CU_PROJECTIONS_APART(Min0, Max0, Min1, Max1, margin))
		return false;

	float d0 = Max0 - Min1;
	float d1 = Max1 - Min0;
	*depth = d0 < d1 ? d0 : d1;
	return true;
}

__device__ bool findSeparatingAxis(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
								   const b4_cuFloat4 posA1, const b4_cuFloat4 ornA, const b4_cuFloat4 posB1,
								   const b4_cuFloat4 ornB, const b4_cuFloat4 DeltaC2, const b4_cuFloat4* vertices,
								   const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
								   b4_cuFloat4* sep, float* dmin, float margin, int* bestFace = nullptr)
{
	//	(bestFace: the face of hullA that separates the hulls when it returns false, else the one that took *dmin)
	b4_cuFloat4 posA = posA1;
	posA.w = 0.f;
	b4_cuFloat4 posB = posB1;
	posB.w = 0.f;

	int curPlaneTests = 0;

	{
		int numFacesA = hullA->m_numFaces;
		// Test normals from hullA
		for (int i = 0; i < numFacesA; i++)
		{
			const b4_cuFloat4 normal = faces[hullA->m_faceOffset + i].m_plane;
			b4_cuFloat4 faceANormalWS = qtRotate(ornA, normal);

			if (dot3F4(DeltaC2, faceANormalWS) < 0)
				faceANormalWS *= -1.f;

			curPlaneTests++;

			float d;
			if (!TestSepAxis(hullA, hullB, posA, ornA, posB, ornB, &faceANormalWS, vertices, &d, margin))
			{
				if (bestFace)
					*bestFace = i;
				return false;
			}

			if (d < *dmin)
			{
				*dmin = d;
				*sep = faceANormalWS;
				if (bestFace)
					*bestFace = i;
			}
		}
	}

	if ((dot3F4(-DeltaC2, *sep)) > 0.0f)
	{
		*sep = -(*sep);
	}

	return true;
}

__device__ bool findSeparatingAxisEdgeEdge(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
										   const b4_cuFloat4 posA1, const b4_cuFloat4 ornA, const b4_cuFloat4 posB1,
										   const b4_cuFloat4 ornB, const b4_cuFloat4 DeltaC2, const b4_cuFloat4* vertices,
										   const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
										   b4_cuFloat4* sep, float* dmin, float margin, int* edgePair = nullptr,
										   float* edgeSeparation = nullptr)
{
	//	(edgePair, edgeSeparation: as b4_cuGaussMapEdgeAxes', when the Gauss map is taken; left as they were otherwise)
	b4_cuFloat4 posA = posA1;
	posA.w = 0.f;
	b4_cuFloat4 posB = posB1;
	posB.w = 0.f;

	//	Box3D's Gauss-map pruned edge test (sat_gauss_map.h) where it is cheaper; both ways are exact, with no cap
	if (b4_cuGaussMapPreferred(hullA, hullB, uniqueEdges))
	{
		if (!b4_cuGaussMapEdgeAxes(hullA, hullB, posA, ornA, posB, ornB, uniqueEdges, sep, dmin, margin, 0, 1, edgePair,
								   edgeSeparation))
			return false;
		if ((dot3F4(-DeltaC2, *sep)) > 0.0f)
			*sep = -(*sep);
		return true;
	}

	int curPlaneTests = 0;

	int curEdgeEdge = 0;
	// Test edges (every pair of unique edge directions)
	for (int e0 = 0; e0 < hullA->m_numUniqueEdges; e0++)
	{
		const b4_cuFloat4 edge0 = uniqueEdges[hullA->m_uniqueEdgesOffset + e0];
		b4_cuFloat4 edge0World = qtRotate(ornA, edge0);

		for (int e1 = 0; e1 < hullB->m_numUniqueEdges; e1++)
		{
			const b4_cuFloat4 edge1 = uniqueEdges[hullB->m_uniqueEdgesOffset + e1];
			b4_cuFloat4 edge1World = qtRotate(ornB, edge1);

			b4_cuFloat4 crossje = cross3(edge0World, edge1World);

			curEdgeEdge++;
			if (!IsAlmostZero(crossje))
			{
				crossje = normalize3(crossje);
				if (dot3F4(DeltaC2, crossje) < 0)
					crossje *= -1.f;

				float dist;
				bool result = true;
				{
					float Min0, Max0;
					float Min1, Max1;
					project(hullA, posA, ornA, &crossje, vertices, &Min0, &Max0);
					project(hullB, posB, ornB, &crossje, vertices, &Min1, &Max1);

					if (B4_CU_PROJECTIONS_APART(Min0, Max0, Min1, Max1, margin))
						return false;

					float d0 = Max0 - Min1;
					float d1 = Max1 - Min0;
					dist = d0 < d1 ? d0 : d1;
					result = true;
				}

				if (dist < *dmin)
				{
					*dmin = dist;
					*sep = crossje;
				}
			}
		}
	}

	if ((dot3F4(-DeltaC2, *sep)) > 0.0f)
	{
		*sep = -(*sep);
	}
	return true;
}

// work-in-progress
__device__ __forceinline__ void processCompoundPairsKernelOne(int i, const b4_cuInt4* gpuCompoundPairs, const BodyData* rigidBodies,
											   const btCollidableGpu* collidables,
											   const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
											   const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
											   const int* indices, btAabbCL* aabbs,
											   const btGpuChildShape* gpuChildShapes,
											   b4_cuFloat4* gpuCompoundSepNormalsOut,
											   volatile int* gpuHasCompoundSepNormalsOut, int numCompoundPairs,
											   b4_cuSpeculative spec, int onlyMarked)
{
	
	if (i < numCompoundPairs)
	{
		if (onlyMarked && gpuHasCompoundSepNormalsOut[i] != 2)
			return;
		int bodyIndexA = gpuCompoundPairs[i].x;
		int bodyIndexB = gpuCompoundPairs[i].y;
		B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

		int childShapeIndexA = gpuCompoundPairs[i].z;
		int childShapeIndexB = gpuCompoundPairs[i].w;

		int collidableIndexA = -1;
		int collidableIndexB = -1;

		b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
		b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;

		b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;

		if (childShapeIndexA >= 0)
		{
			collidableIndexA = gpuChildShapes[childShapeIndexA].m_shapeIndex;
			b4_cuFloat4 childPosA = gpuChildShapes[childShapeIndexA].m_childPosition;
			b4_cuFloat4 childOrnA = gpuChildShapes[childShapeIndexA].m_childOrientation;
			b4_cuFloat4 newPosA = qtRotate(ornA, childPosA) + posA;
			b4_cuFloat4 newOrnA = qtMul(ornA, childOrnA);
			posA = newPosA;
			ornA = newOrnA;
		}
		else
		{
			collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
		}

		if (childShapeIndexB >= 0)
		{
			collidableIndexB = gpuChildShapes[childShapeIndexB].m_shapeIndex;
			b4_cuFloat4 childPosB = gpuChildShapes[childShapeIndexB].m_childPosition;
			b4_cuFloat4 childOrnB = gpuChildShapes[childShapeIndexB].m_childOrientation;
			b4_cuFloat4 newPosB = transform(&childPosB, &posB, &ornB);
			b4_cuFloat4 newOrnB = qtMul(ornB, childOrnB);
			posB = newPosB;
			ornB = newOrnB;
		}
		else
		{
			collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;
		}

		gpuHasCompoundSepNormalsOut[i] = 0;

		int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
		int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

		int shapeTypeA = collidables[collidableIndexA].m_shapeType;
		int shapeTypeB = collidables[collidableIndexB].m_shapeType;

		if ((shapeTypeA != B4_CU_SHAPE_CONVEX_HULL) || (shapeTypeB != B4_CU_SHAPE_CONVEX_HULL))
		{
			return;
		}

		int hasSeparatingAxis = 5;

		int numFacesA = convexShapes[shapeIndexA].m_numFaces;
		float dmin = FLT_MAX;
		posA.w = 0.f;
		posB.w = 0.f;
		b4_cuFloat4 c0local = convexShapes[shapeIndexA].m_localCenter;
		b4_cuFloat4 c0 = transform(&c0local, &posA, &ornA);
		b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
		b4_cuFloat4 c1 = transform(&c1local, &posB, &ornB);
		const b4_cuFloat4 DeltaC2 = c0 - c1;
		b4_cuFloat4 sepNormal = b4_cuMakeFloat4(1, 0, 0, 0);
		bool sepA = findSeparatingAxis(&convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA, ornA, posB,
									   ornB, DeltaC2, vertices, uniqueEdges, faces, indices, &sepNormal, &dmin, spec.convex);
		hasSeparatingAxis = 4;
		if (!sepA)
		{
			hasSeparatingAxis = 0;
		}
		else
		{
			bool sepB = findSeparatingAxis(&convexShapes[shapeIndexB], &convexShapes[shapeIndexA], posB, ornB, posA,
										   ornA, DeltaC2, vertices, uniqueEdges, faces, indices, &sepNormal, &dmin, spec.convex);

			if (!sepB)
			{
				hasSeparatingAxis = 0;
			}
			else  //(!sepB)
			{
				bool sepEE = findSeparatingAxisEdgeEdge(&convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA,
														ornA, posB, ornB, DeltaC2, vertices, uniqueEdges, faces,
														indices, &sepNormal, &dmin, spec.convex);
				if (sepEE)
				{
					gpuCompoundSepNormalsOut[i] = sepNormal;
					gpuHasCompoundSepNormalsOut[i] = 1;
				}  //sepEE
			}      //(!sepB)
		}          //(!sepA)
	}
}

//	The SAT of a compound child pair with a warp: its lanes take the face normals of A, then of B, then the edge
//	pairs, in turns; a separating axis found by any lane ends the pair, else the least overlap is reduced over the
//	lanes (as processCompoundPairsKernelOne, which takes them one after the other: some pairs of hulls of tens of
//	vertices took milliseconds there).
__device__ __forceinline__ bool warpAxis(const ConvexPolyhedronCL* hullA, const ConvexPolyhedronCL* hullB,
										 const b4_cuFloat4 posA, const b4_cuFloat4 ornA, const b4_cuFloat4 posB,
										 const b4_cuFloat4 ornB, b4_cuFloat4 axis, const b4_cuFloat4 DeltaC2,
										 const b4_cuFloat4* vertices, float margin, float* dmin, b4_cuFloat4* sep)
{
	if (dot3F4(DeltaC2, axis) < 0)
		axis *= -1.f;
	float d;
	if (!TestSepAxis(hullA, hullB, posA, ornA, posB, ornB, &axis, vertices, &d, margin))
		return false;
	if (d < *dmin)
	{
		*dmin = d;
		*sep = axis;
	}
	return true;
}

__global__ void processCompoundPairsWarpKernelImpl(const b4_cuInt4* gpuCompoundPairs, const BodyData* rigidBodies,
												   const btCollidableGpu* collidables,
												   const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
												   const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
												   const int* indices, btAabbCL* aabbs,
												   const btGpuChildShape* gpuChildShapes,
												   b4_cuFloat4* gpuCompoundSepNormalsOut,
												   volatile int* gpuHasCompoundSepNormalsOut, int numCompoundPairs,
												   const int* gCount, b4_cuSpeculative spec, int onlyMarked)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	const int n = gCount ? min(*gCount, numCompoundPairs) : numCompoundPairs;
	const int lane = threadIdx.x & 31;
	const int numWarps = (gridDim.x * blockDim.x) >> 5;
	//	32 pairs per warp: each lane looks at its own pair's shapes (a coalesced read), clears the flag of those that
	//	are not two hulls (a robot's capsules and spheres: most pairs), and the warp tests the hull pairs one after the
	//	other. (A warp per pair spent its loads finding that most have nothing to test.)
	//	(each pair's reach from the kernel's: B4_CU_SPECULATIVE_FOR_PAIR writes it in place)
	const b4_cuSpeculative kernelSpec = spec;
	for (int first = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 32; first < n; first += numWarps * 32)
	{
		const int mine = first + lane;
		bool hulls = false;
		if (mine < n)
		{
			if (onlyMarked)
			{
				hulls = (gpuHasCompoundSepNormalsOut[mine] == 2);
			}
			else
			{
				const b4_cuInt4 pair = gpuCompoundPairs[mine];
				const int a = pair.z >= 0 ? gpuChildShapes[pair.z].m_shapeIndex : rigidBodies[pair.x].m_collidableIdx;
				const int b = pair.w >= 0 ? gpuChildShapes[pair.w].m_shapeIndex : rigidBodies[pair.y].m_collidableIdx;
				hulls = collidables[a].m_shapeType == B4_CU_SHAPE_CONVEX_HULL &&
						collidables[b].m_shapeType == B4_CU_SHAPE_CONVEX_HULL;
				if (!hulls)
					gpuHasCompoundSepNormalsOut[mine] = 0;
			}
		}
		unsigned todo = __ballot_sync(0xffffffffu, hulls);
		while (todo)
		{
			const int i = first + __ffs(todo) - 1;
			todo &= todo - 1;
			const b4_cuInt4 pair = gpuCompoundPairs[i];
			spec = kernelSpec;
			B4_CU_SPECULATIVE_FOR_PAIR(spec, pair.x, pair.y);
			b4_cuFloat4 ornA = rigidBodies[pair.x].m_quat, posA = rigidBodies[pair.x].m_pos;
			b4_cuFloat4 ornB = rigidBodies[pair.y].m_quat, posB = rigidBodies[pair.y].m_pos;
			int collidableA, collidableB;
			if (pair.z >= 0)
			{
				collidableA = gpuChildShapes[pair.z].m_shapeIndex;
				const b4_cuFloat4 childPos = gpuChildShapes[pair.z].m_childPosition;
				posA = qtRotate(ornA, childPos) + posA;
				ornA = qtMul(ornA, gpuChildShapes[pair.z].m_childOrientation);
			}
			else
				collidableA = rigidBodies[pair.x].m_collidableIdx;
			if (pair.w >= 0)
			{
				collidableB = gpuChildShapes[pair.w].m_shapeIndex;
				const b4_cuFloat4 childPos = gpuChildShapes[pair.w].m_childPosition;
				posB = transform(&childPos, &posB, &ornB);
				ornB = qtMul(ornB, gpuChildShapes[pair.w].m_childOrientation);
			}
			else
				collidableB = rigidBodies[pair.y].m_collidableIdx;
			if (lane == 0)
				gpuHasCompoundSepNormalsOut[i] = 0;
			if (collidables[collidableA].m_shapeType != B4_CU_SHAPE_CONVEX_HULL ||
				collidables[collidableB].m_shapeType != B4_CU_SHAPE_CONVEX_HULL)
				continue;
			const ConvexPolyhedronCL* hullA = &convexShapes[collidables[collidableA].m_shapeIndex];
			const ConvexPolyhedronCL* hullB = &convexShapes[collidables[collidableB].m_shapeIndex];
			posA.w = 0.f;
			posB.w = 0.f;
			const b4_cuFloat4 c0local = hullA->m_localCenter, c1local = hullB->m_localCenter;
			const b4_cuFloat4 DeltaC2 = transform(&c0local, &posA, &ornA) - transform(&c1local, &posB, &ornB);
			float dmin = FLT_MAX;
			b4_cuFloat4 sep = b4_cuMakeFloat4(1, 0, 0, 0);
			bool apart = false;
			//	the face normals of A, then of B (oriented by DeltaC2 as findSeparatingAxis does)
			for (int f = lane; f < hullA->m_numFaces && !apart; f += 32)
				apart = !warpAxis(hullA, hullB, posA, ornA, posB, ornB, qtRotate(ornA, faces[hullA->m_faceOffset + f].m_plane),
								  DeltaC2, vertices, spec.convex, &dmin, &sep);
			apart = __any_sync(0xffffffffu, apart);
			for (int f = lane; f < hullB->m_numFaces && !apart; f += 32)
				apart = !warpAxis(hullA, hullB, posA, ornA, posB, ornB, qtRotate(ornB, faces[hullB->m_faceOffset + f].m_plane),
								  DeltaC2, vertices, spec.convex, &dmin, &sep);
			apart = __any_sync(0xffffffffu, apart);
			//	the edge pairs: by the Gauss map (sat_gauss_map.h) where it is cheaper, the lanes splitting the edges of
			//	the hull with more (the axis' sign does not matter here: it is oriented by DeltaC2 below)
			const int nA = hullA->m_numUniqueEdges, nB = hullB->m_numUniqueEdges;
			if (b4_cuGaussMapPreferred(hullA, hullB, uniqueEdges))
			{
				if (!apart)
					apart = b4_cuGaussEdgeCount(hullA, uniqueEdges) > b4_cuGaussEdgeCount(hullB, uniqueEdges)
								? !b4_cuGaussMapEdgeAxes(hullB, hullA, posB, ornB, posA, ornA, uniqueEdges, &sep, &dmin,
														 spec.convex, lane, 32)
								: !b4_cuGaussMapEdgeAxes(hullA, hullB, posA, ornA, posB, ornB, uniqueEdges, &sep, &dmin,
														 spec.convex, lane, 32);
			}
			else
			{
				for (int k = lane; k < nA * nB && !apart; k += 32)
				{
					const b4_cuFloat4 e0 = qtRotate(ornA, uniqueEdges[hullA->m_uniqueEdgesOffset + k / nB]);
					const b4_cuFloat4 e1 = qtRotate(ornB, uniqueEdges[hullB->m_uniqueEdgesOffset + k % nB]);
					const b4_cuFloat4 axis = cross3(e0, e1);
					if (!IsAlmostZero(axis))
						apart = !warpAxis(hullA, hullB, posA, ornA, posB, ornB, normalize3(axis), DeltaC2, vertices,
										  spec.convex, &dmin, &sep);
				}
			}
			apart = __any_sync(0xffffffffu, apart);
			if (apart)
				continue;
			//	the least overlap over the lanes (the lowest lane among equals)
			int best = lane;
			for (int offset = 16; offset > 0; offset >>= 1)
			{
				const float od = __shfl_xor_sync(0xffffffffu, dmin, offset);
				const int ob = __shfl_xor_sync(0xffffffffu, best, offset);
				if (od < dmin || (od == dmin && ob < best))
				{
					dmin = od;
					best = ob;
				}
			}
			const float sx = __shfl_sync(0xffffffffu, sep.x, best), sy = __shfl_sync(0xffffffffu, sep.y, best),
						sz = __shfl_sync(0xffffffffu, sep.z, best);
			if (lane == 0)
			{
				sep = b4_cuMakeFloat4(sx, sy, sz, 0.f);
				if (dot3F4(-DeltaC2, sep) > 0.0f)
					sep = -sep;
				gpuCompoundSepNormalsOut[i] = sep;
				gpuHasCompoundSepNormalsOut[i] = 1;
			}
		}
	}
}

//	A grid-stride loop over the device count gCount (at most numCompoundPairs, the
//	buffers' capacity), so that the launch width needs no count from the host.
__global__ void processCompoundPairsKernelImpl(const b4_cuInt4* gpuCompoundPairs, const BodyData* rigidBodies,
											   const btCollidableGpu* collidables,
											   const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
											   const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
											   const int* indices, btAabbCL* aabbs,
											   const btGpuChildShape* gpuChildShapes,
											   b4_cuFloat4* gpuCompoundSepNormalsOut,
											   volatile int* gpuHasCompoundSepNormalsOut, int numCompoundPairs, const int* gCount,
											   b4_cuSpeculative spec, int onlyMarked)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	const int n = gCount ? min(*gCount, numCompoundPairs) : numCompoundPairs;
	for (int i = get_global_id(0); i < n; i += gridDim.x * blockDim.x)
		processCompoundPairsKernelOne(i, gpuCompoundPairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs, gpuChildShapes, gpuCompoundSepNormalsOut, gpuHasCompoundSepNormalsOut, numCompoundPairs, spec, onlyMarked);
}

// work-in-progress
//	Legacy: with the legacy midphase's walk of two compounds' BVHs (B4_COMPOUND_MIDPHASE_LEGACY, the only one
//	that reaches it), whose stack of node pairs takes 2 KB a thread; the driver reserves a kernel's stack for
//	every thread the GPU can run, from its first launch on, so the other midphases launch the kernel without.
template <bool Legacy>
__global__ void findCompoundPairsKernelImpl(const b4_cuInt4* pairs, const BodyData* rigidBodies,
											const btCollidableGpu* collidables,
											const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
											const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
											b4_cuAabb_t* aabbLocalSpace, const btGpuChildShape* gpuChildShapes,
											b4_cuInt4* gpuCompoundPairsOut, volatile int* numCompoundPairsOut,
											const b4_cuBvhSubtreeInfo* subtrees, const b4_cuQuantizedBvhNode* quantizedNodes,
											const b4_cuBvhInfo* bvhInfos, int numPairs, int maxNumCompoundPairsCapacity, const int* gNumPairs,
											int midphase, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	//	Launch grids are sized from a reserved capacity so they stay fixed
	//	across steps (a CUDA graph bakes them in); the real count comes from
	//	device memory. See b4_CudaGraphRegionCUDA.
	if (gNumPairs)
		numPairs = *gNumPairs;

	int i = get_global_id(0);

	if (i < numPairs)
	{
		int bodyIndexA = pairs[i].x;
		int bodyIndexB = pairs[i].y;
		B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

		int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
		int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

		int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
		int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

		//once the broadphase avoids static-static pairs, we can remove this test
		if ((rigidBodies[bodyIndexA].m_invMass == 0) && (rigidBodies[bodyIndexB].m_invMass == 0))
		{
			return;
		}

		const bool compoundA = collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS;
		const bool compoundB = collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS;
		if (midphase != B4_COMPOUND_MIDPHASE_LEGACY && (compoundA || compoundB))
		{
			//	B4_COMPOUND_MIDPHASE_BVH runs in compoundMidphaseKernel, a warp per
			//	pair; this is the flat one. See b4_CompoundMidphase.h. A compound's
			//	m_shapeIndex is where its children start in the shared child array, a
			//	leaf holds the index within the compound, and -1 stands for the side
			//	that is not a compound.
			if (midphase != B4_COMPOUND_MIDPHASE_FLAT)
				return;
			auto emitPair = [&](int childA, int childB) {
				int compoundPairIdx = atomic_inc((int*)numCompoundPairsOut);
				if (compoundPairIdx < maxNumCompoundPairsCapacity)
					gpuCompoundPairsOut[compoundPairIdx] = b4_cuMakeInt4(bodyIndexA, bodyIndexB, childA, childB);
			};
			if (compoundA && compoundB)
			{
				const b4_cuBvhInfo infoA = bvhInfos[collidables[collidableIndexA].m_compoundBvhIndex];
				const b4_cuBvhInfo infoB = bvhInfos[collidables[collidableIndexB].m_compoundBvhIndex];
				const b4_cuMidphaseTransform x =
					b4_cuMidphaseRelative(rigidBodies[bodyIndexA].m_pos, rigidBodies[bodyIndexA].m_quat,
										   rigidBodies[bodyIndexB].m_pos, rigidBodies[bodyIndexB].m_quat);
				b4_cuMidphaseTreeVsTree(&quantizedNodes[infoA.m_nodeOffset], infoA, 0, &quantizedNodes[infoB.m_nodeOffset],
										 infoB, 0, x, true, spec.convex, [&](int leafA, int leafB) {
											 emitPair(shapeIndexA + leafA, shapeIndexB + leafB);
										 });
				return;
			}

			//	One compound, against a convex hull, a sphere or a plane: each child's
			//	box against the other shape's, carried into the compound's frame. A
			//	triangle mesh is bvhTraversalKernel's.
			const int compoundBody = compoundA ? bodyIndexA : bodyIndexB;
			const int otherBody = compoundA ? bodyIndexB : bodyIndexA;
			const int compoundCollidable = compoundA ? collidableIndexA : collidableIndexB;
			const int otherCollidable = compoundA ? collidableIndexB : collidableIndexA;
			if (collidables[otherCollidable].m_shapeType == B4_CU_SHAPE_CONCAVE_TRIMESH)
				return;
			const b4_cuBvhInfo info = bvhInfos[collidables[compoundCollidable].m_compoundBvhIndex];
			const b4_cuMidphaseTransform x =
				b4_cuMidphaseRelative(rigidBodies[compoundBody].m_pos, rigidBodies[compoundBody].m_quat,
									   rigidBodies[otherBody].m_pos, rigidBodies[otherBody].m_quat);
			b4_cuFloat4 centre, half;
			b4_cuMidphaseBoxIntoA(x, aabbLocalSpace[otherCollidable].m_minVec, aabbLocalSpace[otherCollidable].m_maxVec,
								   &centre, &half);
			//	(grown as far as its speculative contacts reach, as its world box is: b4_UpdateAabbs.h)
			const int otherType = collidables[otherCollidable].m_shapeType;
			const float reach =
				otherType == B4_CU_SHAPE_SPHERE || otherType == B4_NP_SHAPE_CAPSULE ? spec.sphere : spec.convex;
			half += b4_cuMakeFloat4(reach, reach, reach, 0.f);
			const int base = collidables[compoundCollidable].m_shapeIndex;
			b4_cuMidphaseQuery(&quantizedNodes[info.m_nodeOffset], info, 0, centre, half, true, [&](int leaf, int) {
				if (compoundA)
					emitPair(base + leaf, -1);
				else
					emitPair(-1, base + leaf);
			});
			return;
		}

		if (Legacy && (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS) &&
			(collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS))
		{
			int bvhA = collidables[collidableIndexA].m_compoundBvhIndex;
			int bvhB = collidables[collidableIndexB].m_compoundBvhIndex;
			int numSubTreesA = bvhInfos[bvhA].m_numSubTrees;
			int subTreesOffsetA = bvhInfos[bvhA].m_subTreeOffset;
			int subTreesOffsetB = bvhInfos[bvhB].m_subTreeOffset;

			int numSubTreesB = bvhInfos[bvhB].m_numSubTrees;

			b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
			b4_cuQuat ornA = rigidBodies[bodyIndexA].m_quat;

			b4_cuQuat ornB = rigidBodies[bodyIndexB].m_quat;
			b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;

			for (int p = 0; p < numSubTreesA; p++)
			{
				b4_cuBvhSubtreeInfo subtreeA = subtrees[subTreesOffsetA + p];
				b4_cuFloat4 treeAminLocal = b4_cuMyUnQuantize(subtreeA.m_quantizedAabbMin, bvhInfos[bvhA].m_quantization,
													  bvhInfos[bvhA].m_aabbMin);
				b4_cuFloat4 treeAmaxLocal = b4_cuMyUnQuantize(subtreeA.m_quantizedAabbMax, bvhInfos[bvhA].m_quantization,
													  bvhInfos[bvhA].m_aabbMin);

				b4_cuFloat4 aabbAMinOut, aabbAMaxOut;
				float margin = 0.5f * spec.convex;  // (each box half the reach)
				b4_cuTransformAabb2(treeAminLocal, treeAmaxLocal, margin, posA, ornA, &aabbAMinOut, &aabbAMaxOut);

				for (int q = 0; q < numSubTreesB; q++)
				{
					b4_cuBvhSubtreeInfo subtreeB = subtrees[subTreesOffsetB + q];

					b4_cuFloat4 treeBminLocal = b4_cuMyUnQuantize(subtreeB.m_quantizedAabbMin, bvhInfos[bvhB].m_quantization,
														  bvhInfos[bvhB].m_aabbMin);
					b4_cuFloat4 treeBmaxLocal = b4_cuMyUnQuantize(subtreeB.m_quantizedAabbMax, bvhInfos[bvhB].m_quantization,
														  bvhInfos[bvhB].m_aabbMin);

					b4_cuFloat4 aabbBMinOut, aabbBMaxOut;
					float margin2 = 0.5f * spec.convex;
					b4_cuTransformAabb2(treeBminLocal, treeBmaxLocal, margin2, posB, ornB, &aabbBMinOut, &aabbBMaxOut);

					bool aabbOverlap = b4_cuTestAabbAgainstAabb(aabbAMinOut, aabbAMaxOut, aabbBMinOut, aabbBMaxOut);
					if (aabbOverlap)
					{
						int startNodeIndexA = subtreeA.m_rootNodeIndex + bvhInfos[bvhA].m_nodeOffset;
						int endNodeIndexA = startNodeIndexA + subtreeA.m_subtreeSize;

						int startNodeIndexB = subtreeB.m_rootNodeIndex + bvhInfos[bvhB].m_nodeOffset;
						int endNodeIndexB = startNodeIndexB + subtreeB.m_subtreeSize;

						b4_cuInt2 nodeStack[B4_MAX_STACK_DEPTH];
						b4_cuInt2 node0;
						node0.x = startNodeIndexA;
						node0.y = startNodeIndexB;
						int maxStackDepth = B4_MAX_STACK_DEPTH;
						int depth = 0;
						nodeStack[depth++] = node0;

						do
						{
							b4_cuInt2 node = nodeStack[--depth];

							b4_cuFloat4 aMinLocal = b4_cuMyUnQuantizeGlobal(quantizedNodes[node.x].m_quantizedAabbMin,
																	bvhInfos[bvhA].m_quantization,
																	bvhInfos[bvhA].m_aabbMin);
							b4_cuFloat4 aMaxLocal = b4_cuMyUnQuantizeGlobal(quantizedNodes[node.x].m_quantizedAabbMax,
																	bvhInfos[bvhA].m_quantization,
																	bvhInfos[bvhA].m_aabbMin);

							b4_cuFloat4 bMinLocal = b4_cuMyUnQuantizeGlobal(quantizedNodes[node.y].m_quantizedAabbMin,
																	bvhInfos[bvhB].m_quantization,
																	bvhInfos[bvhB].m_aabbMin);
							b4_cuFloat4 bMaxLocal = b4_cuMyUnQuantizeGlobal(quantizedNodes[node.y].m_quantizedAabbMax,
																	bvhInfos[bvhB].m_quantization,
																	bvhInfos[bvhB].m_aabbMin);

							float margin3 = 0.5f * spec.convex;
							b4_cuFloat4 aabbAMinOut2, aabbAMaxOut2;
							b4_cuTransformAabb2(aMinLocal, aMaxLocal, margin3, posA, ornA, &aabbAMinOut2, &aabbAMaxOut2);

							b4_cuFloat4 aabbBMinOut2, aabbBMaxOut2;
							b4_cuTransformAabb2(bMinLocal, bMaxLocal, margin3, posB, ornB, &aabbBMinOut2, &aabbBMaxOut2);

							bool nodeOverlap =
								b4_cuTestAabbAgainstAabb(aabbAMinOut2, aabbAMaxOut2, aabbBMinOut2, aabbBMaxOut2);
							if (nodeOverlap)
							{
								bool isLeafA = b4_cuIsLeafNodeGlobal(&quantizedNodes[node.x]);
								bool isLeafB = b4_cuIsLeafNodeGlobal(&quantizedNodes[node.y]);
								bool isInternalA = !isLeafA;
								bool isInternalB = !isLeafB;

								//fail, even though it might hit two leaf nodes
								if (depth + 4 > maxStackDepth && !(isLeafA && isLeafB))
								{
									continue;
								}

								if (isInternalA)
								{
									int nodeAleftChild = node.x + 1;
									bool isNodeALeftChildLeaf = b4_cuIsLeafNodeGlobal(&quantizedNodes[node.x + 1]);
									int nodeArightChild =
										isNodeALeftChildLeaf
											? node.x + 2
											: node.x + 1 + b4_cuGetEscapeIndexGlobal(&quantizedNodes[node.x + 1]);

									if (isInternalB)
									{
										int nodeBleftChild = node.y + 1;
										bool isNodeBLeftChildLeaf = b4_cuIsLeafNodeGlobal(&quantizedNodes[node.y + 1]);
										int nodeBrightChild =
											isNodeBLeftChildLeaf
												? node.y + 2
												: node.y + 1 + b4_cuGetEscapeIndexGlobal(&quantizedNodes[node.y + 1]);

										nodeStack[depth++] = b4_cuMakeInt2(nodeAleftChild, nodeBleftChild);
										nodeStack[depth++] = b4_cuMakeInt2(nodeArightChild, nodeBleftChild);
										nodeStack[depth++] = b4_cuMakeInt2(nodeAleftChild, nodeBrightChild);
										nodeStack[depth++] = b4_cuMakeInt2(nodeArightChild, nodeBrightChild);
									}
									else
									{
										nodeStack[depth++] = b4_cuMakeInt2(nodeAleftChild, node.y);
										nodeStack[depth++] = b4_cuMakeInt2(nodeArightChild, node.y);
									}
								}
								else
								{
									if (isInternalB)
									{
										int nodeBleftChild = node.y + 1;
										bool isNodeBLeftChildLeaf = b4_cuIsLeafNodeGlobal(&quantizedNodes[node.y + 1]);
										int nodeBrightChild =
											isNodeBLeftChildLeaf
												? node.y + 2
												: node.y + 1 + b4_cuGetEscapeIndexGlobal(&quantizedNodes[node.y + 1]);
										nodeStack[depth++] = b4_cuMakeInt2(node.x, nodeBleftChild);
										nodeStack[depth++] = b4_cuMakeInt2(node.x, nodeBrightChild);
									}
									else
									{
										int compoundPairIdx = atomic_inc((int*)numCompoundPairsOut);
										if (compoundPairIdx < maxNumCompoundPairsCapacity)
										{
											//	A BVH leaf holds the child's index within its own compound;
											//	the child shape array is shared by every compound, and a
											//	compound's m_shapeIndex is where its children start in it.
											int childShapeIndexA2 = shapeIndexA + b4_cuGetTriangleIndexGlobal(&quantizedNodes[node.x]);
											int childShapeIndexB2 = shapeIndexB + b4_cuGetTriangleIndexGlobal(&quantizedNodes[node.y]);
											gpuCompoundPairsOut[compoundPairIdx] =
												b4_cuMakeInt4(bodyIndexA, bodyIndexB, childShapeIndexA2,
														   childShapeIndexB2);
										}
									}
								}
							}
						} while (depth);
					}
				}
			}

			return;
		}

		if ((collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS) ||
			(collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS))
		{
			if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
			{
				int numChildrenA = collidables[collidableIndexA].m_numChildShapes;
				for (int c = 0; c < numChildrenA; c++)
				{
					int childShapeIndexA = collidables[collidableIndexA].m_shapeIndex + c;
					int childColIndexA = gpuChildShapes[childShapeIndexA].m_shapeIndex;

					b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
					b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
					b4_cuFloat4 childPosA = gpuChildShapes[childShapeIndexA].m_childPosition;
					b4_cuFloat4 childOrnA = gpuChildShapes[childShapeIndexA].m_childOrientation;
					b4_cuFloat4 newPosA = qtRotate(ornA, childPosA) + posA;
					b4_cuFloat4 newOrnA = qtMul(ornA, childOrnA);

					int shapeIndexA2 = collidables[childColIndexA].m_shapeIndex;
					b4_cuAabb_t aabbAlocal = aabbLocalSpace[shapeIndexA2];
					float margin = 0.5f * spec.convex;  // (each box half the reach)

					b4_cuFloat4 aabbAMinWS;
					b4_cuFloat4 aabbAMaxWS;

					b4_cuTransformAabb2(aabbAlocal.m_minVec, aabbAlocal.m_maxVec, margin, newPosA, newOrnA, &aabbAMinWS,
									 &aabbAMaxWS);

					if (collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
					{
						int numChildrenB = collidables[collidableIndexB].m_numChildShapes;
						for (int b = 0; b < numChildrenB; b++)
						{
							int childShapeIndexB = collidables[collidableIndexB].m_shapeIndex + b;
							int childColIndexB = gpuChildShapes[childShapeIndexB].m_shapeIndex;
							b4_cuFloat4 ornB2 = rigidBodies[bodyIndexB].m_quat;
							b4_cuFloat4 posB2 = rigidBodies[bodyIndexB].m_pos;
							b4_cuFloat4 childPosB = gpuChildShapes[childShapeIndexB].m_childPosition;
							b4_cuFloat4 childOrnB = gpuChildShapes[childShapeIndexB].m_childOrientation;
							b4_cuFloat4 newPosB = transform(&childPosB, &posB2, &ornB2);
							b4_cuFloat4 newOrnB = qtMul(ornB2, childOrnB);

							int shapeIndexB2 = collidables[childColIndexB].m_shapeIndex;
							b4_cuAabb_t aabbBlocal = aabbLocalSpace[shapeIndexB2];

							b4_cuFloat4 aabbBMinWS;
							b4_cuFloat4 aabbBMaxWS;

							b4_cuTransformAabb2(aabbBlocal.m_minVec, aabbBlocal.m_maxVec, margin, newPosB, newOrnB,
											 &aabbBMinWS, &aabbBMaxWS);

							bool aabbOverlap = b4_cuTestAabbAgainstAabb(aabbAMinWS, aabbAMaxWS, aabbBMinWS, aabbBMaxWS);
							if (aabbOverlap)
							{
								int numFacesA = convexShapes[shapeIndexA2].m_numFaces;
								float dmin = FLT_MAX;
								b4_cuFloat4 posA2 = newPosA;
								posA2.w = 0.f;
								b4_cuFloat4 posB3 = newPosB;
								posB3.w = 0.f;
								b4_cuFloat4 c0local = convexShapes[shapeIndexA2].m_localCenter;
								b4_cuFloat4 ornA2 = newOrnA;
								b4_cuFloat4 c0 = transform(&c0local, &posA2, &ornA2);
								b4_cuFloat4 c1local = convexShapes[shapeIndexB2].m_localCenter;
								b4_cuFloat4 ornB3 = newOrnB;
								b4_cuFloat4 c1 = transform(&c1local, &posB3, &ornB3);
								const b4_cuFloat4 DeltaC2 = c0 - c1;

								{  //
									int compoundPairIdx = atomic_inc((int*)numCompoundPairsOut);
									if (compoundPairIdx < maxNumCompoundPairsCapacity)
									{
										gpuCompoundPairsOut[compoundPairIdx] =
											b4_cuMakeInt4(bodyIndexA, bodyIndexB, childShapeIndexA, childShapeIndexB);
									}
								}  //
							}      //fi(1)
						}          //for (int b=0
					}              //if (collidables[collidableIndexB].
					else
					{
						if (1)
						{
							int numFacesA = convexShapes[shapeIndexA2].m_numFaces;
							float dmin = FLT_MAX;
							b4_cuFloat4 posA2 = newPosA;
							posA2.w = 0.f;
							b4_cuFloat4 posB2 = rigidBodies[bodyIndexB].m_pos;
							posB2.w = 0.f;
							b4_cuFloat4 c0local = convexShapes[shapeIndexA2].m_localCenter;
							b4_cuFloat4 ornA2 = newOrnA;
							b4_cuFloat4 c0 = transform(&c0local, &posA2, &ornA2);
							b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
							b4_cuFloat4 ornB2 = rigidBodies[bodyIndexB].m_quat;
							b4_cuFloat4 c1 = transform(&c1local, &posB2, &ornB2);
							const b4_cuFloat4 DeltaC2 = c0 - c1;

							{
								int compoundPairIdx = atomic_inc((int*)numCompoundPairsOut);
								if (compoundPairIdx < maxNumCompoundPairsCapacity)
								{
									gpuCompoundPairsOut[compoundPairIdx] =
										b4_cuMakeInt4(bodyIndexA, bodyIndexB, childShapeIndexA, -1);
								}  //if (compoundPairIdx<maxNumCompoundPairsCapacity)
							}      //
						}          //fi (1)
					}
				}  //for (int c=0
				return;
			}
			if ((collidables[collidableIndexA].m_shapeType != B4_CU_SHAPE_CONCAVE_TRIMESH) &&
				(collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS))
			{
				int numChildrenB = collidables[collidableIndexB].m_numChildShapes;
				for (int b = 0; b < numChildrenB; b++)
				{
					int childShapeIndexB = collidables[collidableIndexB].m_shapeIndex + b;
					int childColIndexB = gpuChildShapes[childShapeIndexB].m_shapeIndex;
					b4_cuFloat4 ornB2 = rigidBodies[bodyIndexB].m_quat;
					b4_cuFloat4 posB2 = rigidBodies[bodyIndexB].m_pos;
					b4_cuFloat4 childPosB = gpuChildShapes[childShapeIndexB].m_childPosition;
					b4_cuFloat4 childOrnB = gpuChildShapes[childShapeIndexB].m_childOrientation;
					b4_cuFloat4 newPosB = qtRotate(ornB2, childPosB) + posB2;
					b4_cuFloat4 newOrnB = qtMul(ornB2, childOrnB);

					int shapeIndexB2 = collidables[childColIndexB].m_shapeIndex;

					//////////////////////////////////////

					if (1)
					{
						int numFacesA = convexShapes[shapeIndexA].m_numFaces;
						float dmin = FLT_MAX;
						b4_cuFloat4 posA2 = rigidBodies[bodyIndexA].m_pos;
						posA2.w = 0.f;
						b4_cuFloat4 posB3 = newPosB;
						posB3.w = 0.f;
						b4_cuFloat4 c0local = convexShapes[shapeIndexA].m_localCenter;
						b4_cuFloat4 ornA2 = rigidBodies[bodyIndexA].m_quat;
						b4_cuFloat4 c0 = transform(&c0local, &posA2, &ornA2);
						b4_cuFloat4 c1local = convexShapes[shapeIndexB2].m_localCenter;
						b4_cuFloat4 ornB3 = newOrnB;
						b4_cuFloat4 c1 = transform(&c1local, &posB3, &ornB3);
						const b4_cuFloat4 DeltaC2 = c0 - c1;
						{  //
							int compoundPairIdx = atomic_inc((int*)numCompoundPairsOut);
							if (compoundPairIdx < maxNumCompoundPairsCapacity)
							{
								gpuCompoundPairsOut[compoundPairIdx] =
									b4_cuMakeInt4(bodyIndexA, bodyIndexB, -1, childShapeIndexB);
							}  //fi (compoundPairIdx<maxNumCompoundPairsCapacity)
						}      //
					}          //fi (1)
				}              //for (int b=0;b<numChildrenB;b++)
				return;
			}
			return;
		}
	}  //i<numPairs
}

// work-in-progress
__global__ void findSeparatingAxisKernelImpl(const b4_cuInt4* pairs, const BodyData* rigidBodies,
											 const btCollidableGpu* collidables,
											 const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
											 const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
											 btAabbCL* aabbs, b4_cuFloat4* separatingNormals,
											 volatile int* hasSeparatingAxis, int numPairs, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int i = get_global_id(0);

	if (i < numPairs)
	{
		int bodyIndexA = pairs[i].x;
		int bodyIndexB = pairs[i].y;
		B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

		int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
		int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

		int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
		int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

		//once the broadphase avoids static-static pairs, we can remove this test
		if ((rigidBodies[bodyIndexA].m_invMass == 0) && (rigidBodies[bodyIndexB].m_invMass == 0))
		{
			hasSeparatingAxis[i] = 0;
			return;
		}

		if ((collidables[collidableIndexA].m_shapeType != B4_CU_SHAPE_CONVEX_HULL) ||
			(collidables[collidableIndexB].m_shapeType != B4_CU_SHAPE_CONVEX_HULL))
		{
			hasSeparatingAxis[i] = 0;
			return;
		}

		if ((collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_CONCAVE_TRIMESH))
		{
			hasSeparatingAxis[i] = 0;
			return;
		}

		int numFacesA = convexShapes[shapeIndexA].m_numFaces;

		float dmin = FLT_MAX;

		b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
		posA.w = 0.f;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
		posB.w = 0.f;
		b4_cuFloat4 c0local = convexShapes[shapeIndexA].m_localCenter;
		b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
		b4_cuFloat4 c0 = transform(&c0local, &posA, &ornA);
		b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
		b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
		b4_cuFloat4 c1 = transform(&c1local, &posB, &ornB);
		const b4_cuFloat4 DeltaC2 = c0 - c1;
		b4_cuFloat4 sepNormal;

		bool sepA = findSeparatingAxis(&convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA, ornA, posB,
									   ornB, DeltaC2, vertices, uniqueEdges, faces, indices, &sepNormal, &dmin, spec.convex);
		hasSeparatingAxis[i] = 4;
		if (!sepA)
		{
			hasSeparatingAxis[i] = 0;
		}
		else
		{
			bool sepB = findSeparatingAxis(&convexShapes[shapeIndexB], &convexShapes[shapeIndexA], posB, ornB, posA,
										   ornA, DeltaC2, vertices, uniqueEdges, faces, indices, &sepNormal, &dmin, spec.convex);

			if (!sepB)
			{
				hasSeparatingAxis[i] = 0;
			}
			else
			{
				bool sepEE = findSeparatingAxisEdgeEdge(&convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA,
														ornA, posB, ornB, DeltaC2, vertices, uniqueEdges, faces,
														indices, &sepNormal, &dmin, spec.convex);
				if (!sepEE)
				{
					hasSeparatingAxis[i] = 0;
				}
				else
				{
					hasSeparatingAxis[i] = 1;
					separatingNormals[i] = sepNormal;
				}
			}
		}
	}
}

//	The start of a step's SAT cache (sat_cache.h): clears the half of the table the step writes - the one the
//	previous step read - for satCacheFlipKernelImpl to make it the current one.
__global__ void satCacheClearKernelImpl(unsigned long long* keys, int capacity, const int* parity)
{
	const int next = (*parity + 1) & 1;
	unsigned long long* half = keys + (size_t)capacity * next;
	for (int k = get_global_id(0); k < capacity; k += gridDim.x * blockDim.x)
		half[k] = B4_SAT_CACHE_EMPTY;
}

__global__ void satCacheFlipKernelImpl(int* parity) { *parity = (*parity + 1) & 1; }

//	A pair whose cached axis was taken this step but clipped to no points loses its entry, so that the next step
//	runs the full test (Box3D takes a cached feature only when the contact it builds touches).
__global__ void satCacheDropUntouchedKernelImpl(const b4_cuInt4* pairs, const int* satState,
												const int* hasSeparatingAxis, const b4_cuInt4* clippingFaces,
												int numPairs, const int* gNumPairs, b4_cuSatCache satCache)
{
	if (gNumPairs)
		numPairs = *gNumPairs;
	const int i = get_global_id(0);
	if (i >= numPairs || satState[i] != 1 || (hasSeparatingAxis[i] && clippingFaces[i].w > 0))
		return;
	bool swapped;
	const unsigned long long key = b4_cuSatCacheKey(pairs[i].x, pairs[i].y, &swapped);
	const b4_cuSatCacheTables t = b4_cuSatCacheResolve(satCache);
	b4_cuSatCacheEntry* e =
		const_cast<b4_cuSatCacheEntry*>(b4_cuSatCacheFind(t.nextKeys, t.nextEntries, t.nextCapacity, key));
	if (e)
		e->type = B4_SAT_AXIS_NONE;
}

//	A pair's axis from the previous step (sat_cache.h; e in the pair's order) at the pair's poses: -1 when it no longer
//	applies (an index out of range, or edges whose arcs no longer cross), 0 when the hulls are apart along it by more
//	than margin, else 1. *axis (world, either sign) and *separation are set in both of the last two cases (faces and
//	axes are measured as the full test measures them: both hulls projected).
__device__ int satCachedAxis(const b4_cuSatCacheEntry& e, bool axisInB, const ConvexPolyhedronCL* hullA,
							 const ConvexPolyhedronCL* hullB, b4_cuFloat4 posA, b4_cuFloat4 ornA, b4_cuFloat4 posB,
							 b4_cuFloat4 ornB, const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
							 const btGpuFace* faces, float margin, b4_cuFloat4* axis, float* separation)
{
	if (e.type == B4_SAT_AXIS_EDGES)
	{
		if (!b4_cuGaussMapEdgePair(hullA, hullB, posA, ornA, posB, ornB, uniqueEdges, e.indexA, e.indexB, axis,
								   separation))
			return -1;
		return *separation > margin ? 0 : 1;
	}
	if (e.type == B4_SAT_AXIS_FACE_A && e.indexA < hullA->m_numFaces)
		*axis = qtRotate(ornA, faces[hullA->m_faceOffset + e.indexA].m_plane);
	else if (e.type == B4_SAT_AXIS_FACE_B && e.indexB < hullB->m_numFaces)
		*axis = qtRotate(ornB, faces[hullB->m_faceOffset + e.indexB].m_plane);
	else if (e.type == B4_SAT_AXIS_NORMAL)
		*axis = b4_cuSatCacheAxis(e, axisInB, ornA, ornB);
	else
		return -1;
	axis->w = 0.f;
	float min0, max0, min1, max1;
	project(hullA, posA, ornA, axis, vertices, &min0, &max0);
	project(hullB, posB, ornB, axis, vertices, &min1, &max1);
	const float d0 = max0 - min1, d1 = max1 - min0;
	*separation = -(d0 < d1 ? d0 : d1);
	return B4_CU_PROJECTIONS_APART(min0, max0, min1, max1, margin) ? 0 : 1;
}

__global__ void findSeparatingAxisVertexFaceKernelImpl(const b4_cuInt4* pairs, const BodyData* rigidBodies,
													   const btCollidableGpu* collidables,
													   const ConvexPolyhedronCL* convexShapes,
													   const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
													   const btGpuFace* faces, const int* indices, btAabbCL* aabbs,
													   b4_cuFloat4* separatingNormals,
													   volatile int* hasSeparatingAxis, float* dmins, int numPairs, const int* gNumPairs,
													   b4_cuSpeculative spec, b4_cuSatCache satCache, int* satState,
													   b4_cuSatCacheEntry* satPending, const int* supportIndex,
													   int numSupportIndices, int gjkAllHulls, int markSeparatedForGjk)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	//	Launch grids are sized from a reserved capacity so they stay fixed
	//	across steps (a CUDA graph bakes them in); the real count comes from
	//	device memory. See b4_CudaGraphRegionCUDA.
	if (gNumPairs)
		numPairs = *gNumPairs;

	int i = get_global_id(0);

	if (i < numPairs)
	{
		//	(0: not a hull pair; 1: the cached axis was taken; 2: the cached axis separates; 3: the full test - see
		//	sat_cache.h)
		if (satState)
			satState[i] = 0;

		int bodyIndexA = pairs[i].x;
		int bodyIndexB = pairs[i].y;
		B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

		int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
		int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

		int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
		int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

		hasSeparatingAxis[i] = 0;

		//once the broadphase avoids static-static pairs, we can remove this test
		if ((rigidBodies[bodyIndexA].m_invMass == 0) && (rigidBodies[bodyIndexB].m_invMass == 0))
		{
			return;
		}

		if ((collidables[collidableIndexA].m_shapeType != B4_CU_SHAPE_CONVEX_HULL) ||
			(collidables[collidableIndexB].m_shapeType != B4_CU_SHAPE_CONVEX_HULL))
		{
			return;
		}

		//	(a pair that takes GJK / EPA - a hull with a support shape, or setHullContactMethod - is
		//	supportContactsKernel's: support_contacts_cuda.h)
		if (gjkAllHulls ||
			(supportIndex && ((collidableIndexA < numSupportIndices && supportIndex[collidableIndexA] >= 0) ||
							  (collidableIndexB < numSupportIndices && supportIndex[collidableIndexB] >= 0))))
			return;

		int numFacesA = convexShapes[shapeIndexA].m_numFaces;

		float dmin = FLT_MAX;

		dmins[i] = dmin;

		b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
		posA.w = 0.f;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
		posB.w = 0.f;
		b4_cuFloat4 c0local = convexShapes[shapeIndexA].m_localCenter;
		b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
		b4_cuFloat4 c0 = transform(&c0local, &posA, &ornA);
		b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
		b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
		b4_cuFloat4 c1 = transform(&c1local, &posB, &ornB);
		const b4_cuFloat4 DeltaC2 = c0 - c1;
		b4_cuFloat4 sepNormal;

		//	The pair's axis from the previous step, alone (sat_cache.h): still apart, the pair is done; near or
		//	overlapping with a separation within the slop of last step's, the axis is taken without the full test.
		const bool cacheOn = satCache.capacity > 0;
		bool swapped = false;
		unsigned long long key = 0;
		b4_cuSatCacheTables tables;
		if (cacheOn)
		{
			tables = b4_cuSatCacheResolve(satCache);
			key = b4_cuSatCacheKey(bodyIndexA, bodyIndexB, &swapped);
			const b4_cuSatCacheEntry* found =
				b4_cuSatCacheFind(tables.prevKeys, tables.prevEntries, tables.prevCapacity, key);
			if (found)
			{
				bool axisInB = false;
				b4_cuSatCacheEntry e;
				b4_cuFloat4 axis;
				float separation = 0.f;
				const int verdict =
					b4_cuSatCacheForPair(*found, swapped, shapeIndexA, shapeIndexB, &e, &axisInB)
						? satCachedAxis(e, axisInB, &convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA, ornA,
										posB, ornB, vertices, uniqueEdges, faces, spec.convex, &axis, &separation)
						: -1;
				const bool crossedToOverlap = markSeparatedForGjk && spec.convex > 0.f && e.separation > 0.f &&
												separation <= 0.f;
				if (verdict == 0 ||
					(verdict == 1 && !crossedToOverlap && fabsf(separation - e.separation) < satCache.slop))
				{
					b4_cuSatCacheInsert(tables.nextKeys, tables.nextEntries, tables.nextCapacity, key,
										b4_cuSatCacheMake(e.type, e.indexA, e.indexB, separation, axis, ornA, ornB,
														  swapped, true, shapeIndexA, shapeIndexB),
										satCache.overflow);
					if (verdict == 0)
					{
						satState[i] = 2;
						return;
					}
					if (dot3F4(-DeltaC2, axis) > 0.0f)
						axis = -axis;
					dmins[i] = -separation;
					separatingNormals[i] = axis;
					//	If the cached axis strictly separates the pair, hand straight to GJK (flag 2) under GJK_SAT.
					hasSeparatingAxis[i] = (markSeparatedForGjk && spec.convex > 0.f && separation > 0.f) ? 2 : 1;
					satState[i] = 1;
					return;
				}
			}
		}

		if (cacheOn)
			satState[i] = 3;
		int faceA = -1, faceB = -1;
		bool sepA = findSeparatingAxis(&convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA, ornA, posB,
									   ornB, DeltaC2, vertices, uniqueEdges, faces, indices, &sepNormal, &dmin, spec.convex,
									   &faceA);
		hasSeparatingAxis[i] = 4;
		if (!sepA)
		{
			hasSeparatingAxis[i] = 0;
			if (cacheOn && faceA >= 0)
				b4_cuSatCacheInsert(
					tables.nextKeys, tables.nextEntries, tables.nextCapacity, key,
					b4_cuSatCacheMake(B4_SAT_AXIS_FACE_A, faceA, 0, FLT_MAX,
									  qtRotate(ornA, faces[convexShapes[shapeIndexA].m_faceOffset + faceA].m_plane),
									  ornA, ornB, swapped, false, shapeIndexA, shapeIndexB),
					satCache.overflow);
		}
		else
		{
			bool sepB = findSeparatingAxis(&convexShapes[shapeIndexB], &convexShapes[shapeIndexA], posB, ornB, posA,
										   ornA, DeltaC2, vertices, uniqueEdges, faces, indices, &sepNormal, &dmin, spec.convex,
										   &faceB);

			if (sepB)
			{
				dmins[i] = dmin;
				separatingNormals[i] = sepNormal;
				const bool sepByFace = markSeparatedForGjk && spec.convex > 0.f && dmin < 0.f;
				//	Under GJK_SAT, a face normal already strictly separates the pair (dmin < 0): mark 2 so edge-edge
				//	SAT is skipped and GJK resolves exact Euclidean distance & supporting-face manifold.
				hasSeparatingAxis[i] = sepByFace ? 2 : 1;
				if (cacheOn)
				{
					const b4_cuSatCacheEntry entry = b4_cuSatCacheMake(
						faceB >= 0 ? B4_SAT_AXIS_FACE_B : B4_SAT_AXIS_FACE_A, faceA, faceB >= 0 ? faceB : 0, -dmin,
						sepNormal, ornA, ornB, swapped, false, shapeIndexA, shapeIndexB);
					if (sepByFace)
						b4_cuSatCacheInsert(tables.nextKeys, tables.nextEntries, tables.nextCapacity, key, entry,
											satCache.overflow);
					else
						satPending[i] = entry;
				}
			}
			else
			{
				//	A face of B separates them, as hullHullPair (the CPU's) has it. (This was left at 4, so the edge
				//	kernel measured the pair from no depth at all and could find it overlapping along an edge axis.)
				hasSeparatingAxis[i] = 0;
				if (cacheOn && faceB >= 0)
					b4_cuSatCacheInsert(
						tables.nextKeys, tables.nextEntries, tables.nextCapacity, key,
						b4_cuSatCacheMake(B4_SAT_AXIS_FACE_B, 0, faceB, FLT_MAX,
										  qtRotate(ornB, faces[convexShapes[shapeIndexB].m_faceOffset + faceB].m_plane),
										  ornA, ornB, swapped, false, shapeIndexA, shapeIndexB),
						satCache.overflow);
			}
		}
	}
}

__global__ void findSeparatingAxisEdgeEdgeKernelImpl(const b4_cuInt4* pairs, const BodyData* rigidBodies,
													 const btCollidableGpu* collidables,
													 const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
													 const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
													 const int* indices, btAabbCL* aabbs, b4_cuFloat4* separatingNormals,
													 int* hasSeparatingAxis, float* dmins, int numPairs,
													 const int* gNumPairs, b4_cuSpeculative spec, b4_cuSatCache satCache,
													 const int* satState, const b4_cuSatCacheEntry* satPending,
													 int markSeparatedForGjk)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	//	Launch grids are sized from a reserved capacity so they stay fixed
	//	across steps (a CUDA graph bakes them in); the real count comes from
	//	device memory. See b4_CudaGraphRegionCUDA.
	if (gNumPairs)
		numPairs = *gNumPairs;

	int i = get_global_id(0);

	if (i < numPairs)
	{
		//	(a pair whose cached axis was taken is done: satState, sat_cache.h; flag 3 is a GJK separated contact)
		if (hasSeparatingAxis[i] == 1 && !(satState && (satState[i] == 1 || satState[i] == 2)))
		{
			int bodyIndexA = pairs[i].x;
			int bodyIndexB = pairs[i].y;
			B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

			int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
			int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

			int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
			int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

			int numFacesA = convexShapes[shapeIndexA].m_numFaces;

			float dmin = dmins[i];

			b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
			posA.w = 0.f;
			b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
			posB.w = 0.f;
			b4_cuFloat4 c0local = convexShapes[shapeIndexA].m_localCenter;
			b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
			b4_cuFloat4 c0 = transform(&c0local, &posA, &ornA);
			b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
			b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
			b4_cuFloat4 c1 = transform(&c1local, &posB, &ornB);
			const b4_cuFloat4 DeltaC2 = c0 - c1;
			b4_cuFloat4 sepNormal = separatingNormals[i];

			//	(every edge pair: the Gauss-map test when both hulls have edge records, else each pair of unique edge
			//	directions - there is no cap and no fixed-direction fallback any more)
			const float faceDmin = dmin;
			int edgePair[2] = {-1, -1};
			float edgeSeparation = FLT_MAX;
			const bool sepEE = findSeparatingAxisEdgeEdge(&convexShapes[shapeIndexA], &convexShapes[shapeIndexB], posA,
														  ornA, posB, ornB, DeltaC2, vertices, uniqueEdges, faces,
														  indices, &sepNormal, &dmin, spec.convex, edgePair,
														  &edgeSeparation);
			if (!sepEE)
			{
				hasSeparatingAxis[i] = 0;
			}
			else
			{
				hasSeparatingAxis[i] = (markSeparatedForGjk && spec.convex > 0.f && dmin < 0.f) ? 2 : 1;
				separatingNormals[i] = sepNormal;
			}
			//	The pair's entry (sat_cache.h): the edge pair that separates them or overlaps least, else the face
			//	kernel's. (Edge directions without Gauss-map records give the axis alone; when one of them separates
			//	the hulls it is not known, and the pair keeps no entry.)
			if (satCache.capacity > 0)
			{
				bool swapped;
				const unsigned long long key = b4_cuSatCacheKey(bodyIndexA, bodyIndexB, &swapped);
				const b4_cuSatCacheTables tables = b4_cuSatCacheResolve(satCache);
				const bool edgeTook = !sepEE || dmin < faceDmin;
				if (edgeTook && edgePair[0] >= 0)
					b4_cuSatCacheInsert(tables.nextKeys, tables.nextEntries, tables.nextCapacity, key,
										b4_cuSatCacheMake(B4_SAT_AXIS_EDGES, edgePair[0], edgePair[1],
														  sepEE ? -dmin : edgeSeparation, sepNormal, ornA, ornB,
														  swapped, false, shapeIndexA, shapeIndexB),
										satCache.overflow);
				else if (edgeTook && sepEE)
					b4_cuSatCacheInsert(tables.nextKeys, tables.nextEntries, tables.nextCapacity, key,
										b4_cuSatCacheMake(B4_SAT_AXIS_NORMAL, 0, 0, -dmin, sepNormal, ornA, ornB,
														  swapped, false, shapeIndexA, shapeIndexB),
										satCache.overflow);
				else if (!edgeTook)
					b4_cuSatCacheInsert(tables.nextKeys, tables.nextEntries, tables.nextCapacity, key, satPending[i],
										satCache.overflow);
			}
		}  //if (hasSeparatingAxis[i])
	}      //(i<numPairs)
}

__device__ int findClippingFaces(const b4_cuFloat4 separatingNormal, const ConvexPolyhedronCL* hullA,
								 const ConvexPolyhedronCL* hullB, const b4_cuFloat4 posA, const Quaternion ornA,
								 const b4_cuFloat4 posB, const Quaternion ornB, b4_cuFloat4* worldVertsA1,
								 b4_cuFloat4* worldNormalsA1, b4_cuFloat4* worldVertsB1, int capacityWorldVerts,
								 const float minDist, float maxDist, const b4_cuFloat4* verticesA,
								 const btGpuFace* facesA, const int* indicesA, const b4_cuFloat4* verticesB,
								 const btGpuFace* facesB, const int* indicesB, b4_cuInt4* clippingFaces, int pairIndex,
								 int edgeFlags)
{
	int numContactsOut = 0;

	//	Incident face of B: the one most aligned with the axis (which points from B to A).
	int closestFaceB = 0;
	float dmax = -FLT_MAX;
	b4_cuFloat4 normalB = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	for (int face = 0; face < hullB->m_numFaces; face++)
	{
		const b4_cuFloat4 Normal = b4_cuMakeFloat4(facesB[hullB->m_faceOffset + face].m_plane.x,
											 facesB[hullB->m_faceOffset + face].m_plane.y,
											 facesB[hullB->m_faceOffset + face].m_plane.z, 0.f);
		const b4_cuFloat4 WorldNormal = qtRotate(ornB, Normal);
		float d = dot3F4(WorldNormal, separatingNormal);
		if (d > dmax)
		{
			dmax = d;
			closestFaceB = face;
			normalB = WorldNormal;
		}
	}

	//	Reference face of A, the triangle: the one most opposed to the axis.
	int closestFaceA = 0;
	b4_cuFloat4 normalA = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	{
		float dmin = FLT_MAX;
		for (int face = 0; face < hullA->m_numFaces; face++)
		{
			const b4_cuFloat4 Normal = b4_cuMakeFloat4(facesA[hullA->m_faceOffset + face].m_plane.x,
												 facesA[hullA->m_faceOffset + face].m_plane.y,
												 facesA[hullA->m_faceOffset + face].m_plane.z, 0.f);
			const b4_cuFloat4 faceANormalWS = qtRotate(ornA, Normal);

			float d = dot3F4(faceANormalWS, separatingNormal);
			if (d < dmin)
			{
				dmin = d;
				closestFaceA = face;
				normalA = faceANormalWS;
			}
		}
	}

	const btGpuFace polyB = facesB[hullB->m_faceOffset + closestFaceB];
	const btGpuFace polyA = facesA[hullA->m_faceOffset + closestFaceA];
	//	Edge contacts need the mesh's edges identified (b4_MeshEdgeFlags.h): without them an internal
	//	edge's contact cannot be told from a ghost of the neighbouring triangle, and the original
	//	clipping below, which drops most edge contacts, is the better choice.
	if (polyA.m_numIndices >= 3 || !(edgeFlags & B4_MESH_EDGES_IDENTIFIED))
	{
		//	The triangle's front or back face is the reference, B's face is clipped against it.
		worldNormalsA1[pairIndex] = normalA;
		const int numVerticesA = min(polyA.m_numIndices, capacityWorldVerts);
		for (int e0 = 0; e0 < numVerticesA; e0++)
		{
			const b4_cuFloat4 a = verticesA[hullA->m_vertexOffset + indicesA[polyA.m_indexOffset + e0]];
			worldVertsA1[pairIndex * capacityWorldVerts + e0] = transform(&a, &posA, &ornA);
		}
		const int numVerticesB = min(polyB.m_numIndices, capacityWorldVerts);
		for (int e0 = 0; e0 < numVerticesB; e0++)
		{
			const b4_cuFloat4 b = verticesB[hullB->m_vertexOffset + indicesB[polyB.m_indexOffset + e0]];
			worldVertsB1[pairIndex * capacityWorldVerts + e0] = transform(&b, &posB, &ornB);
		}
		clippingFaces[pairIndex] = b4_cuMakeInt4(closestFaceA, closestFaceB, numVerticesA, numVerticesB);
	}
	else
	{
		//	The axis is closer to one of the triangle's edge planes than to its faces: an edge
		//	contact (the edges are identified, so it is a real one - findConcaveSeparatingAxisKernel
		//	has replaced the axes across flat edges). An edge plane (2 indices) cannot be the reference - its two side planes are one
		//	plane facing both ways, so B's face clipped between them keeps nothing or a sliver, by
		//	rounding alone, and a deep contact vanishes. Instead B's face is
		//	the reference instead and the triangle (its front face) is clipped against it; the depth
		//	is then measured along B's face normal, and clipFacesAndFindContactsKernel moves the
		//	clipped points onto that face.
		worldNormalsA1[pairIndex] = normalB;
		const int numVerticesB = min(polyB.m_numIndices, capacityWorldVerts);
		for (int e0 = 0; e0 < numVerticesB; e0++)
		{
			const b4_cuFloat4 b = verticesB[hullB->m_vertexOffset + indicesB[polyB.m_indexOffset + e0]];
			worldVertsA1[pairIndex * capacityWorldVerts + e0] = transform(&b, &posB, &ornB);
		}
		const btGpuFace front = facesA[hullA->m_faceOffset];
		const int numVerticesA = min(front.m_numIndices, capacityWorldVerts);
		for (int e0 = 0; e0 < numVerticesA; e0++)
		{
			const b4_cuFloat4 a = verticesA[hullA->m_vertexOffset + indicesA[front.m_indexOffset + e0]];
			worldVertsB1[pairIndex * capacityWorldVerts + e0] = transform(&a, &posA, &ornA);
		}
		clippingFaces[pairIndex] =
			b4_cuMakeInt4(closestFaceB | B4_CLIP_HULL_REFERENCE, closestFaceA, numVerticesB, numVerticesA);
	}

	return numContactsOut;
}

// work-in-progress
__global__ void findConcaveSeparatingAxisKernelImpl(b4_cuInt4* concavePairs, const BodyData* rigidBodies,
													const btCollidableGpu* collidables,
													const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
													const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
													const int* indices, const btGpuChildShape* gpuChildShapes,
													btAabbCL* aabbs, b4_cuFloat4* concaveSeparatingNormalsOut,
													int* concaveHasSeparatingNormals, b4_cuInt4* clippingFacesOut,
													b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU,
													b4_cuFloat4* worldVertsB1GPU, int vertexFaceCapacity,
													int numConcavePairs, const int* gCount, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int i = get_global_id(0);
	if (i >= (gCount ? min(*gCount, numConcavePairs) : numConcavePairs))
		return;

	concaveHasSeparatingNormals[i] = 0;

	int pairIdx = i;

	int bodyIndexA = concavePairs[i].x;
	int bodyIndexB = concavePairs[i].y;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

	int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
	int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

	int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
	int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

	if (collidables[collidableIndexB].m_shapeType != B4_CU_SHAPE_CONVEX_HULL &&
		collidables[collidableIndexB].m_shapeType != B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
	{
		concavePairs[pairIdx].w = -1;
		return;
	}

	//	A sphere or capsule child of a compound has no polyhedron (a sphere's shapeIndex is 0, which would read as
	//	whatever hull is registered first; a capsule's holds its half height), so it is not tested here: the pair
	//	keeps its triangle in z and its child in w for findConcaveSphereContactsKernel, which runs next.
	//	concaveHasSeparatingNormals is 0, so the clipping and reduction stages skip it.
	if (collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
	{
		const int child = concavePairs[pairIdx].w;
		const int childType = child >= 0 ? collidables[gpuChildShapes[child].m_shapeIndex].m_shapeType : -1;
		if (childType == B4_NP_SHAPE_SPHERE || childType == B4_NP_SHAPE_CAPSULE)
			return;
	}

	int numFacesA = convexShapes[shapeIndexA].m_numFaces;
	int numActualConcaveConvexTests = 0;

	int f = concavePairs[i].z;

	bool overlap = false;

	ConvexPolyhedronCL convexPolyhedronA;

	//add 3 vertices of the triangle
	convexPolyhedronA.m_numVertices = 3;
	convexPolyhedronA.m_vertexOffset = 0;
	b4_cuFloat4 localCenter = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);

	btGpuFace face = faces[convexShapes[shapeIndexA].m_faceOffset + f];
	b4_cuFloat4 triMinAabb, triMaxAabb;
	btAabbCL triAabb;
	triAabb.m_min = b4_cuMakeFloat4(1e30f, 1e30f, 1e30f, 0.f);
	triAabb.m_max = b4_cuMakeFloat4(-1e30f, -1e30f, -1e30f, 0.f);

	//	The triangle's box in the world, as body B's is: the mesh's body need not be at the origin. (It was the box of
	//	the triangle in the mesh's frame, so a mesh body anywhere else - several bodies of one mesh shape on a grid -
	//	only had contacts where its frame's box happened to overlap the world's.)
	b4_cuFloat4 meshPos = rigidBodies[bodyIndexA].m_pos;
	meshPos.w = 0.f;
	const b4_cuFloat4 meshOrn = rigidBodies[bodyIndexA].m_quat;
	b4_cuFloat4 verticesA[3];
	b4_cuFloat4 triWorld[3];
	for (int j = 0; j < 3; j++)
	{
		int index = indices[face.m_indexOffset + j];
		b4_cuFloat4 vert = vertices[convexShapes[shapeIndexA].m_vertexOffset + index];
		verticesA[j] = vert;
		localCenter += vert;

		const b4_cuFloat4 vertWorld = transform(&vert, &meshPos, &meshOrn);
		triWorld[j] = vertWorld;
		triAabb.m_min = min(triAabb.m_min, vertWorld);
		triAabb.m_max = max(triAabb.m_max, vertWorld);
	}

	overlap = true;
	overlap = (triAabb.m_min.x > aabbs[bodyIndexB].m_max.x || triAabb.m_max.x < aabbs[bodyIndexB].m_min.x) ? false
																										  : overlap;
	overlap = (triAabb.m_min.z > aabbs[bodyIndexB].m_max.z || triAabb.m_max.z < aabbs[bodyIndexB].m_min.z) ? false
																										  : overlap;
	overlap = (triAabb.m_min.y > aabbs[bodyIndexB].m_max.y || triAabb.m_max.y < aabbs[bodyIndexB].m_min.y) ? false
																										  : overlap;

	if (overlap)
	{
		b4_cuFloat4 posA = meshPos;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
		posB.w = 0.f;

		b4_cuFloat4 ornA = meshOrn;
		b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;

		///////////////////
		///compound shape support

		if (collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
		{
			int compoundChild = concavePairs[pairIdx].w;
			int childShapeIndexB = compoundChild;
			int childColIndexB = gpuChildShapes[childShapeIndexB].m_shapeIndex;
			b4_cuFloat4 childPosB = gpuChildShapes[childShapeIndexB].m_childPosition;
			b4_cuFloat4 childOrnB = gpuChildShapes[childShapeIndexB].m_childOrientation;
			b4_cuFloat4 newPosB = transform(&childPosB, &posB, &ornB);
			b4_cuFloat4 newOrnB = qtMul(ornB, childOrnB);
			posB = newPosB;
			ornB = newOrnB;
			shapeIndexB = collidables[childColIndexB].m_shapeIndex;
		}
		//////////////////

		const ConvexPolyhedronCL& hullB = convexShapes[shapeIndexB];
		const b4_cuFloat4* vertsB = vertices + hullB.m_vertexOffset;
		const int numVertsB = hullB.m_numVertices;
		const float margin = spec.convex;

		// Transform the 3 triangle vertices and triangle normal into Hull B's local space ONCE.
		// All SAT projections then run directly against Hull B's local vertices/faces/edges with zero qtInvRotate.
		const b4_cuFloat4 normal = b4_cuMakeFloat4(face.m_plane.x, face.m_plane.y, face.m_plane.z, 0.f);
		const b4_cuFloat4 normalWS = qtRotate(ornA, normal);
		const b4_cuFloat4 triB0 = qtInvRotate(ornB, triWorld[0] - posB);
		const b4_cuFloat4 triB1 = qtInvRotate(ornB, triWorld[1] - posB);
		const b4_cuFloat4 triB2 = qtInvRotate(ornB, triWorld[2] - posB);
		const b4_cuFloat4 triNB = qtInvRotate(ornB, normalWS);
		const b4_cuFloat4 deltaC2B = (triB0 + triB1 + triB2) * (1.f / 3.f) - hullB.m_localCenter;
		//	A one-sided mesh (b4_cuSpeculative::oneSidedMeshes): no contact with the hull's centre behind the face.
		if (spec.oneSidedMeshes && dot3F4(hullB.m_localCenter - triB0, triNB) < -B4_CU_ONE_SIDED_SLOP)
			return;

		auto projectHullB = [&](const b4_cuFloat4& axis, float& minB, float& maxB) {
			float mn = FLT_MAX;
			float mx = -FLT_MAX;
			for (int v = 0; v < numVertsB; ++v)
			{
				const float dp = dot3F4(vertsB[v], axis);
				if (dp < mn) mn = dp;
				if (dp > mx) mx = dp;
			}
			minB = mn;
			maxB = mx;
		};

		auto testAxisLocalB = [&](const b4_cuFloat4& axis, float& depth) -> bool {
			const float t0 = dot3F4(triB0, axis);
			const float t1 = dot3F4(triB1, axis);
			const float t2 = dot3F4(triB2, axis);
			const float minA = fminf(t0, fminf(t1, t2));
			const float maxA = fmaxf(t0, fmaxf(t1, t2));
			float minB, maxB;
			projectHullB(axis, minB, maxB);
			if (B4_CU_PROJECTIONS_APART(minA, maxA, minB, maxB, margin))
				return false;
			const float d0 = maxA - minB;
			const float d1 = maxB - minA;
			depth = d0 < d1 ? d0 : d1;
			return true;
		};

		float dmin = FLT_MAX;
		b4_cuFloat4 sepLocalB = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		int hasSeparatingAxis = 1;

		// 1. Triangle face normal first (1 dot for triangle, immediate early-reject for ~65-75% of BVH hits).
		{
			b4_cuFloat4 n = dot3F4(deltaC2B, triNB) < 0.f ? -triNB : triNB;
			const float t0 = dot3F4(triB0, n);
			float minB, maxB;
			projectHullB(n, minB, maxB);
			if (B4_CU_PROJECTIONS_APART(t0, t0, minB, maxB, margin))
			{
				hasSeparatingAxis = 0;
			}
			else
			{
				const float d0 = t0 - minB;
				const float d1 = maxB - t0;
				dmin = d0 < d1 ? d0 : d1;
				sepLocalB = n;
			}
		}

		// 2. Triangle edge-plane normals (in local B space).
		b4_cuFloat4 edgeB[3];
		if (hasSeparatingAxis)
		{
			edgeB[0] = triB1 - triB0;
			edgeB[1] = triB2 - triB1;
			edgeB[2] = triB0 - triB2;
			for (int j = 0; j < 3; ++j)
			{
				b4_cuFloat4 en = normalize3(cross3(triNB, -edgeB[(j + 2) % 3]));
				if (dot3F4(deltaC2B, en) < 0.f)
					en = -en;
				float d;
				if (!testAxisLocalB(en, d))
				{
					hasSeparatingAxis = 0;
					break;
				}
				if (d < dmin)
				{
					dmin = d;
					sepLocalB = en;
				}
			}
		}

		// 3. Hull B face normals (already in local B space; skip exact opposite parallel faces).
		if (hasSeparatingAxis)
		{
			const int numFacesB = hullB.m_numFaces;
			const btGpuFace* facesB = faces + hullB.m_faceOffset;
			for (int j = 0; j < numFacesB; ++j)
			{
				const b4_cuFloat4 fn = b4_cuMakeFloat4(facesB[j].m_plane.x, facesB[j].m_plane.y, facesB[j].m_plane.z, 0.f);
				bool dup = false;
				for (int prev = 0; prev < j && prev < 16; ++prev)
				{
					const b4_cuFloat4& p = facesB[prev].m_plane;
					if (p.x == -fn.x && p.y == -fn.y && p.z == -fn.z)
					{
						dup = true;
						break;
					}
				}
				if (dup)
					continue;
				b4_cuFloat4 n = dot3F4(deltaC2B, fn) < 0.f ? -fn : fn;
				float d;
				if (!testAxisLocalB(n, d))
				{
					hasSeparatingAxis = 0;
					break;
				}
				if (d < dmin)
				{
					dmin = d;
					sepLocalB = n;
				}
			}
		}

		// 4. Edge-edge cross products (both triangle edges and Hull B unique edges are in local B space).
		if (hasSeparatingAxis)
		{
			const int numEdgesB = hullB.m_numUniqueEdges;
			const b4_cuFloat4* edgesB = uniqueEdges + hullB.m_uniqueEdgesOffset;
			for (int e0 = 0; e0 < 3 && hasSeparatingAxis; ++e0)
			{
				const b4_cuFloat4 eb0 = edgeB[e0];
				for (int e1 = 0; e1 < numEdgesB; ++e1)
				{
					b4_cuFloat4 crossAxis = cross3(eb0, edgesB[e1]);
					if (IsAlmostZero(crossAxis))
						continue;
					crossAxis = normalize3(crossAxis);
					if (dot3F4(deltaC2B, crossAxis) < 0.f)
						crossAxis = -crossAxis;
					float d;
					if (!testAxisLocalB(crossAxis, d))
					{
						hasSeparatingAxis = 0;
						break;
					}
					if (d < dmin)
					{
						dmin = d;
						sepLocalB = crossAxis;
					}
				}
			}
		}

		b4_cuFloat4 sepAxis = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		if (hasSeparatingAxis)
		{
			if (dot3F4(-deltaC2B, sepLocalB) > 0.f)
				sepLocalB = -sepLocalB;
			sepAxis = qtRotate(ornB, sepLocalB);
		}

		//	Internal edges (b4_MeshEdgeFlags.h, when the mesh was registered with identifyEdges):
		//	an axis that pushes the hull out of this triangle across flat edges only is a ghost -
		//	across a flat edge the neighbouring triangle continues the surface, and the hull is
		//	merely catching on the seam. Use the triangle's face instead, as a flat mesh would.
		//	Boundary, convex and concave edges keep their edge contacts.
		const int edgeFlags = face.m_edgeFlags;
		if (hasSeparatingAxis && (edgeFlags & (edgeFlags >> 4) & 7))
		{
			const b4_cuFloat4 outwardB = -sepLocalB;  // sepLocalB points from hull B to triangle A
			int crossed = 0, flat = 0;
			for (int k = 0; k < 3; k++)
			{
				const b4_cuFloat4 edgeOut = normalize3(cross3(edgeB[k], triNB));
				if (dot3F4(outwardB, edgeOut) > 1e-3f)
				{
					crossed |= 1 << k;
					if (B4_MESH_EDGE_IS_FLAT(edgeFlags, k))
						flat |= 1 << k;
				}
			}
			if (crossed && crossed == flat)
			{
				b4_cuFloat4 faceAxisB = dot3F4(deltaC2B, triNB) < 0.f ? -triNB : triNB;
				const float t0 = dot3F4(triB0, faceAxisB);
				float minB, maxB;
				projectHullB(faceAxisB, minB, maxB);
				if (B4_CU_PROJECTIONS_APART(t0, t0, minB, maxB, margin))
				{
					hasSeparatingAxis = 0;
				}
				else
				{
					const float d0 = t0 - minB;
					const float d1 = maxB - t0;
					const float depth = d0 < d1 ? d0 : d1;
					if (depth <= dmin + B4_FLAT_EDGE_FACE_DEPTH_SLACK)
					{
						sepAxis = qtRotate(ornB, faceAxisB);
						dmin = depth;
					}
				}
			}
		}

		if (hasSeparatingAxis)
		{
			// Only construct the 5-face triangle descriptor when a contact actually exists.
			convexPolyhedronA.m_numUniqueEdges = 3;
			convexPolyhedronA.m_uniqueEdgesOffset = 0;
			convexPolyhedronA.m_faceOffset = 0;
			convexPolyhedronA.m_numFaces = TRIANGLE_NUM_CONVEX_FACES;
			convexPolyhedronA.m_localCenter = localCenter * (1.f / 3.f);

			btGpuFace facesA[TRIANGLE_NUM_CONVEX_FACES];
			int indicesA[3 + 3 + 2 + 2 + 2];
			int curUsedIndices = 0;
			int fidx = 0;

			// front side of triangle
			{
				facesA[fidx].m_indexOffset = curUsedIndices;
				indicesA[0] = 0;
				indicesA[1] = 1;
				indicesA[2] = 2;
				curUsedIndices += 3;
				facesA[fidx].m_plane = b4_cuMakeFloat4(normal.x, normal.y, normal.z, face.m_plane.w);
				facesA[fidx].m_numIndices = 3;
				fidx++;
			}
			// back side of triangle
			{
				facesA[fidx].m_indexOffset = curUsedIndices;
				indicesA[3] = 2;
				indicesA[4] = 1;
				indicesA[5] = 0;
				curUsedIndices += 3;
				facesA[fidx].m_plane = b4_cuMakeFloat4(-normal.x, -normal.y, -normal.z, dot(normal, verticesA[0]));
				facesA[fidx].m_numIndices = 3;
				fidx++;
			}
			// 3 edge planes
			{
				int prevVertex = 2;
				for (int j = 0; j < 3; j++)
				{
					b4_cuFloat4 v0 = verticesA[j];
					b4_cuFloat4 v1 = verticesA[prevVertex];
					b4_cuFloat4 edgeNormal = normalize(cross(normal, v1 - v0));
					facesA[fidx].m_numIndices = 2;
					facesA[fidx].m_indexOffset = curUsedIndices;
					indicesA[curUsedIndices++] = j;
					indicesA[curUsedIndices++] = prevVertex;
					facesA[fidx].m_plane = b4_cuMakeFloat4(edgeNormal.x, edgeNormal.y, edgeNormal.z, -dot(edgeNormal, v0));
					fidx++;
					prevVertex = j;
				}
			}

			sepAxis.w = dmin;
			concaveSeparatingNormalsOut[pairIdx] = sepAxis;
			concaveHasSeparatingNormals[i] = 1;

			float minDist = -1e30f;
			float maxDist = 0.02f;

			findClippingFaces(sepAxis, &convexPolyhedronA, &convexShapes[shapeIndexB], posA, ornA, posB, ornB,
							  worldVertsA1GPU, worldNormalsAGPU, worldVertsB1GPU, vertexFaceCapacity, minDist,
							  maxDist, verticesA, facesA, indicesA, vertices, faces, indices, clippingFacesOut,
							  pairIdx, face.m_edgeFlags);
		}
		else
		{
			//mark this pair as in-active
			concavePairs[pairIdx].w = -1;
		}
	}
	else
	{
		//mark this pair as in-active
		concavePairs[pairIdx].w = -1;
	}

	//	From here z is newContactReductionKernel's existing-contact index (negative: append a new one). It
	//	becomes -2 - the triangle, which still appends, so the contact can record its triangle: the PGS manifold model's
	//	warm-start cache and contact recycling key a manifold by its bodies and child indices, and a body on a
	//	mesh has one manifold per triangle it touches.
	concavePairs[pairIdx].z = -2 - f;
}

}  // namespace

void processCompoundPairsKernel(int blocks, int blockSize, const b4_cuInt4* gpuCompoundPairs,
								const BodyData* rigidBodies, const btCollidableGpu* collidables,
								const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
								const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
								btAabbCL* aabbs, const btGpuChildShape* gpuChildShapes,
								b4_cuFloat4* gpuCompoundSepNormalsOut, int* gpuHasCompoundSepNormalsOut,
								int numCompoundPairs, cudaStream_t stream, const int* gCount, b4_cuSpeculative spec,
								int onlyMarked)
{
	//	a warp per pair (B4_COMPOUND_SAT_WARP=0: a thread per pair, as the OpenCL original)
#ifdef B4_CPU
	//	(the CPU engine: a thread per pair by default, B4_COMPOUND_SAT_WARP=1: a warp)
	static const bool warpPerPair = getenv("B4_COMPOUND_SAT_WARP") && atoi(getenv("B4_COMPOUND_SAT_WARP")) != 0;
#else
	static const bool warpPerPair = !getenv("B4_COMPOUND_SAT_WARP") || atoi(getenv("B4_COMPOUND_SAT_WARP")) != 0;
#endif
	if (warpPerPair)
	{
		long long threads = std::min<long long>((long long)blocks * blockSize * 32, 1ll << 22);
#ifdef B4_CPU
		//	(the CPU engine: a warp for each pair there is - the count is host memory - not for the capacity)
		threads = std::min<long long>(threads, 32ll * (gCount ? std::min(*gCount, numCompoundPairs) : numCompoundPairs));
		if (threads <= 0)
			return;
#endif
		B4_LAUNCH_COOP(processCompoundPairsWarpKernelImpl, (int)((threads + 127) / 128), 128, 0, stream)(
			gpuCompoundPairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs,
			gpuChildShapes, gpuCompoundSepNormalsOut, gpuHasCompoundSepNormalsOut, numCompoundPairs, gCount, spec,
			onlyMarked);
		return;
	}
#ifdef B4_CPU
	blocks = mmpCpuBlocksFor(blocks, blockSize, gCount, numCompoundPairs);  // (cpu/b4_CpuLaunchClamp.h)
	if (blocks <= 0)
		return;
	B4_CPU_THREAD_LIMIT(mmpCpuItems(gCount, numCompoundPairs));
#endif
	B4_LAUNCH(processCompoundPairsKernelImpl, blocks, blockSize, 0, stream)(
		gpuCompoundPairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs,
		gpuChildShapes, gpuCompoundSepNormalsOut, gpuHasCompoundSepNormalsOut, numCompoundPairs, gCount, spec,
		onlyMarked);
}

void findCompoundPairsKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const BodyData* rigidBodies,
							 const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
							 const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
							 const int* indices, b4_cuAabb_t* aabbLocalSpace, const btGpuChildShape* gpuChildShapes,
							 b4_cuInt4* gpuCompoundPairsOut, int* numCompoundPairsOut, const b4_cuBvhSubtreeInfo* subtrees,
							 const b4_cuQuantizedBvhNode* quantizedNodes, const b4_cuBvhInfo* bvhInfos, int numPairs,
							 int maxNumCompoundPairsCapacity, cudaStream_t stream, const int* gNumPairs, int midphase,
							 b4_cuSpeculative spec)
{
#ifdef B4_CPU
	blocks = mmpCpuBlocksFor(blocks, blockSize, gNumPairs, numPairs);  // (cpu/b4_CpuLaunchClamp.h)
	if (blocks <= 0)
		return;
	B4_CPU_THREAD_LIMIT(mmpCpuItems(gNumPairs, numPairs));
#endif
	//	(a launch of each instantiation rather than of a variable holding one: the kernel switch, cpu/KERNEL_SWITCH.md,
	//	finds a launch's CPU variant by the kernel it names)
	const auto launch = [&](auto legacy) {
		B4_LAUNCH(findCompoundPairsKernelImpl<decltype(legacy)::value>, blocks, blockSize, 0, stream)(
			pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbLocalSpace,
			gpuChildShapes, gpuCompoundPairsOut, numCompoundPairsOut, subtrees, quantizedNodes, bvhInfos, numPairs,
			maxNumCompoundPairsCapacity, gNumPairs, midphase, spec);
	};
	if (midphase == B4_COMPOUND_MIDPHASE_LEGACY)
		launch(std::true_type());
	else
		launch(std::false_type());
}

void findSeparatingAxisKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const BodyData* rigidBodies,
							  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
							  const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
							  const int* indices, btAabbCL* aabbs, b4_cuFloat4* separatingNormals,
							  int* hasSeparatingAxis, int numPairs, cudaStream_t stream, b4_cuSpeculative spec)
{
	B4_LAUNCH(findSeparatingAxisKernelImpl, blocks, blockSize, 0, stream)(pairs, rigidBodies, collidables, convexShapes,
																   vertices, uniqueEdges, faces, indices, aabbs,
																   separatingNormals, hasSeparatingAxis, numPairs, spec);
}

void satCacheBeginStepKernel(unsigned long long* keys, int capacity, int* parity, cudaStream_t stream)
{
	const int blockSize = 256;
	const int blocks = std::max(1, std::min((capacity + blockSize - 1) / blockSize, 1024));
	B4_LAUNCH(satCacheClearKernelImpl, blocks, blockSize, 0, stream)(keys, capacity, parity);
	B4_LAUNCH(satCacheFlipKernelImpl, 1, 1, 0, stream)(parity);
}

void satCacheDropUntouchedKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const int* satState,
								 const int* hasSeparatingAxis, const b4_cuInt4* clippingFaces, int numPairs,
								 const int* gNumPairs, const b4_cuSatCache& satCache, cudaStream_t stream)
{
	B4_LAUNCH(satCacheDropUntouchedKernelImpl, blocks, blockSize, 0, stream)(
		pairs, satState, hasSeparatingAxis, clippingFaces, numPairs, gNumPairs, satCache);
}

void findSeparatingAxisVertexFaceKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const BodyData* rigidBodies,
										const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
										const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
										const btGpuFace* faces, const int* indices, btAabbCL* aabbs,
										b4_cuFloat4* separatingNormals, int* hasSeparatingAxis, float* dmins,
										int numPairs, cudaStream_t stream, const int* gNumPairs, b4_cuSpeculative spec,
										const b4_cuSatCache& satCache, int* satState, b4_cuSatCacheEntry* satPending,
										const int* supportIndex, int numSupportIndices, int gjkAllHulls,
										int markSeparatedForGjk)
{
	B4_LAUNCH(findSeparatingAxisVertexFaceKernelImpl, blocks, blockSize, 0, stream)(
		pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs,
		separatingNormals, hasSeparatingAxis, dmins, numPairs, gNumPairs, spec, satCache, satState, satPending,
		supportIndex, numSupportIndices, gjkAllHulls, markSeparatedForGjk);
}

void findSeparatingAxisEdgeEdgeKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const BodyData* rigidBodies,
									  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
									  const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
									  const int* indices, btAabbCL* aabbs, b4_cuFloat4* separatingNormals,
									  int* hasSeparatingAxis, float* dmins, int numPairs, cudaStream_t stream,
									  const int* gNumPairs, b4_cuSpeculative spec, const b4_cuSatCache& satCache,
									  const int* satState, const b4_cuSatCacheEntry* satPending,
									  int markSeparatedForGjk)
{
	B4_LAUNCH(findSeparatingAxisEdgeEdgeKernelImpl, blocks, blockSize, 0, stream)(
		pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs,
		separatingNormals, hasSeparatingAxis, dmins, numPairs, gNumPairs, spec, satCache, satState, satPending,
		markSeparatedForGjk);
}

void findConcaveSeparatingAxisKernel(int blocks, int blockSize, b4_cuInt4* concavePairs, const BodyData* rigidBodies,
									 const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
									 const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
									 const int* indices, const btGpuChildShape* gpuChildShapes, btAabbCL* aabbs,
									 b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals,
									 b4_cuInt4* clippingFacesOut, b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU,
									 b4_cuFloat4* worldVertsB1GPU, int vertexFaceCapacity, int numConcavePairs,
									 cudaStream_t stream, const int* gCount, b4_cuSpeculative spec)
{
	B4_LAUNCH(findConcaveSeparatingAxisKernelImpl, blocks, blockSize, 0, stream)(
		concavePairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, gpuChildShapes,
		aabbs, concaveSeparatingNormalsOut, concaveHasSeparatingNormals, clippingFacesOut, worldVertsA1GPU,
		worldNormalsAGPU, worldVertsB1GPU, vertexFaceCapacity, numConcavePairs, gCount, spec);
}

}  // namespace b4_cuda
