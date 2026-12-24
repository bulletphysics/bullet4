// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/satConcave.cl
Written by Erwin Coumans.

The SAT helpers here are the same ones sat.cl declares; they live in the
anonymous namespace of each translation unit in the original too.
*/
#include "sat_concave_cuda.h"
#include "bullet4/shared/collidable.h"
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

__device__ int findClippingFaces(const b4_cuFloat4 separatingNormal, const ConvexPolyhedronCL* hullA,
								 const ConvexPolyhedronCL* hullB, const b4_cuFloat4 posA, const Quaternion ornA,
								 const b4_cuFloat4 posB, const Quaternion ornB, b4_cuFloat4* worldVertsA1,
								 b4_cuFloat4* worldNormalsA1, b4_cuFloat4* worldVertsB1, int capacityWorldVerts,
								 const float minDist, float maxDist, const b4_cuFloat4* verticesA,
								 const btGpuFace* facesA, const int* indicesA, const b4_cuFloat4* verticesB,
								 const btGpuFace* facesB, const int* indicesB, b4_cuInt4* clippingFaces, int pairIndex)
{
	int numContactsOut = 0;
	int numWorldVertsB1 = 0;

	int closestFaceB = 0;
	float dmax = -FLT_MAX;

	{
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
			}
		}
	}

	{
		const btGpuFace polyB = facesB[hullB->m_faceOffset + closestFaceB];
		int numVertices = polyB.m_numIndices;
		if (numVertices > capacityWorldVerts)
			numVertices = capacityWorldVerts;

		for (int e0 = 0; e0 < numVertices; e0++)
		{
			if (e0 < capacityWorldVerts)
			{
				const b4_cuFloat4 b = verticesB[hullB->m_vertexOffset + indicesB[polyB.m_indexOffset + e0]];
				worldVertsB1[pairIndex * capacityWorldVerts + numWorldVertsB1++] = transform(&b, &posB, &ornB);
			}
		}
	}

	int closestFaceA = 0;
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
				worldNormalsA1[pairIndex] = faceANormalWS;
			}
		}
	}

	int numVerticesA = facesA[hullA->m_faceOffset + closestFaceA].m_numIndices;
	if (numVerticesA > capacityWorldVerts)
		numVerticesA = capacityWorldVerts;

	for (int e0 = 0; e0 < numVerticesA; e0++)
	{
		if (e0 < capacityWorldVerts)
		{
			const b4_cuFloat4 a =
				verticesA[hullA->m_vertexOffset +
						  indicesA[facesA[hullA->m_faceOffset + closestFaceA].m_indexOffset + e0]];
			worldVertsA1[pairIndex * capacityWorldVerts + e0] = transform(&a, &posA, &ornA);
		}
	}

	clippingFaces[pairIndex].x = closestFaceA;
	clippingFaces[pairIndex].y = closestFaceB;
	clippingFaces[pairIndex].z = numVerticesA;
	clippingFaces[pairIndex].w = numWorldVertsB1;

	return numContactsOut;
}

__global__ void findConcaveSeparatingAxisVertexFaceKernelImpl(
	b4_cuInt4* concavePairs, const BodyData* rigidBodies, const btCollidableGpu* collidables,
	const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
	const btGpuFace* faces, const int* indices, const btGpuChildShape* gpuChildShapes, btAabbCL* aabbs,
	b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals, b4_cuInt4* clippingFacesOut,
	b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU, float* dmins,
	int vertexFaceCapacity, int numConcavePairs, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int i = get_global_id(0);
	if (i >= numConcavePairs)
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

	b4_cuFloat4 verticesA[3];
	for (int j = 0; j < 3; j++)
	{
		int index = indices[face.m_indexOffset + j];
		b4_cuFloat4 vert = vertices[convexShapes[shapeIndexA].m_vertexOffset + index];
		verticesA[j] = vert;
		localCenter += vert;

		triAabb.m_min = min(triAabb.m_min, vert);
		triAabb.m_max = max(triAabb.m_max, vert);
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
		float dmin = FLT_MAX;
		int hasSeparatingAxis = 5;
		b4_cuFloat4 sepAxis = b4_cuMakeFloat4(1, 2, 3, 4);

		int localCC = 0;
		numActualConcaveConvexTests++;

		//a triangle has 3 unique edges
		convexPolyhedronA.m_numUniqueEdges = 3;
		convexPolyhedronA.m_uniqueEdgesOffset = 0;
		b4_cuFloat4 uniqueEdgesA[3];

		uniqueEdgesA[0] = (verticesA[1] - verticesA[0]);
		uniqueEdgesA[1] = (verticesA[2] - verticesA[1]);
		uniqueEdgesA[2] = (verticesA[0] - verticesA[2]);

		convexPolyhedronA.m_faceOffset = 0;

		b4_cuFloat4 normal = b4_cuMakeFloat4(face.m_plane.x, face.m_plane.y, face.m_plane.z, 0.f);

		btGpuFace facesA[TRIANGLE_NUM_CONVEX_FACES];
		int indicesA[3 + 3 + 2 + 2 + 2];
		int curUsedIndices = 0;
		int fidx = 0;

		//front size of triangle
		{
			facesA[fidx].m_indexOffset = curUsedIndices;
			indicesA[0] = 0;
			indicesA[1] = 1;
			indicesA[2] = 2;
			curUsedIndices += 3;
			float c = face.m_plane.w;
			facesA[fidx].m_plane.x = normal.x;
			facesA[fidx].m_plane.y = normal.y;
			facesA[fidx].m_plane.z = normal.z;
			facesA[fidx].m_plane.w = c;
			facesA[fidx].m_numIndices = 3;
		}
		fidx++;
		//back size of triangle
		{
			facesA[fidx].m_indexOffset = curUsedIndices;
			indicesA[3] = 2;
			indicesA[4] = 1;
			indicesA[5] = 0;
			curUsedIndices += 3;
			float c = dot(normal, verticesA[0]);
			float c1 = -face.m_plane.w;
			facesA[fidx].m_plane.x = -normal.x;
			facesA[fidx].m_plane.y = -normal.y;
			facesA[fidx].m_plane.z = -normal.z;
			facesA[fidx].m_plane.w = c;
			facesA[fidx].m_numIndices = 3;
		}
		fidx++;

		bool addEdgePlanes = true;
		if (addEdgePlanes)
		{
			int numVertices = 3;
			int prevVertex = numVertices - 1;
			for (int j = 0; j < numVertices; j++)
			{
				b4_cuFloat4 v0 = verticesA[j];
				b4_cuFloat4 v1 = verticesA[prevVertex];

				b4_cuFloat4 edgeNormal = normalize(cross(normal, v1 - v0));
				float c = -dot(edgeNormal, v0);

				facesA[fidx].m_numIndices = 2;
				facesA[fidx].m_indexOffset = curUsedIndices;
				indicesA[curUsedIndices++] = j;
				indicesA[curUsedIndices++] = prevVertex;

				facesA[fidx].m_plane.x = edgeNormal.x;
				facesA[fidx].m_plane.y = edgeNormal.y;
				facesA[fidx].m_plane.z = edgeNormal.z;
				facesA[fidx].m_plane.w = c;
				fidx++;
				prevVertex = j;
			}
		}
		convexPolyhedronA.m_numFaces = TRIANGLE_NUM_CONVEX_FACES;
		convexPolyhedronA.m_localCenter = localCenter * (1.f / 3.f);

		b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
		posA.w = 0.f;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
		posB.w = 0.f;

		b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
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

		b4_cuFloat4 c0local = convexPolyhedronA.m_localCenter;
		b4_cuFloat4 c0 = transform(&c0local, &posA, &ornA);
		b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
		b4_cuFloat4 c1 = transform(&c1local, &posB, &ornB);
		const b4_cuFloat4 DeltaC2 = c0 - c1;

		bool sepA = findSeparatingAxisLocalA(&convexPolyhedronA, &convexShapes[shapeIndexB], posA, ornA, posB, ornB,
											 DeltaC2, verticesA, uniqueEdgesA, facesA, indicesA, vertices,
											 uniqueEdges, faces, indices, &sepAxis, &dmin, spec.convex);
		hasSeparatingAxis = 4;
		if (!sepA)
		{
			hasSeparatingAxis = 0;
		}
		else
		{
			bool sepB = findSeparatingAxisLocalB(&convexShapes[shapeIndexB], &convexPolyhedronA, posB, ornB, posA,
												 ornA, DeltaC2, vertices, uniqueEdges, faces, indices, verticesA,
												 uniqueEdgesA, facesA, indicesA, &sepAxis, &dmin, spec.convex);

			if (!sepB)
			{
				hasSeparatingAxis = 0;
			}
			else
			{
				hasSeparatingAxis = 1;
			}
		}

		if (hasSeparatingAxis)
		{
			dmins[i] = dmin;
			concaveSeparatingNormalsOut[pairIdx] = sepAxis;
			concaveHasSeparatingNormals[i] = 1;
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
}

__global__ void findConcaveSeparatingAxisEdgeEdgeKernelImpl(
	b4_cuInt4* concavePairs, const BodyData* rigidBodies, const btCollidableGpu* collidables,
	const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
	const btGpuFace* faces, const int* indices, const btGpuChildShape* gpuChildShapes, btAabbCL* aabbs,
	b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals, b4_cuInt4* clippingFacesOut,
	b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU, float* dmins,
	int vertexFaceCapacity, int numConcavePairs, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int i = get_global_id(0);
	if (i >= numConcavePairs)
		return;

	if (!concaveHasSeparatingNormals[i])
		return;

	int pairIdx = i;

	int bodyIndexA = concavePairs[i].x;
	int bodyIndexB = concavePairs[i].y;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

	int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
	int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

	int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
	int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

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

	b4_cuFloat4 verticesA[3];
	for (int j = 0; j < 3; j++)
	{
		int index = indices[face.m_indexOffset + j];
		b4_cuFloat4 vert = vertices[convexShapes[shapeIndexA].m_vertexOffset + index];
		verticesA[j] = vert;
		localCenter += vert;

		triAabb.m_min = min(triAabb.m_min, vert);
		triAabb.m_max = max(triAabb.m_max, vert);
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
		float dmin = dmins[i];
		int hasSeparatingAxis = 5;
		b4_cuFloat4 sepAxis = b4_cuMakeFloat4(1, 2, 3, 4);
		sepAxis = concaveSeparatingNormalsOut[pairIdx];

		int localCC = 0;
		numActualConcaveConvexTests++;

		//a triangle has 3 unique edges
		convexPolyhedronA.m_numUniqueEdges = 3;
		convexPolyhedronA.m_uniqueEdgesOffset = 0;
		b4_cuFloat4 uniqueEdgesA[3];

		uniqueEdgesA[0] = (verticesA[1] - verticesA[0]);
		uniqueEdgesA[1] = (verticesA[2] - verticesA[1]);
		uniqueEdgesA[2] = (verticesA[0] - verticesA[2]);

		convexPolyhedronA.m_faceOffset = 0;

		b4_cuFloat4 normal = b4_cuMakeFloat4(face.m_plane.x, face.m_plane.y, face.m_plane.z, 0.f);

		btGpuFace facesA[TRIANGLE_NUM_CONVEX_FACES];
		int indicesA[3 + 3 + 2 + 2 + 2];
		int curUsedIndices = 0;
		int fidx = 0;

		//front size of triangle
		{
			facesA[fidx].m_indexOffset = curUsedIndices;
			indicesA[0] = 0;
			indicesA[1] = 1;
			indicesA[2] = 2;
			curUsedIndices += 3;
			float c = face.m_plane.w;
			facesA[fidx].m_plane.x = normal.x;
			facesA[fidx].m_plane.y = normal.y;
			facesA[fidx].m_plane.z = normal.z;
			facesA[fidx].m_plane.w = c;
			facesA[fidx].m_numIndices = 3;
		}
		fidx++;
		//back size of triangle
		{
			facesA[fidx].m_indexOffset = curUsedIndices;
			indicesA[3] = 2;
			indicesA[4] = 1;
			indicesA[5] = 0;
			curUsedIndices += 3;
			float c = dot(normal, verticesA[0]);
			float c1 = -face.m_plane.w;
			facesA[fidx].m_plane.x = -normal.x;
			facesA[fidx].m_plane.y = -normal.y;
			facesA[fidx].m_plane.z = -normal.z;
			facesA[fidx].m_plane.w = c;
			facesA[fidx].m_numIndices = 3;
		}
		fidx++;

		bool addEdgePlanes = true;
		if (addEdgePlanes)
		{
			int numVertices = 3;
			int prevVertex = numVertices - 1;
			for (int j = 0; j < numVertices; j++)
			{
				b4_cuFloat4 v0 = verticesA[j];
				b4_cuFloat4 v1 = verticesA[prevVertex];

				b4_cuFloat4 edgeNormal = normalize(cross(normal, v1 - v0));
				float c = -dot(edgeNormal, v0);

				facesA[fidx].m_numIndices = 2;
				facesA[fidx].m_indexOffset = curUsedIndices;
				indicesA[curUsedIndices++] = j;
				indicesA[curUsedIndices++] = prevVertex;

				facesA[fidx].m_plane.x = edgeNormal.x;
				facesA[fidx].m_plane.y = edgeNormal.y;
				facesA[fidx].m_plane.z = edgeNormal.z;
				facesA[fidx].m_plane.w = c;
				fidx++;
				prevVertex = j;
			}
		}
		convexPolyhedronA.m_numFaces = TRIANGLE_NUM_CONVEX_FACES;
		convexPolyhedronA.m_localCenter = localCenter * (1.f / 3.f);

		b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
		posA.w = 0.f;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
		posB.w = 0.f;

		b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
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

		b4_cuFloat4 c0local = convexPolyhedronA.m_localCenter;
		b4_cuFloat4 c0 = transform(&c0local, &posA, &ornA);
		b4_cuFloat4 c1local = convexShapes[shapeIndexB].m_localCenter;
		b4_cuFloat4 c1 = transform(&c1local, &posB, &ornB);
		const b4_cuFloat4 DeltaC2 = c0 - c1;

		{
			bool sepEE = findSeparatingAxisEdgeEdgeLocalA(&convexPolyhedronA, &convexShapes[shapeIndexB], posA, ornA,
														  posB, ornB, DeltaC2, verticesA, uniqueEdgesA, facesA,
														  indicesA, vertices, uniqueEdges, faces, indices, &sepAxis,
														  &dmin, spec.convex);

			if (!sepEE)
			{
				hasSeparatingAxis = 0;
			}
			else
			{
				hasSeparatingAxis = 1;
			}
		}

		if (hasSeparatingAxis)
		{
			sepAxis.w = dmin;
			dmins[i] = dmin;
			concaveSeparatingNormalsOut[pairIdx] = sepAxis;
			concaveHasSeparatingNormals[i] = 1;

			float minDist = -1e30f;
			float maxDist = 0.02f;

			findClippingFaces(sepAxis, &convexPolyhedronA, &convexShapes[shapeIndexB], posA, ornA, posB, ornB,
							  worldVertsA1GPU, worldNormalsAGPU, worldVertsB1GPU, vertexFaceCapacity, minDist,
							  maxDist, verticesA, facesA, indicesA, vertices, faces, indices, clippingFacesOut,
							  pairIdx);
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

	concavePairs[i].z = -1;  //for the next stage, z is used to determine existing contact points
}

}  // namespace

void findConcaveSeparatingAxisVertexFaceKernel(
	int blocks, int blockSize, b4_cuInt4* concavePairs, const BodyData* rigidBodies,
	const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
	const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices, const btGpuChildShape* gpuChildShapes,
	btAabbCL* aabbs, b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals,
	b4_cuInt4* clippingFacesOut, b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU,
	float* dmins, int vertexFaceCapacity, int numConcavePairs, cudaStream_t stream, b4_cuSpeculative spec)
{
	B4_LAUNCH(findConcaveSeparatingAxisVertexFaceKernelImpl, blocks, blockSize, 0, stream)(
		concavePairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, gpuChildShapes,
		aabbs, concaveSeparatingNormalsOut, concaveHasSeparatingNormals, clippingFacesOut, worldVertsA1GPU,
		worldNormalsAGPU, worldVertsB1GPU, dmins, vertexFaceCapacity, numConcavePairs, spec);
}

void findConcaveSeparatingAxisEdgeEdgeKernel(
	int blocks, int blockSize, b4_cuInt4* concavePairs, const BodyData* rigidBodies,
	const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
	const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices, const btGpuChildShape* gpuChildShapes,
	btAabbCL* aabbs, b4_cuFloat4* concaveSeparatingNormalsOut, int* concaveHasSeparatingNormals,
	b4_cuInt4* clippingFacesOut, b4_cuFloat4* worldVertsA1GPU, b4_cuFloat4* worldNormalsAGPU, b4_cuFloat4* worldVertsB1GPU,
	float* dmins, int vertexFaceCapacity, int numConcavePairs, cudaStream_t stream, b4_cuSpeculative spec)
{
	B4_LAUNCH(findConcaveSeparatingAxisEdgeEdgeKernelImpl, blocks, blockSize, 0, stream)(
		concavePairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, gpuChildShapes,
		aabbs, concaveSeparatingNormalsOut, concaveHasSeparatingNormals, clippingFacesOut, worldVertsA1GPU,
		worldNormalsAGPU, worldVertsB1GPU, dmins, vertexFaceCapacity, numConcavePairs, spec);
}

}  // namespace b4_cuda
