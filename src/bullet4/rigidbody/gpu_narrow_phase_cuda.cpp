// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuNarrowPhase.cpp
Originally written by Erwin Coumans.

This is host bookkeeping only: shape registration, the CPU-side mirrors of the
GPU buffers and the upload of both. The one substantive difference from the
original is that `computeContacts` takes device pointers instead of cl_mem.
*/
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/collision/narrow_phase/mesh_edge_flags.h"
#include "bullet4/rigidbody/convex_hull_utils_cuda.h"

#include "bullet4/narrowphase/convex_hull_contact_cuda.h"
#include "bullet4/shared/collidable.h"  //	b4_CuCapsuleHullMode
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"

#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/convex_utility.h"
#include "bullet4/geometry/aabb_util.h"
#include "bullet4/collision/narrow_phase/bvh_info.h"
#include "bullet4/collision/narrow_phase/optimized_bvh.h"
#include "bullet4/collision/narrow_phase/quantized_bvh.h"
#include "bullet4/collision/narrow_phase/triangle_index_vertex_array.h"

#include <string.h>
#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/narrowphase/kernels/sat_gauss_map.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

b4_GpuNarrowPhaseCUDA::b4_GpuNarrowPhaseCUDA(const b4_Config& config, cudaStream_t stream)
	: m_data(0), m_acceleratedCompanionShapeIndex(0), m_planeBodyIndex(-1), m_static0Index(-1), m_stream(stream)
{
	m_data = new b4_GpuNarrowPhaseInternalDataCUDA();
	memset(m_data, 0, sizeof(b4_GpuNarrowPhaseInternalDataCUDA));
	m_data->m_currentContactBuffer = 0;

	m_data->m_config = config;

	m_data->m_gpuSatCollision = new GpuSatCollisionCUDA(stream);

	m_data->m_triangleConvexPairs = new b4_CudaArray<b4_Int4>(stream, config.m_maxTriConvexPairCapacity);

	// Sized on demand by getContactsCPU (copyToHost resizes it): full capacity is close to a
	// gigabyte of host memory for large scenes, and most users never read contacts back.
	m_data->m_pBufContactOutCPU = new b4_AlignedObjectArray<b4_Contact4>();
	m_data->m_bodyBufferCPU = new b4_AlignedObjectArray<b4_RigidBodyData>();
	m_data->m_bodyBufferCPU->resize(config.m_maxConvexBodies);

	m_data->m_inertiaBufferCPU = new b4_AlignedObjectArray<b4_InertiaData>();
	m_data->m_inertiaBufferCPU->resize(config.m_maxConvexBodies);

	//	The contacts and the clipping scratch take memory as the scene needs it, in address ranges of
	//	their largest sizes (see b4_CudaArray::reserveAddressSpace and computeConvexConvexContactsGPUSAT).
	for (int i = 0; i < 2; i++)
	{
		m_data->m_pBufContactBuffersGPU[i] = new b4_CudaArray<b4_Contact4>(stream);
		m_data->m_pBufContactBuffersGPU[i]->reserveAddressSpace(config.m_maxContactCapacity);
	}

	m_data->m_inertiaBufferGPU = new b4_CudaArray<b4_InertiaData>(stream, config.m_maxConvexBodies, false);
	m_data->m_collidablesGPU = new b4_CudaArray<b4_Collidable>(stream, config.m_maxConvexShapes);
	m_data->m_collidablesCPU.reserve(config.m_maxConvexShapes);
	m_data->m_collidableFlagsGPU = new b4_CudaArray<int>(stream, config.m_maxConvexShapes);
	m_data->m_collidableFlagsCPU.reserve(config.m_maxConvexShapes);

	m_data->m_localShapeAABBCPU = new b4_AlignedObjectArray<b4_Aabb>;
	m_data->m_localShapeAABBGPU = new b4_CudaArray<b4_Aabb>(stream, config.m_maxConvexShapes);

	m_data->m_bodyBufferGPU = new b4_CudaArray<b4_RigidBodyData>(stream, config.m_maxConvexBodies, false);

	m_data->m_convexFacesGPU = new b4_CudaArray<b4_GpuFace>(stream, config.m_maxConvexShapes * config.m_maxFacesPerShape, false);
	m_data->m_convexFaces.reserve(config.m_maxConvexShapes * config.m_maxFacesPerShape);

	m_data->m_gpuChildShapes = new b4_CudaArray<b4_GpuChildShape>(stream, config.m_maxCompoundChildShapes, false);

	m_data->m_convexPolyhedraGPU = new b4_CudaArray<b4_ConvexPolyhedronData>(stream, config.m_maxConvexShapes, false);
	m_data->m_convexPolyhedra.reserve(config.m_maxConvexShapes);

	m_data->m_uniqueEdgesGPU = new b4_CudaArray<b4_Vector3>(stream, config.m_maxConvexUniqueEdges, true);
	m_data->m_uniqueEdges.reserve(config.m_maxConvexUniqueEdges);

	m_data->m_convexVerticesGPU = new b4_CudaArray<b4_Vector3>(stream, config.m_maxConvexVertices, true);
	m_data->m_convexVertices.reserve(config.m_maxConvexVertices);

	m_data->m_convexIndicesGPU = new b4_CudaArray<int>(stream, config.m_maxConvexIndices, true);
	m_data->m_convexIndices.reserve(config.m_maxConvexIndices);

	m_data->m_worldVertsB1GPU = new b4_CudaArray<b4_Vector3>(stream);
	m_data->m_worldVertsB1GPU->reserveAddressSpace(config.m_maxConvexBodies * config.m_maxVerticesPerFace);
	m_data->m_clippingFacesOutGPU = new b4_CudaArray<b4_Int4>(stream);
	m_data->m_clippingFacesOutGPU->reserveAddressSpace(config.m_maxConvexBodies);
	m_data->m_worldNormalsAGPU = new b4_CudaArray<b4_Vector3>(stream);
	m_data->m_worldNormalsAGPU->reserveAddressSpace(config.m_maxConvexBodies);
	m_data->m_worldVertsA1GPU = new b4_CudaArray<b4_Vector3>(stream);
	m_data->m_worldVertsA1GPU->reserveAddressSpace(config.m_maxConvexBodies * config.m_maxVerticesPerFace);
	m_data->m_worldVertsB2GPU = new b4_CudaArray<b4_Vector3>(stream);
	m_data->m_worldVertsB2GPU->reserveAddressSpace(config.m_maxConvexBodies * config.m_maxVerticesPerFace);

	m_data->m_convexData = new b4_AlignedObjectArray<b4_ConvexUtility*>();

	m_data->m_convexData->resize(config.m_maxConvexShapes);
	m_data->m_convexPolyhedra.resize(config.m_maxConvexShapes);

	m_data->m_numAcceleratedShapes = 0;
	m_data->m_numAcceleratedRigidBodies = 0;

	m_data->m_subTreesGPU = new b4_CudaArray<b4_BvhSubtreeInfo>(stream);
	m_data->m_treeNodesGPU = new b4_CudaArray<b4_QuantizedBvhNode>(stream);
	m_data->m_bvhInfoGPU = new b4_CudaArray<b4_BvhInfo>(stream);
}

b4_GpuNarrowPhaseCUDA::~b4_GpuNarrowPhaseCUDA()
{
	delete m_data->m_gpuSatCollision;

	delete m_data->m_triangleConvexPairs;
	delete m_data->m_pBufContactOutCPU;
	delete m_data->m_bodyBufferCPU;
	delete m_data->m_inertiaBufferCPU;
	delete m_data->m_pBufContactBuffersGPU[0];
	delete m_data->m_pBufContactBuffersGPU[1];

	delete m_data->m_inertiaBufferGPU;
	delete m_data->m_collidablesGPU;
	delete m_data->m_collidableFlagsGPU;
	delete m_data->m_localShapeAABBCPU;
	delete m_data->m_localShapeAABBGPU;
	delete m_data->m_bodyBufferGPU;
	delete m_data->m_convexFacesGPU;
	delete m_data->m_gpuChildShapes;
	delete m_data->m_convexPolyhedraGPU;
	delete m_data->m_uniqueEdgesGPU;
	delete m_data->m_convexVerticesGPU;
	delete m_data->m_convexIndicesGPU;
	delete m_data->m_worldVertsB1GPU;
	delete m_data->m_clippingFacesOutGPU;
	delete m_data->m_worldNormalsAGPU;
	delete m_data->m_worldVertsA1GPU;
	delete m_data->m_worldVertsB2GPU;

	delete m_data->m_bvhInfoGPU;

	for (int i = 0; i < m_data->m_bvhData.size(); i++)
	{
		delete m_data->m_bvhData[i];
	}
	for (int i = 0; i < m_data->m_meshInterfaces.size(); i++)
	{
		delete m_data->m_meshInterfaces[i];
	}
	m_data->m_meshInterfaces.clear();
	m_data->m_bvhData.clear();
	delete m_data->m_treeNodesGPU;
	delete m_data->m_subTreesGPU;

	delete m_data->m_convexData;
	delete m_data;
}

int b4_GpuNarrowPhaseCUDA::allocateCollidable()
{
	int curSize = m_data->m_collidablesCPU.size();
	if (curSize < m_data->m_config.m_maxConvexShapes)
	{
		m_data->m_collidablesCPU.expand();
		m_data->m_collidableFlagsCPU.push_back(0);
		return curSize;
	}
	else
	{
		b4_Error("allocateCollidable out-of-range %d\n", m_data->m_config.m_maxConvexShapes);
	}
	return -1;
}

int b4_GpuNarrowPhaseCUDA::registerCapsuleShape(float radius, float halfHeight)
{
	int collidableIndex = allocateCollidable();
	if (collidableIndex < 0)
		return collidableIndex;

	b4_Collidable& col = getCollidableCpu(collidableIndex);
	col.m_shapeType = SHAPE_CAPSULE;
	col.m_radius = radius;
	col.m_height = halfHeight;  // (in place of m_shapeIndex: a capsule has no polyhedron)

	b4_Aabb aabb;
	aabb.m_min[0] = -radius;
	aabb.m_min[1] = -radius;
	aabb.m_min[2] = -radius - halfHeight;
	aabb.m_minIndices[3] = 0;
	aabb.m_max[0] = radius;
	aabb.m_max[1] = radius;
	aabb.m_max[2] = radius + halfHeight;
	aabb.m_signedMaxIndices[3] = 0;
	m_data->m_localShapeAABBCPU->push_back(aabb);  // (uploaded with the rest, as a sphere's)
	return collidableIndex;
}

int b4_GpuNarrowPhaseCUDA::registerSphereShape(float radius)
{
	int collidableIndex = allocateCollidable();
	if (collidableIndex < 0)
		return collidableIndex;

	b4_Collidable& col = getCollidableCpu(collidableIndex);
	col.m_shapeType = SHAPE_SPHERE;
	col.m_shapeIndex = 0;
	col.m_radius = radius;

	if (col.m_shapeIndex >= 0)
	{
		b4_Aabb aabb;
		b4_Vector3 myAabbMin = b4_MakeVector3(-radius, -radius, -radius);
		b4_Vector3 myAabbMax = b4_MakeVector3(radius, radius, radius);

		aabb.m_min[0] = myAabbMin[0];
		aabb.m_min[1] = myAabbMin[1];
		aabb.m_min[2] = myAabbMin[2];
		aabb.m_minIndices[3] = 0;

		aabb.m_max[0] = myAabbMax[0];
		aabb.m_max[1] = myAabbMax[1];
		aabb.m_max[2] = myAabbMax[2];
		aabb.m_signedMaxIndices[3] = 0;

		m_data->m_localShapeAABBCPU->push_back(aabb);
	}

	return collidableIndex;
}

int b4_GpuNarrowPhaseCUDA::registerFace(const b4_Vector3& faceNormal, float faceConstant)
{
	int faceOffset = m_data->m_convexFaces.size();
	b4_GpuFace& face = m_data->m_convexFaces.expand();
	face.m_plane = b4_MakeVector3(faceNormal.x, faceNormal.y, faceNormal.z, faceConstant);
	return faceOffset;
}

int b4_GpuNarrowPhaseCUDA::registerPlaneShape(const b4_Vector3& planeNormal, float planeConstant)
{
	int collidableIndex = allocateCollidable();
	if (collidableIndex < 0)
		return collidableIndex;

	b4_Collidable& col = getCollidableCpu(collidableIndex);
	col.m_shapeType = SHAPE_PLANE;
	col.m_shapeIndex = registerFace(planeNormal, planeConstant);
	col.m_radius = planeConstant;

	if (col.m_shapeIndex >= 0)
	{
		b4_Aabb aabb;
		aabb.m_min[0] = -1e30f;
		aabb.m_min[1] = -1e30f;
		aabb.m_min[2] = -1e30f;
		aabb.m_minIndices[3] = 0;

		aabb.m_max[0] = 1e30f;
		aabb.m_max[1] = 1e30f;
		aabb.m_max[2] = 1e30f;
		aabb.m_signedMaxIndices[3] = 0;

		m_data->m_localShapeAABBCPU->push_back(aabb);
	}

	return collidableIndex;
}

//	Box3D's hull edges for the Gauss-map edge test (narrowphase/kernels/sat_gauss_map.h), appended to the unique-edge
//	array: a header (x: the edge count; y: 1 to take the Gauss map whatever it costs), then B4_SAT_EDGE_RECORD float4s
//	per edge (its faces' normals, their cross product, its ends), found from the faces' vertex loops. Returns the
//	header's offset, or -1 with nothing appended when an edge does not border exactly two faces (not a closed
//	2-manifold: the edge test then tries every pair of unique edge directions), when the records would not fit within
//	capacity, or with B4_SAT_GAUSS_MAP=0. B4_SAT_GAUSS_MAP=2 marks every hull's records to be taken whatever they
//	cost (b4_cuGaussMapPreferred), to check the Gauss map on hulls it would leave to the projections.
static int b4_AppendGaussEdges(const b4_ConvexUtility& hull, b4_AlignedObjectArray<b4_Vector3>& out, int capacity)
{
	static const int mode = getenv("B4_SAT_GAUSS_MAP") ? atoi(getenv("B4_SAT_GAUSS_MAP")) : 1;
	if (mode == 0 || hull.m_faces.size() < 4)
		return -1;
	struct Edge
	{
		int v0, v1, f0, f1;
	};
	b4_Array<Edge> edges;
	b4_HashMap<long long, int> index;  //	(lower vertex, higher vertex) -> its edge
	const long long stride = (long long)hull.m_vertices.size() + 1;
	for (int f = 0; f < hull.m_faces.size(); f++)
	{
		const b4_AlignedObjectArray<int>& loop = hull.m_faces[f].m_indices;
		const int n = loop.size();
		if (n < 3)
			return -1;
		for (int k = 0; k < n; k++)
		{
			const int v0 = loop[k], v1 = loop[(k + 1) % n];
			if (v0 == v1)
				return -1;
			const long long key = (long long)(v0 < v1 ? v0 : v1) * stride + (v0 < v1 ? v1 : v0);
			bool inserted = false;
			int* slot = index.insertIfAbsent(key, (int)edges.size(), &inserted);
			if (inserted)
				edges.push_back(Edge{v0, v1, f, -1});
			else
			{
				Edge& e = edges[(size_t)*slot];
				if (e.f1 >= 0 || e.f0 == f)
					return -1;  //	a third face on one edge, or a face that passes it twice
				e.f1 = f;
			}
		}
	}
	for (const Edge& e : edges)
		if (e.f1 < 0)
			return -1;  //	an open edge
	if (out.size() + 1 + B4_SAT_EDGE_RECORD * (int)edges.size() > capacity)
		return -1;
	const int offset = out.size();
	out.push_back(b4_MakeVector3((float)edges.size(), mode == 2 ? 1.f : 0.f, 0.f, 0.f));
	for (const Edge& e : edges)
	{
		const b4_Scalar* p0 = hull.m_faces[e.f0].m_plane;
		const b4_Scalar* p1 = hull.m_faces[e.f1].m_plane;
		const b4_Vector3 n0 = b4_MakeVector3(p0[0], p0[1], p0[2]), n1 = b4_MakeVector3(p1[0], p1[1], p1[2]);
		const b4_Vector3 bxa = n1.cross(n0);
		const b4_Vector3& v0 = hull.m_vertices[e.v0];
		const b4_Vector3& v1 = hull.m_vertices[e.v1];
		out.push_back(b4_MakeVector3(n0.x, n0.y, n0.z, v0.x));
		out.push_back(b4_MakeVector3(n1.x, n1.y, n1.z, v0.y));
		out.push_back(b4_MakeVector3(bxa.x, bxa.y, bxa.z, v0.z));
		out.push_back(b4_MakeVector3(v1.x, v1.y, v1.z, 0.f));
	}
	return offset;
}

int b4_GpuNarrowPhaseCUDA::registerConvexHullShapeInternal(b4_ConvexUtility* convexPtr, b4_Collidable& col)
{
	(void)col;
	m_data->m_convexData->resize(m_data->m_numAcceleratedShapes + 1);
	m_data->m_convexPolyhedra.resize(m_data->m_numAcceleratedShapes + 1);

	b4_ConvexPolyhedronData& convex = m_data->m_convexPolyhedra.at(m_data->m_convexPolyhedra.size() - 1);
	convex.mC = convexPtr->mC;
	convex.mE = convexPtr->mE;
	convex.m_extents = convexPtr->m_extents;
	convex.m_localCenter = convexPtr->m_localCenter;
	convex.m_radius = convexPtr->m_radius;

	convex.m_numUniqueEdges = convexPtr->m_uniqueEdges.size();
	int edgeOffset = m_data->m_uniqueEdges.size();
	convex.m_uniqueEdgesOffset = edgeOffset;

	m_data->m_uniqueEdges.resize(edgeOffset + convex.m_numUniqueEdges);

	int i;
	for (i = 0; i < convexPtr->m_uniqueEdges.size(); i++)
	{
		m_data->m_uniqueEdges[edgeOffset + i] = convexPtr->m_uniqueEdges[i];
	}
	convex.m_gaussEdgeOffset = b4_AppendGaussEdges(*convexPtr, m_data->m_uniqueEdges, m_data->m_config.m_maxConvexUniqueEdges);

	int faceOffset = m_data->m_convexFaces.size();
	convex.m_faceOffset = faceOffset;
	convex.m_numFaces = convexPtr->m_faces.size();

	m_data->m_convexFaces.resize(faceOffset + convex.m_numFaces);

	for (i = 0; i < convexPtr->m_faces.size(); i++)
	{
		m_data->m_convexFaces[convex.m_faceOffset + i].m_plane = b4_MakeVector3(convexPtr->m_faces[i].m_plane[0],
																			   convexPtr->m_faces[i].m_plane[1],
																			   convexPtr->m_faces[i].m_plane[2],
																			   convexPtr->m_faces[i].m_plane[3]);

		int indexOffset = m_data->m_convexIndices.size();
		int numIndices = convexPtr->m_faces[i].m_indices.size();
		if (numIndices > m_data->m_maxFaceVertices) m_data->m_maxFaceVertices = numIndices;
		m_data->m_convexFaces[convex.m_faceOffset + i].m_numIndices = numIndices;
		m_data->m_convexFaces[convex.m_faceOffset + i].m_indexOffset = indexOffset;
		m_data->m_convexFaces[convex.m_faceOffset + i].m_edgeFlags = 0;
		m_data->m_convexIndices.resize(indexOffset + numIndices);
		for (int p = 0; p < numIndices; p++)
		{
			m_data->m_convexIndices[indexOffset + p] = convexPtr->m_faces[i].m_indices[p];
		}
	}

	convex.m_numVertices = convexPtr->m_vertices.size();
	int vertexOffset = m_data->m_convexVertices.size();
	convex.m_vertexOffset = vertexOffset;

	m_data->m_convexVertices.resize(vertexOffset + convex.m_numVertices);
	for (int j = 0; j < convexPtr->m_vertices.size(); j++)
	{
		m_data->m_convexVertices[vertexOffset + j] = convexPtr->m_vertices[j];
	}

	// Geometry was copied above; the caller retains ownership of convexPtr.
	(*m_data->m_convexData)[m_data->m_numAcceleratedShapes] = 0;

	return m_data->m_numAcceleratedShapes++;
}

int b4_GpuNarrowPhaseCUDA::registerConvexHullShape(const float* vertices, int strideInBytes, int numVertices, const float* scaling)
{
	b4_ConvexUtility hull;
	if (!b4_BuildConvexHullCUDA(hull, vertices, strideInBytes, numVertices, scaling))
		return -1;
	return registerConvexHullShape(&hull);
}

int b4_GpuNarrowPhaseCUDA::registerConvexHullShape(b4_ConvexUtility* utilPtr)
{
	if (!utilPtr || utilPtr->m_vertices.size() < 4 || utilPtr->m_faces.size() < 4)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a convex hull needs a non-degenerate 3D volume");
		return -1;
	}
	for (int i = 0; i < utilPtr->m_faces.size(); ++i)
	{
		// Clipping two faces can generate up to their combined vertex count, so the
		// clipping scratch holds twice the largest face's vertices for every pair
		// (vertexFaceCapacity, from m_maxFaceVertices): a cylinder's 192-gon cap takes
		// 18 KB a pair. (Faces had at most 32 vertices, for 64-entry scratch arrays on
		// the stack, which the pipeline's kernels no longer use.)
		if (utilPtr->m_faces[i].m_indices.size() > B4_MAX_HULL_FACE_VERTICES)
		{
			char msg[96];
			std::snprintf(msg, sizeof(msg), "convex hull faces support at most %d vertices",
						  (int)B4_MAX_HULL_FACE_VERTICES);
			b4_ReportError(B4_ERR_INVALID_ARG, msg);
			return -1;
		}
	}
	// Check shared shape pools before allocating a collidable or appending geometry.
	const b4_Config& cfg = m_data->m_config;
	const int needEdges = m_data->m_uniqueEdges.size() + utilPtr->m_uniqueEdges.size();
	const int needFaces = m_data->m_convexFaces.size() + utilPtr->m_faces.size();
	const int needVertices = m_data->m_convexVertices.size() + utilPtr->m_vertices.size();
	int needIndices = m_data->m_convexIndices.size();
	for (int i = 0; i < utilPtr->m_faces.size(); i++)
		needIndices += utilPtr->m_faces[i].m_indices.size();
	const int maxFaces = cfg.m_maxConvexShapes * cfg.m_maxFacesPerShape;

	const char* exhausted = 0;
	int capacity = 0, needed = 0;
	//	(the Gauss-map edge records come on top only where they fit: b4_AppendGaussEdges)
	if (needEdges > cfg.m_maxConvexUniqueEdges)
	{
		exhausted = "m_maxConvexUniqueEdges"; capacity = cfg.m_maxConvexUniqueEdges; needed = needEdges;
	}
	else if (needFaces > maxFaces)
	{
		exhausted = "m_maxConvexShapes * m_maxFacesPerShape"; capacity = maxFaces; needed = needFaces;
	}
	else if (needIndices > cfg.m_maxConvexIndices)
	{
		exhausted = "m_maxConvexIndices"; capacity = cfg.m_maxConvexIndices; needed = needIndices;
	}
	else if (needVertices > cfg.m_maxConvexVertices)
	{
		exhausted = "m_maxConvexVertices"; capacity = cfg.m_maxConvexVertices; needed = needVertices;
	}
	if (exhausted)
	{
		b4_Error("registerConvexHullShape: %s is full - this shape needs %d, capacity is %d "
				"(the shape has %d vertices and %d faces). Raise it in b4_Config.\n",
				exhausted, needed, capacity, utilPtr->m_vertices.size(), utilPtr->m_faces.size());
		return -1;
	}

	int collidableIndex = allocateCollidable();
	if (collidableIndex < 0)
		return collidableIndex;

	b4_Collidable& col = getCollidableCpu(collidableIndex);
	col.m_shapeType = SHAPE_CONVEX_HULL;
	col.m_shapeIndex = -1;

	{
		b4_Vector3 localCenter = b4_MakeVector3(0, 0, 0);
		for (int i = 0; i < utilPtr->m_vertices.size(); i++)
			localCenter += utilPtr->m_vertices[i];
		localCenter *= (1.f / utilPtr->m_vertices.size());
		utilPtr->m_localCenter = localCenter;

		col.m_shapeIndex = registerConvexHullShapeInternal(utilPtr, col);
	}

	if (col.m_shapeIndex < 0)
		return -1;

	if (col.m_shapeIndex >= 0)
	{
		b4_Aabb aabb;

		b4_Vector3 myAabbMin = b4_MakeVector3(1e30f, 1e30f, 1e30f);
		b4_Vector3 myAabbMax = b4_MakeVector3(-1e30f, -1e30f, -1e30f);

		for (int i = 0; i < utilPtr->m_vertices.size(); i++)
		{
			myAabbMin.setMin(utilPtr->m_vertices[i]);
			myAabbMax.setMax(utilPtr->m_vertices[i]);
		}
		aabb.m_min[0] = myAabbMin[0];
		aabb.m_min[1] = myAabbMin[1];
		aabb.m_min[2] = myAabbMin[2];
		aabb.m_minIndices[3] = 0;

		aabb.m_max[0] = myAabbMax[0];
		aabb.m_max[1] = myAabbMax[1];
		aabb.m_max[2] = myAabbMax[2];
		aabb.m_signedMaxIndices[3] = 0;

		m_data->m_localShapeAABBCPU->push_back(aabb);
	}

	return collidableIndex;
}

int b4_GpuNarrowPhaseCUDA::registerCompoundShape(b4_AlignedObjectArray<b4_GpuChildShape>* childShapes)
{
	int collidableIndex = allocateCollidable();
	if (collidableIndex < 0)
		return collidableIndex;

	b4_Collidable& col = getCollidableCpu(collidableIndex);
	col.m_shapeType = SHAPE_COMPOUND_OF_CONVEX_HULLS;
	col.m_shapeIndex = m_data->m_cpuChildShapes.size();
	col.m_compoundBvhIndex = m_data->m_bvhInfoCPU.size();

	{
		b4_Assert(col.m_shapeIndex + childShapes->size() < m_data->m_config.m_maxCompoundChildShapes);
		for (int i = 0; i < childShapes->size(); i++)
		{
			m_data->m_cpuChildShapes.push_back(childShapes->at(i));
		}
	}

	col.m_numChildShapes = childShapes->size();

	b4_Aabb aabbLocalSpace;
	b4_Vector3 myAabbMin = b4_MakeVector3(1e30f, 1e30f, 1e30f);
	b4_Vector3 myAabbMax = b4_MakeVector3(-1e30f, -1e30f, -1e30f);

	b4_AlignedObjectArray<b4_Aabb> childLocalAabbs;
	childLocalAabbs.resize(childShapes->size());

	//compute local AABB of the compound of all children
	for (int i = 0; i < childShapes->size(); i++)
	{
		int childColIndex = childShapes->at(i).m_shapeIndex;
		b4_Aabb aabbLoc = m_data->m_localShapeAABBCPU->at(childColIndex);

		b4_Vector3 childLocalAabbMin = b4_MakeVector3(aabbLoc.m_min[0], aabbLoc.m_min[1], aabbLoc.m_min[2]);
		b4_Vector3 childLocalAabbMax = b4_MakeVector3(aabbLoc.m_max[0], aabbLoc.m_max[1], aabbLoc.m_max[2]);
		b4_Vector3 aMin, aMax;
		b4_Scalar margin(0.f);
		b4_Transform childTr;
		childTr.setIdentity();

		childTr.setOrigin(childShapes->at(i).m_childPosition);
		childTr.setRotation(b4_Quaternion(childShapes->at(i).m_childOrientation));
		b4_TransformAabb(childLocalAabbMin, childLocalAabbMax, margin, childTr, aMin, aMax);
		myAabbMin.setMin(aMin);
		myAabbMax.setMax(aMax);
		childLocalAabbs[i].m_min[0] = aMin[0];
		childLocalAabbs[i].m_min[1] = aMin[1];
		childLocalAabbs[i].m_min[2] = aMin[2];
		childLocalAabbs[i].m_min[3] = 0;
		childLocalAabbs[i].m_max[0] = aMax[0];
		childLocalAabbs[i].m_max[1] = aMax[1];
		childLocalAabbs[i].m_max[2] = aMax[2];
		childLocalAabbs[i].m_max[3] = 0;
	}

	aabbLocalSpace.m_min[0] = myAabbMin[0];
	aabbLocalSpace.m_min[1] = myAabbMin[1];
	aabbLocalSpace.m_min[2] = myAabbMin[2];
	aabbLocalSpace.m_minIndices[3] = 0;

	aabbLocalSpace.m_max[0] = myAabbMax[0];
	aabbLocalSpace.m_max[1] = myAabbMax[1];
	aabbLocalSpace.m_max[2] = myAabbMax[2];
	aabbLocalSpace.m_signedMaxIndices[3] = 0;

	m_data->m_localShapeAABBCPU->push_back(aabbLocalSpace);

	b4_QuantizedBvh* bvh = new b4_QuantizedBvh;
	bvh->setQuantizationValues(myAabbMin, myAabbMax);
	QuantizedNodeArray& nodes = bvh->getLeafNodeArray();
	int numNodes = childShapes->size();

	for (int i = 0; i < numNodes; i++)
	{
		b4_QuantizedBvhNode node;
		b4_Vector3 aabbMin, aabbMax;
		aabbMin = (b4_Vector3&)childLocalAabbs[i].m_min;
		aabbMax = (b4_Vector3&)childLocalAabbs[i].m_max;

		bvh->quantize(&node.m_quantizedAabbMin[0], aabbMin, 0);
		bvh->quantize(&node.m_quantizedAabbMax[0], aabbMax, 1);
		int partId = 0;
		node.m_escapeIndexOrTriangleIndex = (partId << (31 - MAX_NUM_PARTS_IN_BITS)) | i;
		nodes.push_back(node);
	}
	bvh->buildInternal();

	int numSubTrees = bvh->getSubtreeInfoArray().size();

	b4_BvhInfo bvhInfo;

	bvhInfo.m_aabbMin = bvh->m_bvhAabbMin;
	bvhInfo.m_aabbMax = bvh->m_bvhAabbMax;
	bvhInfo.m_quantization = bvh->m_bvhQuantization;
	bvhInfo.m_numNodes = numNodes;
	bvhInfo.m_numSubTrees = numSubTrees;
	bvhInfo.m_nodeOffset = m_data->m_treeNodesCPU.size();
	bvhInfo.m_subTreeOffset = m_data->m_subTreesCPU.size();

	int numNewNodes = bvh->getQuantizedNodeArray().size();

	for (int i = 0; i < numNewNodes - 1; i++)
	{
		if (bvh->getQuantizedNodeArray()[i].isLeafNode())
		{
			int orgIndex = bvh->getQuantizedNodeArray()[i].getTriangleIndex();

			b4_Vector3 nodeMinVec = bvh->unQuantize(bvh->getQuantizedNodeArray()[i].m_quantizedAabbMin);
			b4_Vector3 nodeMaxVec = bvh->unQuantize(bvh->getQuantizedNodeArray()[i].m_quantizedAabbMax);

			for (int c = 0; c < 3; c++)
			{
				if (childLocalAabbs[orgIndex].m_min[c] < nodeMinVec[c])
				{
					printf("min org (%f) and new (%f) ? at i:%d,c:%d\n", childLocalAabbs[i].m_min[c], nodeMinVec[c], i, c);
				}
				if (childLocalAabbs[orgIndex].m_max[c] > nodeMaxVec[c])
				{
					printf("max org (%f) and new (%f) ? at i:%d,c:%d\n", childLocalAabbs[i].m_max[c], nodeMaxVec[c], i, c);
				}
			}
		}
	}

	m_data->m_bvhInfoCPU.push_back(bvhInfo);

	int numNewSubtrees = bvh->getSubtreeInfoArray().size();
	m_data->m_subTreesCPU.reserve(m_data->m_subTreesCPU.size() + numNewSubtrees);
	for (int i = 0; i < numNewSubtrees; i++)
	{
		m_data->m_subTreesCPU.push_back(bvh->getSubtreeInfoArray()[i]);
	}
	int numNewTreeNodes = bvh->getQuantizedNodeArray().size();

	for (int i = 0; i < numNewTreeNodes; i++)
	{
		m_data->m_treeNodesCPU.push_back(bvh->getQuantizedNodeArray()[i]);
	}

	return collidableIndex;
}

int b4_GpuNarrowPhaseCUDA::registerConcaveMesh(b4_AlignedObjectArray<b4_Vector3>* vertices, b4_AlignedObjectArray<int>* indices, const float* scaling1, bool identifyEdges)
{
	b4_Vector3 scaling = b4_MakeVector3(scaling1[0], scaling1[1], scaling1[2]);

	int collidableIndex = allocateCollidable();
	if (collidableIndex < 0)
		return collidableIndex;

	b4_Collidable& col = getCollidableCpu(collidableIndex);

	col.m_shapeType = SHAPE_CONCAVE_TRIMESH;
	col.m_shapeIndex = registerConcaveMeshShape(vertices, indices, col, scaling, identifyEdges);
	col.m_bvhIndex = m_data->m_bvhInfoCPU.size();

	b4_Aabb aabb;
	b4_Vector3 myAabbMin = b4_MakeVector3(1e30f, 1e30f, 1e30f);
	b4_Vector3 myAabbMax = b4_MakeVector3(-1e30f, -1e30f, -1e30f);

	for (int i = 0; i < vertices->size(); i++)
	{
		b4_Vector3 vtx(vertices->at(i) * scaling);
		myAabbMin.setMin(vtx);
		myAabbMax.setMax(vtx);
	}
	aabb.m_min[0] = myAabbMin[0];
	aabb.m_min[1] = myAabbMin[1];
	aabb.m_min[2] = myAabbMin[2];
	aabb.m_minIndices[3] = 0;

	aabb.m_max[0] = myAabbMax[0];
	aabb.m_max[1] = myAabbMax[1];
	aabb.m_max[2] = myAabbMax[2];
	aabb.m_signedMaxIndices[3] = 0;

	m_data->m_localShapeAABBCPU->push_back(aabb);

	b4_OptimizedBvh* bvh = new b4_OptimizedBvh();

	bool useQuantizedAabbCompression = true;
	b4_TriangleIndexVertexArray* meshInterface = new b4_TriangleIndexVertexArray();
	m_data->m_meshInterfaces.push_back(meshInterface);
	b4_IndexedMesh mesh;
	mesh.m_numTriangles = indices->size() / 3;
	mesh.m_numVertices = vertices->size();
	mesh.m_vertexBase = (const unsigned char*)&vertices->at(0).x;
	mesh.m_vertexStride = sizeof(b4_Vector3);
	mesh.m_triangleIndexStride = 3 * sizeof(int);
	mesh.m_triangleIndexBase = (const unsigned char*)&indices->at(0);

	meshInterface->addIndexedMesh(mesh);
	bvh->build(meshInterface, useQuantizedAabbCompression, (b4_Vector3&)aabb.m_min, (b4_Vector3&)aabb.m_max);
	m_data->m_bvhData.push_back(bvh);
	int numNodes = bvh->getQuantizedNodeArray().size();
	int numSubTrees = bvh->getSubtreeInfoArray().size();

	b4_BvhInfo bvhInfo;

	bvhInfo.m_aabbMin = bvh->m_bvhAabbMin;
	bvhInfo.m_aabbMax = bvh->m_bvhAabbMax;
	bvhInfo.m_quantization = bvh->m_bvhQuantization;
	bvhInfo.m_numNodes = numNodes;
	bvhInfo.m_numSubTrees = numSubTrees;
	bvhInfo.m_nodeOffset = m_data->m_treeNodesCPU.size();
	bvhInfo.m_subTreeOffset = m_data->m_subTreesCPU.size();

	m_data->m_bvhInfoCPU.push_back(bvhInfo);

	int numNewSubtrees = bvh->getSubtreeInfoArray().size();
	m_data->m_subTreesCPU.reserve(m_data->m_subTreesCPU.size() + numNewSubtrees);
	for (int i = 0; i < numNewSubtrees; i++)
	{
		m_data->m_subTreesCPU.push_back(bvh->getSubtreeInfoArray()[i]);
	}
	int numNewTreeNodes = bvh->getQuantizedNodeArray().size();

	for (int i = 0; i < numNewTreeNodes; i++)
	{
		m_data->m_treeNodesCPU.push_back(bvh->getQuantizedNodeArray()[i]);
	}

	return collidableIndex;
}

int b4_GpuNarrowPhaseCUDA::registerConcaveMeshShape(b4_AlignedObjectArray<b4_Vector3>* vertices, b4_AlignedObjectArray<int>* indices, b4_Collidable& col, const float* scaling1, bool identifyEdges)
{
	(void)col;
	b4_Vector3 scaling = b4_MakeVector3(scaling1[0], scaling1[1], scaling1[2]);

	m_data->m_convexData->resize(m_data->m_numAcceleratedShapes + 1);
	m_data->m_convexPolyhedra.resize(m_data->m_numAcceleratedShapes + 1);

	b4_ConvexPolyhedronData& convex = m_data->m_convexPolyhedra.at(m_data->m_convexPolyhedra.size() - 1);
	convex.mC = b4_MakeVector3(0, 0, 0);
	convex.mE = b4_MakeVector3(0, 0, 0);
	convex.m_extents = b4_MakeVector3(0, 0, 0);
	convex.m_localCenter = b4_MakeVector3(0, 0, 0);
	convex.m_radius = 0.f;

	convex.m_numUniqueEdges = 0;
	int edgeOffset = m_data->m_uniqueEdges.size();
	convex.m_uniqueEdgesOffset = edgeOffset;
	convex.m_gaussEdgeOffset = -1;

	int faceOffset = m_data->m_convexFaces.size();
	convex.m_faceOffset = faceOffset;

	convex.m_numFaces = indices->size() / 3;
	m_data->m_convexFaces.resize(faceOffset + convex.m_numFaces);
	b4_Array<unsigned char> edgeFlags((size_t)convex.m_numFaces, 0);
	if (identifyEdges)
	{
		b4_Array<b4_Vector3> scaled((size_t)vertices->size());
		for (int i = 0; i < vertices->size(); i++)
			scaled[(size_t)i] = vertices->at(i) * scaling;
		b4_IdentifyMeshEdges(scaled.data(), (int)scaled.size(), &indices->at(0), convex.m_numFaces, edgeFlags.data());
	}
	m_data->m_convexIndices.reserve(convex.m_numFaces * 3);
	for (int i = 0; i < convex.m_numFaces; i++)
	{
		b4_Vector3 vert0(vertices->at(indices->at(i * 3)) * scaling);
		b4_Vector3 vert1(vertices->at(indices->at(i * 3 + 1)) * scaling);
		b4_Vector3 vert2(vertices->at(indices->at(i * 3 + 2)) * scaling);

		b4_Vector3 normal = ((vert1 - vert0).cross(vert2 - vert0)).normalize();
		b4_Scalar c = -(normal.dot(vert0));

		m_data->m_convexFaces[convex.m_faceOffset + i].m_plane = b4_MakeVector4(normal.x, normal.y, normal.z, c);
		int indexOffset = m_data->m_convexIndices.size();
		int numIndices = 3;
		m_data->m_convexFaces[convex.m_faceOffset + i].m_numIndices = numIndices;
		m_data->m_convexFaces[convex.m_faceOffset + i].m_indexOffset = indexOffset;
		m_data->m_convexFaces[convex.m_faceOffset + i].m_edgeFlags = edgeFlags[(size_t)i];
		m_data->m_convexIndices.resize(indexOffset + numIndices);
		for (int p = 0; p < numIndices; p++)
		{
			int vi = indices->at(i * 3 + p);
			m_data->m_convexIndices[indexOffset + p] = vi;
		}
	}

	convex.m_numVertices = vertices->size();
	int vertexOffset = m_data->m_convexVertices.size();
	convex.m_vertexOffset = vertexOffset;
	m_data->m_convexVertices.resize(vertexOffset + convex.m_numVertices);
	for (int i = 0; i < vertices->size(); i++)
	{
		m_data->m_convexVertices[vertexOffset + i] = vertices->at(i) * scaling;
	}

	(*m_data->m_convexData)[m_data->m_numAcceleratedShapes] = 0;

	return m_data->m_numAcceleratedShapes++;
}

b4_RigidBodyData* b4_GpuNarrowPhaseCUDA::getBodiesGpu()
{
	return m_data->m_bodyBufferGPU->getDeviceBuffer();
}

const b4_RigidBodyData* b4_GpuNarrowPhaseCUDA::getBodiesCpu() const
{
	return &m_data->m_bodyBufferCPU->at(0);
}

int b4_GpuNarrowPhaseCUDA::getNumBodiesGpu() const
{
	return (int)m_data->m_bodyBufferGPU->size();
}

b4_InertiaData* b4_GpuNarrowPhaseCUDA::getBodyInertiasGpu()
{
	return m_data->m_inertiaBufferGPU->getDeviceBuffer();
}

int b4_GpuNarrowPhaseCUDA::getNumBodyInertiasGpu() const
{
	return (int)m_data->m_inertiaBufferGPU->size();
}

b4_Collidable& b4_GpuNarrowPhaseCUDA::getCollidableCpu(int collidableIndex)
{
	return m_data->m_collidablesCPU[collidableIndex];
}

const b4_Collidable& b4_GpuNarrowPhaseCUDA::getCollidableCpu(int collidableIndex) const
{
	return m_data->m_collidablesCPU[collidableIndex];
}

b4_Collidable* b4_GpuNarrowPhaseCUDA::getCollidablesGpu()
{
	return m_data->m_collidablesGPU->getDeviceBuffer();
}

const b4_Collidable* b4_GpuNarrowPhaseCUDA::getCollidablesCpu() const
{
	if (m_data->m_collidablesCPU.size())
		return &m_data->m_collidablesCPU[0];
	return 0;
}

const b4_Aabb* b4_GpuNarrowPhaseCUDA::getLocalSpaceAabbsCpu() const
{
	if (m_data->m_localShapeAABBCPU->size())
	{
		return &m_data->m_localShapeAABBCPU->at(0);
	}
	return 0;
}

b4_Aabb* b4_GpuNarrowPhaseCUDA::getAabbLocalSpaceBufferGpu()
{
	return m_data->m_localShapeAABBGPU->getDeviceBuffer();
}

int b4_GpuNarrowPhaseCUDA::getNumCollidablesGpu() const
{
	return (int)m_data->m_collidablesGPU->size();
}

int b4_GpuNarrowPhaseCUDA::getNumContactsGpu() const
{
	return m_data->m_gpuSatCollision->readNumContacts(getNumContactSlots());
}

int b4_GpuNarrowPhaseCUDA::getNumContactSlots() const
{
	return (int)m_data->m_pBufContactBuffersGPU[m_data->m_currentContactBuffer]->size();
}

void b4_GpuNarrowPhaseCUDA::setExactCounts(bool exact) { m_data->m_gpuSatCollision->m_exactCounts = exact; }
#ifdef B4_CPU
void b4_GpuNarrowPhaseCUDA::setRecycleTest(const b4_cpu::RecycleTest& test) { m_data->m_gpuSatCollision->m_recycleTest = test; }
#endif
void b4_GpuNarrowPhaseCUDA::setDeviceOnlyCounts(bool enabled) { m_data->m_gpuSatCollision->m_deviceOnlyCounts = enabled; }
void b4_GpuNarrowPhaseCUDA::reserveCounts(int concavePairs, int contacts)
{
	m_data->m_gpuSatCollision->reserveCounts(concavePairs, contacts);
}

void b4_GpuNarrowPhaseCUDA::setExactContactCount(bool exact)
{
	m_data->m_gpuSatCollision->m_exactContactCount = exact;
}

void b4_GpuNarrowPhaseCUDA::getDropped(long long* compoundPairs, long long* concavePairs, long long* contacts)
{
	m_data->m_gpuSatCollision->getDropped(compoundPairs, concavePairs, contacts);
}

void b4_GpuNarrowPhaseCUDA::getPeaks(int* compoundPairs, int* concavePairs, int* contacts)
{
	m_data->m_gpuSatCollision->getPeaks(compoundPairs, concavePairs, contacts);
}

const int* b4_GpuNarrowPhaseCUDA::getNumContactsGpuPtr() const
{
	return m_data->m_gpuSatCollision->getNumContactsGpuPtr();
}

void b4_GpuNarrowPhaseCUDA::getCompoundPairsGpu(const int** pairs, const float** normals, const int** kept,
												 const int** count, int* capacity) const
{
	const GpuSatCollisionCUDA* sat = m_data->m_gpuSatCollision;
	*pairs = reinterpret_cast<const int*>(sat->m_gpuCompoundPairs.getDeviceBuffer());
	*normals = reinterpret_cast<const float*>(sat->m_gpuCompoundSepNormals.getDeviceBuffer());
	*kept = sat->m_gpuHasCompoundSepNormals.getDeviceBuffer();
	*count = sat->m_numCompoundPairsOut.getDeviceBuffer();
	size_t n = sat->m_gpuCompoundPairs.size();
	n = n < sat->m_gpuCompoundSepNormals.size() ? n : sat->m_gpuCompoundSepNormals.size();
	n = n < sat->m_gpuHasCompoundSepNormals.size() ? n : sat->m_gpuHasCompoundSepNormals.size();
	*capacity = *pairs && *normals && *kept && *count ? int(n) : 0;
}

int b4_GpuNarrowPhaseCUDA::getNumChildShapes() const
{
	return (int)m_data->m_gpuChildShapes->size();
}

b4_Contact4* b4_GpuNarrowPhaseCUDA::getContactsGpu()
{
	return m_data->m_pBufContactBuffersGPU[m_data->m_currentContactBuffer]->getDeviceBuffer();
}

const b4_Contact4* b4_GpuNarrowPhaseCUDA::getContactsCPU() const
{
	const int n = getNumContactsGpu();
	m_data->m_pBufContactOutCPU->resize(n);
	if (n)
		m_data->m_pBufContactBuffersGPU[m_data->m_currentContactBuffer]->copyToHostPointer(&m_data->m_pBufContactOutCPU->at(0), n);
	return m_data->m_pBufContactOutCPU->size() ? &m_data->m_pBufContactOutCPU->at(0) : 0;
}

void b4_GpuNarrowPhaseCUDA::computeContacts(b4_Int4* broadphasePairs, int numBroadphasePairs, b4_Aabb* aabbsWorldSpace,
										   int numObjects, const int* gNumBroadphasePairs, int pairsLaunchCapacity)
{
	if (numBroadphasePairs <= 0)
	{
		// All overlaps may have been rejected by SAP. Publish an empty step to
		// both exact-count callers and consumers of the device counters.
		m_data->m_pBufContactBuffersGPU[m_data->m_currentContactBuffer]->resize(0);
		auto& sat = *m_data->m_gpuSatCollision;
		sat.m_contactCountExact = true;
		sat.m_numContacts.fillZeroAsync(1);
		sat.m_numCompoundPairsOut.fillZeroAsync(sat.m_numCompoundPairsOut.size());
		sat.m_numConcavePairsOut.fillZeroAsync(sat.m_numConcavePairsOut.size());
		return;
	}

	b4_Aabb* aabbsLocalSpace = m_data->m_localShapeAABBGPU->getDeviceBuffer();

	int nContactOut = 0;

	//swap buffer
	m_data->m_currentContactBuffer = 1 - m_data->m_currentContactBuffer;

	int maxTriConvexPairCapacity = m_data->m_config.m_maxTriConvexPairCapacity;
	int numTriConvexPairsOut = 0;

	b4_CudaArray<b4_Int4> broadphasePairsGPU(m_stream);
	broadphasePairsGPU.setFromDeviceBuffer(broadphasePairs, numBroadphasePairs);

	b4_CudaArray<b4_Aabb> clAabbArrayWorldSpace(m_stream);
	clAabbArrayWorldSpace.setFromDeviceBuffer(aabbsWorldSpace, numObjects);

	b4_CudaArray<b4_Aabb> clAabbArrayLocalSpace(m_stream);
	clAabbArrayLocalSpace.setFromDeviceBuffer(aabbsLocalSpace, numObjects);

	m_data->m_gpuSatCollision->computeConvexConvexContactsGPUSAT(
		&broadphasePairsGPU, numBroadphasePairs,
		m_data->m_bodyBufferGPU,
		m_data->m_pBufContactBuffersGPU[m_data->m_currentContactBuffer],
		nContactOut,
		m_data->m_pBufContactBuffersGPU[1 - m_data->m_currentContactBuffer],
		m_data->m_config.m_maxContactCapacity,
		m_data->m_config.m_compoundPairCapacity,
		*m_data->m_convexPolyhedraGPU,
		*m_data->m_convexVerticesGPU,
		*m_data->m_uniqueEdgesGPU,
		*m_data->m_convexFacesGPU,
		*m_data->m_convexIndicesGPU,
		*m_data->m_collidablesGPU,
		*m_data->m_gpuChildShapes,
		clAabbArrayWorldSpace,
		clAabbArrayLocalSpace,
		*m_data->m_worldVertsB1GPU,
		*m_data->m_clippingFacesOutGPU,
		*m_data->m_worldNormalsAGPU,
		*m_data->m_worldVertsA1GPU,
		*m_data->m_worldVertsB2GPU,
		m_data->m_bvhData,
		m_data->m_treeNodesGPU,
		m_data->m_subTreesGPU,
		m_data->m_bvhInfoGPU,
		numObjects,
		maxTriConvexPairCapacity,
		*m_data->m_triangleConvexPairs,
		numTriConvexPairsOut,
		gNumBroadphasePairs,
		pairsLaunchCapacity, 2 * m_data->m_maxFaceVertices);
}

const b4_Aabb& b4_GpuNarrowPhaseCUDA::getLocalSpaceAabb(int collidableIndex) const
{
	return m_data->m_localShapeAABBCPU->at(collidableIndex);
}

int b4_GpuNarrowPhaseCUDA::registerRigidBody(int collidableIndex, float mass, const float* position, const float* orientation, const float* aabbMinPtr, const float* aabbMaxPtr, bool writeToGpu)
{
	b4_Vector3 aabbMin = b4_MakeVector3(aabbMinPtr[0], aabbMinPtr[1], aabbMinPtr[2]);
	b4_Vector3 aabbMax = b4_MakeVector3(aabbMaxPtr[0], aabbMaxPtr[1], aabbMaxPtr[2]);

	if (m_data->m_numAcceleratedRigidBodies >= (m_data->m_config.m_maxConvexBodies))
	{
		b4_Error("registerRigidBody: exceeding the number of rigid bodies, %d > %d \n", m_data->m_numAcceleratedRigidBodies, m_data->m_config.m_maxConvexBodies);
		return -1;
	}

	m_data->m_bodyBufferCPU->resize(m_data->m_numAcceleratedRigidBodies + 1);

	b4_RigidBodyData& body = m_data->m_bodyBufferCPU->at(m_data->m_numAcceleratedRigidBodies);

	float friction = std::sqrt(0.7f);  // pair product preserves the historical 0.7 default
	float restitution = 0.f;

	body.m_frictionCoeff = friction;
	body.m_restituitionCoeff = restitution;
	body.m_angVel = b4_MakeVector3(0, 0, 0);
	body.m_linVel = b4_MakeVector3(0, 0, 0);
	body.m_pos = b4_MakeVector3(position[0], position[1], position[2]);
	body.m_quat.setValue(orientation[0], orientation[1], orientation[2], orientation[3]);
	body.m_collidableIdx = collidableIndex;
	if (collidableIndex < 0)
	{
		m_planeBodyIndex = m_data->m_numAcceleratedRigidBodies;
	}

	body.m_invMass = mass ? 1.f / mass : 0.f;

	if (writeToGpu)
	{
		m_data->m_bodyBufferGPU->copyFromHostPointer(&body, 1, m_data->m_numAcceleratedRigidBodies);
	}

	b4_InertiaData& shapeInfo = m_data->m_inertiaBufferCPU->at(m_data->m_numAcceleratedRigidBodies);

	if (mass == 0.f)
	{
		if (m_data->m_numAcceleratedRigidBodies == 0)
			m_static0Index = 0;

		shapeInfo.m_initInvInertia.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
		shapeInfo.m_invInertiaWorld.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
	}
	else
	{
		b4_Assert(body.m_collidableIdx >= 0);

		//approximate using the aabb of the shape
		b4_Vector3 halfExtents = (aabbMax - aabbMin);  //*0.5f;//fake larger inertia makes demos more stable ;-)

		b4_Vector3 localInertia;

		float lx = 2.f * halfExtents[0];
		float ly = 2.f * halfExtents[1];
		float lz = 2.f * halfExtents[2];

		localInertia.setValue((mass / 12.0f) * (ly * ly + lz * lz),
							  (mass / 12.0f) * (lx * lx + lz * lz),
							  (mass / 12.0f) * (lx * lx + ly * ly));

		b4_Vector3 invLocalInertia;
		invLocalInertia[0] = 1.f / localInertia[0];
		invLocalInertia[1] = 1.f / localInertia[1];
		invLocalInertia[2] = 1.f / localInertia[2];
		invLocalInertia[3] = 0.f;

		shapeInfo.m_initInvInertia.setValue(
			invLocalInertia[0], 0, 0,
			0, invLocalInertia[1], 0,
			0, 0, invLocalInertia[2]);

		b4_Matrix3x3 m(body.m_quat);

		shapeInfo.m_invInertiaWorld = m.scaled(invLocalInertia) * m.transpose();
	}

	if (writeToGpu)
		m_data->m_inertiaBufferGPU->copyFromHostPointer(&shapeInfo, 1, m_data->m_numAcceleratedRigidBodies);

	return m_data->m_numAcceleratedRigidBodies++;
}

int b4_GpuNarrowPhaseCUDA::getNumRigidBodies() const
{
	return m_data->m_numAcceleratedRigidBodies;
}

void b4_GpuNarrowPhaseCUDA::writeAllBodiesToGpu()
{
	if (m_data->m_localShapeAABBCPU->size())
	{
		m_data->m_localShapeAABBGPU->copyFromHost(*m_data->m_localShapeAABBCPU);
	}

	m_data->m_gpuChildShapes->copyFromHost(m_data->m_cpuChildShapes);
	m_data->m_convexFacesGPU->copyFromHost(m_data->m_convexFaces);
	m_data->m_convexPolyhedraGPU->copyFromHost(m_data->m_convexPolyhedra);
	m_data->m_uniqueEdgesGPU->copyFromHost(m_data->m_uniqueEdges);
	m_data->m_convexVerticesGPU->copyFromHost(m_data->m_convexVertices);
	m_data->m_convexIndicesGPU->copyFromHost(m_data->m_convexIndices);
	m_data->m_bvhInfoGPU->copyFromHost(m_data->m_bvhInfoCPU);
	m_data->m_treeNodesGPU->copyFromHost(m_data->m_treeNodesCPU);
	m_data->m_subTreesGPU->copyFromHost(m_data->m_subTreesCPU);

	m_data->m_bodyBufferGPU->resize(m_data->m_numAcceleratedRigidBodies);
	m_data->m_inertiaBufferGPU->resize(m_data->m_numAcceleratedRigidBodies);

	if (m_data->m_numAcceleratedRigidBodies)
	{
		m_data->m_bodyBufferGPU->copyFromHostPointer(&m_data->m_bodyBufferCPU->at(0), m_data->m_numAcceleratedRigidBodies);
		m_data->m_inertiaBufferGPU->copyFromHostPointer(&m_data->m_inertiaBufferCPU->at(0), m_data->m_numAcceleratedRigidBodies);
	}
	if (m_data->m_collidablesCPU.size())
	{
		m_data->m_collidablesGPU->copyFromHost(m_data->m_collidablesCPU);
		m_data->m_collidableFlagsGPU->copyFromHost(m_data->m_collidableFlagsCPU);
	}
}

bool b4_GpuNarrowPhaseCUDA::setCollidableFlags(int collidableIndex, int flags)
{
	if (collidableIndex < 0 || collidableIndex >= m_data->m_collidableFlagsCPU.size())
		return false;
	m_data->m_collidableFlagsCPU[collidableIndex] = flags;
	//	(once the collidables are on the device; until then writeAllBodiesToGpu brings them)
	if (m_data->m_collidableFlagsGPU->size())
		m_data->m_collidableFlagsGPU->copyFromHost(m_data->m_collidableFlagsCPU);
	return true;
}

int b4_GpuNarrowPhaseCUDA::getCollidableFlags(int collidableIndex) const
{
	if (collidableIndex < 0 || collidableIndex >= m_data->m_collidableFlagsCPU.size())
		return 0;
	return m_data->m_collidableFlagsCPU[collidableIndex];
}

void b4_GpuNarrowPhaseCUDA::setSpeculativeDistances(float convex, float sphere)
{
	m_data->m_gpuSatCollision->m_convexSpeculativeDistance = convex;
	m_data->m_gpuSatCollision->m_sphereSpeculativeDistance = sphere;
}

float b4_GpuNarrowPhaseCUDA::getConvexSpeculativeDistance() const
{
	return m_data->m_gpuSatCollision->m_convexSpeculativeDistance;
}

void b4_GpuNarrowPhaseCUDA::setConvexSpeculativeGpu(const float* reach)
{
	m_data->m_gpuSatCollision->m_convexSpeculativeGpu = reach;
}

void b4_GpuNarrowPhaseCUDA::setConvexSpeculativeBodiesGpu(const float* reach)
{
	m_data->m_gpuSatCollision->m_convexSpeculativeBodiesGpu = reach;
}

const float* b4_GpuNarrowPhaseCUDA::getConvexSpeculativeBodiesGpu() const
{
	return m_data->m_gpuSatCollision->m_convexSpeculativeBodiesGpu;
}

const float* b4_GpuNarrowPhaseCUDA::getConvexSpeculativeGpu() const
{
	return m_data->m_gpuSatCollision->m_convexSpeculativeGpu;
}

float b4_GpuNarrowPhaseCUDA::getSphereSpeculativeDistance() const
{
	return m_data->m_gpuSatCollision->m_sphereSpeculativeDistance;
}

void b4_GpuNarrowPhaseCUDA::setMaxSpeculativePairs(int maxPairs)
{
	m_data->m_gpuSatCollision->m_maxSpeculativePairs = maxPairs > 0 ? maxPairs : 0;
}

int b4_GpuNarrowPhaseCUDA::getMaxSpeculativePairs() const
{
	return m_data->m_gpuSatCollision->m_maxSpeculativePairs;
}

void b4_GpuNarrowPhaseCUDA::setOneSidedMeshes(bool oneSided) { m_data->m_gpuSatCollision->m_oneSidedMeshes = oneSided ? 1 : 0; }

bool b4_GpuNarrowPhaseCUDA::getOneSidedMeshes() const { return m_data->m_gpuSatCollision->m_oneSidedMeshes != 0; }

void b4_GpuNarrowPhaseCUDA::setCapsuleHullMode(int mode)
{
	if (mode >= B4_CU_CAPSULE_HULL_BOX3D && mode <= B4_CU_CAPSULE_HULL_SPHERES)
		m_data->m_gpuSatCollision->m_capsuleHullMode = mode;
}

int b4_GpuNarrowPhaseCUDA::getCapsuleHullMode() const { return m_data->m_gpuSatCollision->m_capsuleHullMode; }

void b4_GpuNarrowPhaseCUDA::setSatCache(bool enabled)
{
	GpuSatCollisionCUDA& sat = *m_data->m_gpuSatCollision;
	if ((sat.m_satCacheMode != 0) != enabled)
		sat.clearSatCache();
	sat.m_satCacheMode = enabled ? 1 : 0;
}

bool b4_GpuNarrowPhaseCUDA::getSatCache() const { return m_data->m_gpuSatCollision->satCacheEnabled(); }

void b4_GpuNarrowPhaseCUDA::clearSatCache() { m_data->m_gpuSatCollision->clearSatCache(); }

long long b4_GpuNarrowPhaseCUDA::getSatCacheOverflows() { return m_data->m_gpuSatCollision->getSatCacheOverflows(); }

bool b4_GpuNarrowPhaseCUDA::setCollidableSupportShape(int collidableIndex, const b4_SupportShapeDesc& desc)
{
	if (collidableIndex < 0 || collidableIndex >= m_data->m_collidablesCPU.size() ||
		m_data->m_collidablesCPU[collidableIndex].m_shapeType != SHAPE_CONVEX_HULL)
		return false;
	if (!m_data->m_gpuSatCollision->setSupportShape(collidableIndex, desc))
		return false;
	//	The collidable's bounds take in the shape's (a hull sampling it lies inside it, a coarse one well inside): the
	//	broadphase finds the pairs by them, and a pair it misses gets no contact however deep the shapes are.
	b4_cuSupportShape support;
	b4_MakeSupportShape(desc, support);
	const auto bounds = b4_gjk::jolt::GetLocalBounds(support.shape);
	const b4_gjk::Quat q = b4_gjk::makeQuat(desc.localOrientation[0], desc.localOrientation[1], desc.localOrientation[2],
										   desc.localOrientation[3]);
	const b4_gjk::Vec3 t = b4_gjk::makeVec3(desc.localPosition[0], desc.localPosition[1], desc.localPosition[2]);
	b4_Aabb& aabb = m_data->m_localShapeAABBCPU->at(collidableIndex);
	for (int corner = 0; corner < 8; corner++)
	{
		const b4_gjk::Vec3 local = b4_gjk::makeVec3((corner & 1) ? bounds.mMax.x : bounds.mMin.x,
													(corner & 2) ? bounds.mMax.y : bounds.mMin.y,
													(corner & 4) ? bounds.mMax.z : bounds.mMin.z);
		const b4_gjk::Vec3 p = t + b4_gjk::rotate(q, local);
		const float c[3] = {p.x, p.y, p.z};
		for (int k = 0; k < 3; k++)
		{
			aabb.m_min[k] = std::min(aabb.m_min[k], c[k]);
			aabb.m_max[k] = std::max(aabb.m_max[k], c[k]);
		}
	}
	if (m_data->m_localShapeAABBGPU->size())
		m_data->m_localShapeAABBGPU->copyFromHost(*m_data->m_localShapeAABBCPU);
	return true;
}

void b4_GpuNarrowPhaseCUDA::setHullContactMethod(int method)
{
	if (method == B4_HULL_CONTACT_SAT || method == B4_HULL_CONTACT_GJK || method == B4_HULL_CONTACT_GJK_SAT)
		m_data->m_gpuSatCollision->m_hullContactMethod = method;
}

int b4_GpuNarrowPhaseCUDA::getHullContactMethod() const
{
	return m_data->m_gpuSatCollision->hullContactMethod();
}

const int* b4_GpuNarrowPhaseCUDA::getCollidableFlagsGpu() const
{
	return m_data->m_collidableFlagsGPU->getDeviceBuffer();
}

void b4_GpuNarrowPhaseCUDA::reset()
{
	m_data->m_numAcceleratedShapes = 0;
	m_data->m_numAcceleratedRigidBodies = 0;
	this->m_static0Index = -1;
	m_data->m_uniqueEdges.resize(0);
	m_data->m_convexVertices.resize(0);
	m_data->m_convexPolyhedra.resize(0);
	m_data->m_convexIndices.resize(0);
	m_data->m_cpuChildShapes.resize(0);
	m_data->m_convexFaces.resize(0);
	m_data->m_collidablesCPU.resize(0);
	m_data->m_collidableFlagsCPU.resize(0);
	m_data->m_localShapeAABBCPU->resize(0);
	m_data->m_bvhData.resize(0);
	m_data->m_treeNodesCPU.resize(0);
	m_data->m_subTreesCPU.resize(0);
	m_data->m_bvhInfoCPU.resize(0);
}

void b4_GpuNarrowPhaseCUDA::readbackAllBodiesToCpu()
{
	m_data->m_bodyBufferGPU->copyToHostPointer(&m_data->m_bodyBufferCPU->at(0), m_data->m_numAcceleratedRigidBodies);
}

void b4_GpuNarrowPhaseCUDA::setObjectTransformCpu(float* position, float* orientation, int bodyIndex)
{
	if (bodyIndex >= 0 && bodyIndex < m_data->m_bodyBufferCPU->size())
	{
		m_data->m_bodyBufferCPU->at(bodyIndex).m_pos = b4_MakeVector3(position[0], position[1], position[2]);
		m_data->m_bodyBufferCPU->at(bodyIndex).m_quat.setValue(orientation[0], orientation[1], orientation[2], orientation[3]);
	}
	else
	{
		b4_Warning("setObjectTransformCpu out of range.\n");
	}
}

void b4_GpuNarrowPhaseCUDA::setObjectVelocityCpu(float* linVel, float* angVel, int bodyIndex)
{
	if (bodyIndex >= 0 && bodyIndex < m_data->m_bodyBufferCPU->size())
	{
		m_data->m_bodyBufferCPU->at(bodyIndex).m_linVel = b4_MakeVector3(linVel[0], linVel[1], linVel[2]);
		m_data->m_bodyBufferCPU->at(bodyIndex).m_angVel = b4_MakeVector3(angVel[0], angVel[1], angVel[2]);
	}
	else
	{
		b4_Warning("setObjectVelocityCpu out of range.\n");
	}
}

bool b4_GpuNarrowPhaseCUDA::getObjectTransformFromCpu(float* position, float* orientation, int bodyIndex) const
{
	if (bodyIndex >= 0 && bodyIndex < m_data->m_bodyBufferCPU->size())
	{
		position[0] = m_data->m_bodyBufferCPU->at(bodyIndex).m_pos.x;
		position[1] = m_data->m_bodyBufferCPU->at(bodyIndex).m_pos.y;
		position[2] = m_data->m_bodyBufferCPU->at(bodyIndex).m_pos.z;
		position[3] = 1.f;

		orientation[0] = m_data->m_bodyBufferCPU->at(bodyIndex).m_quat.x;
		orientation[1] = m_data->m_bodyBufferCPU->at(bodyIndex).m_quat.y;
		orientation[2] = m_data->m_bodyBufferCPU->at(bodyIndex).m_quat.z;
		orientation[3] = m_data->m_bodyBufferCPU->at(bodyIndex).m_quat.w;
		return true;
	}

	b4_Warning("getObjectTransformFromCpu out of range.\n");
	return false;
}

void b4_GpuNarrowPhaseCUDA::pollCounts()
{
	if (m_data && m_data->m_gpuSatCollision)
		m_data->m_gpuSatCollision->pollCounts();
}

void b4_GpuNarrowPhaseCUDA::getCurrentCapacities(int& contactCap, int& concaveCap, int& compoundCap) const
{
	contactCap = 0;
	concaveCap = 0;
	compoundCap = 0;
	if (m_data && m_data->m_gpuSatCollision)
	{
		contactCap = m_data->m_gpuSatCollision->contactCapacity(m_data->m_config.m_maxContactCapacity);
		concaveCap = m_data->m_gpuSatCollision->concavePairCapacity(m_data->m_config.m_maxTriConvexPairCapacity);
		compoundCap = m_data->m_gpuSatCollision->compoundLaunchWidth(m_data->m_config.m_compoundPairCapacity);
	}
}

void b4_GpuNarrowPhaseCUDA::advanceContactBufferParity()
{
	if (m_data)
		m_data->m_currentContactBuffer = 1 - m_data->m_currentContactBuffer;
}
