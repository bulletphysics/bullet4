// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuNarrowPhaseInternalData.h
Originally written by Erwin Coumans.
*/
#ifndef B4_GPU_NARROWPHASE_INTERNAL_DATA_CUDA_H
#define B4_GPU_NARROWPHASE_INTERNAL_DATA_CUDA_H

#include "bullet4/parallel/cuda_array.h"

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/convex_polyhedron_data.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/vector3.h"
#include "bullet4/common/shared/int2.h"
#include "bullet4/common/shared/int4.h"
#include "bullet4/collision/narrow_phase/bvh_info.h"
#include "bullet4/collision/narrow_phase/quantized_bvh.h"

class b4_ConvexUtility;

struct b4_GpuNarrowPhaseInternalDataCUDA
{
	b4_AlignedObjectArray<b4_ConvexUtility*>* m_convexData;

	b4_AlignedObjectArray<b4_ConvexPolyhedronData> m_convexPolyhedra;
	b4_AlignedObjectArray<b4_Vector3> m_uniqueEdges;
	b4_AlignedObjectArray<b4_Vector3> m_convexVertices;
	b4_AlignedObjectArray<int> m_convexIndices;

	b4_CudaArray<b4_ConvexPolyhedronData>* m_convexPolyhedraGPU;
	b4_CudaArray<b4_Vector3>* m_uniqueEdgesGPU;
	b4_CudaArray<b4_Vector3>* m_convexVerticesGPU;
	b4_CudaArray<int>* m_convexIndicesGPU;

	b4_CudaArray<b4_Vector3>* m_worldVertsB1GPU;
	b4_CudaArray<b4_Int4>* m_clippingFacesOutGPU;
	b4_CudaArray<b4_Vector3>* m_worldNormalsAGPU;
	b4_CudaArray<b4_Vector3>* m_worldVertsA1GPU;
	b4_CudaArray<b4_Vector3>* m_worldVertsB2GPU;

	b4_AlignedObjectArray<b4_GpuChildShape> m_cpuChildShapes;
	b4_CudaArray<b4_GpuChildShape>* m_gpuChildShapes;

	// Convex polygon clipping can produce at most the sum of both face sizes.
	int m_maxFaceVertices = 3;  // include concave triangles
	b4_AlignedObjectArray<b4_GpuFace> m_convexFaces;
	b4_CudaArray<b4_GpuFace>* m_convexFacesGPU;

	struct GpuSatCollisionCUDA* m_gpuSatCollision;

	b4_CudaArray<b4_Int4>* m_triangleConvexPairs;

	b4_CudaArray<b4_Contact4>* m_pBufContactBuffersGPU[2];
	int m_currentContactBuffer;
	b4_AlignedObjectArray<b4_Contact4>* m_pBufContactOutCPU;

	b4_AlignedObjectArray<b4_RigidBodyData>* m_bodyBufferCPU;
	b4_CudaArray<b4_RigidBodyData>* m_bodyBufferGPU;

	b4_AlignedObjectArray<b4_InertiaData>* m_inertiaBufferCPU;
	b4_CudaArray<b4_InertiaData>* m_inertiaBufferGPU;

	int m_numAcceleratedShapes;
	int m_numAcceleratedRigidBodies;

	b4_AlignedObjectArray<b4_Collidable> m_collidablesCPU;
	b4_CudaArray<b4_Collidable>* m_collidablesGPU;
	//	B4_COLLIDABLE_* bits of each collidable (see setCollidableFlags)
	b4_AlignedObjectArray<int> m_collidableFlagsCPU;
	b4_CudaArray<int>* m_collidableFlagsGPU;

	b4_CudaArray<b4_Aabb>* m_localShapeAABBGPU;
	b4_AlignedObjectArray<b4_Aabb>* m_localShapeAABBCPU;

	b4_AlignedObjectArray<class b4_OptimizedBvh*> m_bvhData;
	b4_AlignedObjectArray<class b4_TriangleIndexVertexArray*> m_meshInterfaces;

	b4_AlignedObjectArray<b4_QuantizedBvhNode> m_treeNodesCPU;
	b4_AlignedObjectArray<b4_BvhSubtreeInfo> m_subTreesCPU;

	b4_AlignedObjectArray<b4_BvhInfo> m_bvhInfoCPU;
	b4_CudaArray<b4_BvhInfo>* m_bvhInfoGPU;

	b4_CudaArray<b4_QuantizedBvhNode>* m_treeNodesGPU;
	b4_CudaArray<b4_BvhSubtreeInfo>* m_subTreesGPU;

	b4_Config m_config;
};

#endif  //B4_GPU_NARROWPHASE_INTERNAL_DATA_CUDA_H
