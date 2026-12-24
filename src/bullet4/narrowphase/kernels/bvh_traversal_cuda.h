// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/bvhTraversal.cl
Written by Erwin Coumans.

This .cl declares its own copies of the BVH node / collidable / body structs
rather than including the shared headers; the layouts are reproduced exactly.
*/
#ifndef B4_BVH_TRAVERSAL_CUDA_H
#define B4_BVH_TRAVERSAL_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/compound_midphase.h"
#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
namespace bvh
{
#define B4_BVH_SHAPE_CONVEX_HULL 3
#define B4_BVH_SHAPE_CONCAVE_TRIMESH 5
#define B4_BVH_TRIANGLE_NUM_CONVEX_FACES 5
#define B4_BVH_SHAPE_COMPOUND_OF_CONVEX_HULLS 6
#define B4_BVH_SHAPE_SPHERE 7
#define B4_BVH_SHAPE_CAPSULE 8

#define B4_BVH_MAX_NUM_PARTS_IN_BITS 10

///btQuantizedBvhNode is a compressed aabb node, 16 bytes.
struct btQuantizedBvhNode
{
	//12 bytes
	unsigned short int m_quantizedAabbMin[3];
	unsigned short int m_quantizedAabbMax[3];
	//4 bytes
	int m_escapeIndexOrTriangleIndex;
};

struct b4_cuBvhInfo
{
	b4_cuFloat4 m_aabbMin;
	b4_cuFloat4 m_aabbMax;
	b4_cuFloat4 m_quantization;
	int m_numNodes;
	int m_numSubTrees;
	int m_nodeOffset;
	int m_subTreeOffset;
};

struct btBvhSubtreeInfo
{
	//12 bytes
	unsigned short int m_quantizedAabbMin[3];
	unsigned short int m_quantizedAabbMax[3];
	//4 bytes, points to the root of the subtree
	int m_rootNodeIndex;
	//4 bytes
	int m_subtreeSize;
	int m_padding[3];
};

///keep this in sync with btCollidable.h
struct btCollidableGpu
{
	int m_numChildShapes;
	int blaat2;
	int m_shapeType;
	int m_shapeIndex;
};

struct btGpuChildShape
{
	b4_cuFloat4 m_childPosition;
	b4_cuFloat4 m_childOrientation;
	int m_shapeIndex;
	int m_unused0;
	int m_unused1;
	int m_unused2;
};

struct BodyData
{
	b4_cuFloat4 m_pos;
	b4_cuFloat4 m_quat;
	b4_cuFloat4 m_linVel;
	b4_cuFloat4 m_angVel;

	unsigned int m_collidableIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

struct btAabbCL
{
	union
	{
		b4_cuFloat4 m_min;
		float m_minElems[4];
		int m_minIndices[4];
	};
	union
	{
		b4_cuFloat4 m_max;
		float m_maxElems[4];
		int m_maxIndices[4];
	};
};

}  // namespace bvh

void bvhTraversalKernel(int blocks, int blockSize, const b4_cuInt4* pairs, const bvh::BodyData* rigidBodies,
						const bvh::btCollidableGpu* collidables, bvh::btAabbCL* aabbs, b4_cuInt4* concavePairsOut,
						int* numConcavePairsOut, const bvh::btBvhSubtreeInfo* subtreeHeadersRoot,
						const bvh::btQuantizedBvhNode* quantizedNodesRoot, const bvh::b4_cuBvhInfo* bvhInfos,
						int numPairs, int maxNumConcavePairsCapacity, cudaStream_t stream = 0, const int* gNumPairs = 0,
						int midphase = B4_COMPOUND_MIDPHASE_LEGACY, b4_cuSpeculative spec = b4_cuSpeculative{0.f, 0.f});

}  // namespace b4_cuda

#endif  //B4_BVH_TRAVERSAL_CUDA_H
