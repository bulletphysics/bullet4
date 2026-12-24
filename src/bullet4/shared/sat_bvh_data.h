// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of the quantized-BVH declarations sat.cl and satConcave.cl make for
themselves (b4_cuQuantizedBvhNode / b4_cuBvhInfo / b4_cuBvhSubtreeInfo and the accessors
around them). Layouts match the .cl declarations exactly.
*/
#ifndef B4_CUDA_SAT_BVH_DATA_H
#define B4_CUDA_SAT_BVH_DATA_H

#include "bullet4/shared/narrowphase_prelude.h"

namespace b4_cuda
{
namespace narrowphase
{
#define B4_SAT_MAX_STACK_DEPTH 256
#define B4_SAT_MAX_NUM_PARTS_IN_BITS 10
#define B4_SAT_TRIANGLE_NUM_CONVEX_FACES 5

///b4_cuQuantizedBvhNode is a compressed aabb node, 16 bytes.
struct b4_cuQuantizedBvhNode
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

struct b4_cuBvhSubtreeInfo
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

//	The .cl declares each accessor twice, once for private and once for __global
//	pointers; CUDA has one address space, so the Global variants forward.
B4_CUDA_DEV int b4_cuGetTriangleIndex(const b4_cuQuantizedBvhNode* rootNode)
{
	unsigned int x = 0;
	unsigned int y = (~(x & 0)) << (31 - B4_SAT_MAX_NUM_PARTS_IN_BITS);
	// Get only the lower bits where the triangle index is stored
	return (rootNode->m_escapeIndexOrTriangleIndex & ~(y));
}
B4_CUDA_DEV int b4_cuGetTriangleIndexGlobal(const b4_cuQuantizedBvhNode* rootNode) { return b4_cuGetTriangleIndex(rootNode); }

B4_CUDA_DEV int b4_cuIsLeafNode(const b4_cuQuantizedBvhNode* rootNode)
{
	//skipindex is negative (internal node), triangleindex >=0 (leafnode)
	return (rootNode->m_escapeIndexOrTriangleIndex >= 0) ? 1 : 0;
}
B4_CUDA_DEV int b4_cuIsLeafNodeGlobal(const b4_cuQuantizedBvhNode* rootNode) { return b4_cuIsLeafNode(rootNode); }

B4_CUDA_DEV int b4_cuGetEscapeIndex(const b4_cuQuantizedBvhNode* rootNode)
{
	return -rootNode->m_escapeIndexOrTriangleIndex;
}
B4_CUDA_DEV int b4_cuGetEscapeIndexGlobal(const b4_cuQuantizedBvhNode* rootNode) { return b4_cuGetEscapeIndex(rootNode); }

B4_CUDA_DEV b4_cuFloat4 b4_cuMyUnQuantize(const unsigned short* vecIn, b4_cuFloat4 quantization, b4_cuFloat4 bvhAabbMin)
{
	b4_cuFloat4 vecOut;
	vecOut = b4_cuMakeFloat4((float)(vecIn[0]) / (quantization.x), (float)(vecIn[1]) / (quantization.y),
						  (float)(vecIn[2]) / (quantization.z), 0.f);

	vecOut += bvhAabbMin;
	return vecOut;
}
B4_CUDA_DEV b4_cuFloat4 b4_cuMyUnQuantizeGlobal(const unsigned short* vecIn, b4_cuFloat4 quantization, b4_cuFloat4 bvhAabbMin)
{
	return b4_cuMyUnQuantize(vecIn, quantization, bvhAabbMin);
}

}  // namespace narrowphase
}  // namespace b4_cuda

#endif  //B4_CUDA_SAT_BVH_DATA_H
