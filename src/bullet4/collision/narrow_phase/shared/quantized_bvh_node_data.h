// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0



#ifndef B4_QUANTIZED_BVH_NODE_H
#define B4_QUANTIZED_BVH_NODE_H

#include "bullet4/common/shared/float4.h"

#define B4_MAX_NUM_PARTS_IN_BITS 10

///b4_QuantizedBvhNodeData is a compressed aabb node, 16 bytes.
///Node can be used for leafnode or internal node. Leafnodes can point to 32-bit triangle index (non-negative range).
typedef struct b4_QuantizedBvhNodeData b4_QuantizedBvhNodeData_t;

struct b4_QuantizedBvhNodeData
{
	//12 bytes
	unsigned short int m_quantizedAabbMin[3];
	unsigned short int m_quantizedAabbMax[3];
	//4 bytes
	int m_escapeIndexOrTriangleIndex;
};

inline int b4_GetTriangleIndex(const b4_QuantizedBvhNodeData* rootNode)
{
	unsigned int x = 0;
	unsigned int y = (~(x & 0)) << (31 - B4_MAX_NUM_PARTS_IN_BITS);
	// Get only the lower bits where the triangle index is stored
	return (rootNode->m_escapeIndexOrTriangleIndex & ~(y));
}

inline int b4_IsLeaf(const b4_QuantizedBvhNodeData* rootNode)
{
	//skipindex is negative (internal node), triangleindex >=0 (leafnode)
	return (rootNode->m_escapeIndexOrTriangleIndex >= 0) ? 1 : 0;
}

inline int b4_GetEscapeIndex(const b4_QuantizedBvhNodeData* rootNode)
{
	return -rootNode->m_escapeIndexOrTriangleIndex;
}

inline void b4_QuantizeWithClamp(unsigned short* out, b4_Float4ConstArg point2, int isMax, b4_Float4ConstArg bvhAabbMin, b4_Float4ConstArg bvhAabbMax, b4_Float4ConstArg bvhQuantization)
{
	b4_Float4 clampedPoint = b4_MaxFloat4(point2, bvhAabbMin);
	clampedPoint = b4_MinFloat4(clampedPoint, bvhAabbMax);

	b4_Float4 v = (clampedPoint - bvhAabbMin) * bvhQuantization;
	if (isMax)
	{
		out[0] = (unsigned short)(((unsigned short)(v.x + 1.f) | 1));
		out[1] = (unsigned short)(((unsigned short)(v.y + 1.f) | 1));
		out[2] = (unsigned short)(((unsigned short)(v.z + 1.f) | 1));
	}
	else
	{
		out[0] = (unsigned short)(((unsigned short)(v.x) & 0xfffe));
		out[1] = (unsigned short)(((unsigned short)(v.y) & 0xfffe));
		out[2] = (unsigned short)(((unsigned short)(v.z) & 0xfffe));
	}
}

inline int b4_TestQuantizedAabbAgainstQuantizedAabbSlow(
	const unsigned short int* aabbMin1,
	const unsigned short int* aabbMax1,
	const unsigned short int* aabbMin2,
	const unsigned short int* aabbMax2)
{
	//int overlap = 1;
	if (aabbMin1[0] > aabbMax2[0])
		return 0;
	if (aabbMax1[0] < aabbMin2[0])
		return 0;
	if (aabbMin1[1] > aabbMax2[1])
		return 0;
	if (aabbMax1[1] < aabbMin2[1])
		return 0;
	if (aabbMin1[2] > aabbMax2[2])
		return 0;
	if (aabbMax1[2] < aabbMin2[2])
		return 0;
	return 1;
	//overlap = ((aabbMin1[0] > aabbMax2[0]) || (aabbMax1[0] < aabbMin2[0])) ? 0 : overlap;
	//overlap = ((aabbMin1[2] > aabbMax2[2]) || (aabbMax1[2] < aabbMin2[2])) ? 0 : overlap;
	//overlap = ((aabbMin1[1] > aabbMax2[1]) || (aabbMax1[1] < aabbMin2[1])) ? 0 : overlap;
	//return overlap;
}

#endif  //B4_QUANTIZED_BVH_NODE_H
