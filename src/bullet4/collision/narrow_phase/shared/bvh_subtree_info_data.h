// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_BVH_SUBTREE_INFO_DATA_H
#define B4_BVH_SUBTREE_INFO_DATA_H

typedef struct b4_BvhSubtreeInfoData b4_BvhSubtreeInfoData_t;

struct b4_BvhSubtreeInfoData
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

#endif  //B4_BVH_SUBTREE_INFO_DATA_H
