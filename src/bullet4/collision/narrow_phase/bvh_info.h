// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_BVH_INFO_H
#define B4_BVH_INFO_H

#include "bullet4/common/vector3.h"

struct b4_BvhInfo
{
	b4_Vector3 m_aabbMin;
	b4_Vector3 m_aabbMax;
	b4_Vector3 m_quantization;
	int m_numNodes;
	int m_numSubTrees;
	int m_nodeOffset;
	int m_subTreeOffset;
};

#endif  //B4_BVH_INFO_H