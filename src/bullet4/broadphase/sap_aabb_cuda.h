// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The SAP AABB, declared in the CUDA tree.

b4_OpenCL/BroadphaseCollision/b4_SapAabb.h derives it from the host b4_Aabb in
bullet4/collision/BroadPhaseCollision/shared/b4_Aabb.h, which pulls in b4_Float4.h
and its `#define b4_Float4 b4_Vector3`. The broadphase kernels need the plain
32-byte layout without that macro in scope, so the CUDA tree declares it here
rather than including the host header.
*/
#ifndef B4_SAP_AABB_CUDA_H
#define B4_SAP_AABB_CUDA_H

#include "bullet4/common/scalar.h"

B4_ATTRIBUTE_ALIGNED16(struct)
b4_SapAabbCUDA
{
	union
	{
		float m_min[4];
		int m_minIndices[4];
	};
	union
	{
		float m_max[4];
		int m_signedMaxIndices[4];
	};
};

#endif  //B4_SAP_AABB_CUDA_H
